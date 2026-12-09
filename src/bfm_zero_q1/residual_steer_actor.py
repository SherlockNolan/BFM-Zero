"""Batched steering latents and the frozen Q1 ONNX actor interface."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch


class FrozenQ1Actor:
    """Keep GPU rollout observations and joint commands on the same device."""

    def __init__(self, path: Path, device: torch.device, num_envs: int):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.device = device
        self.device_id = device.index or 0
        if device.type == "cuda":
            ort.preload_dlls()
            providers = [("CUDAExecutionProvider", {
                "device_id": str(self.device_id),
                "user_compute_stream": str(torch.cuda.current_stream(device).cuda_stream),
                "arena_extend_strategy": "kSameAsRequested",
                "use_tf32": "1",
            })]
        else:
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=providers)
        self.session.disable_fallback()
        if device.type == "cuda" and self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("Q1 BFM-Zero did not load on the CUDA execution provider")
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != "actor_obs" or inputs[0].shape[1:] != [616]
                or len(outputs) != 1 or outputs[0].name != "action"):
            raise ValueError("Expected the published Q1 actor contract (616 observations, 22 actions)")
        self.output = torch.empty((num_envs, 22), device=device)
        self.binding = self.session.io_binding() if device.type == "cuda" else None
        if self.binding is not None:
            self.binding.bind_output("action", "cuda", self.device_id, np.float32,
                                     tuple(self.output.shape), self.output.data_ptr())

    def __call__(self, observations: torch.Tensor) -> torch.Tensor:
        if self.binding is None:
            return torch.from_numpy(self.session.run(["action"], {"actor_obs": observations.numpy()})[0])
        self.binding.bind_input("actor_obs", "cuda", self.device_id, np.float32,
                                tuple(observations.shape), observations.data_ptr())
        self.session.run_with_iobinding(self.binding)
        return self.output


class SteeringLatentTable:
    """Vectorize the existing calibrated movement plus turn-delta prompt."""

    def __init__(self, movement_path: Path, turn_path: Path, device: torch.device):
        with np.load(movement_path, allow_pickle=False) as motion, np.load(turn_path, allow_pickle=False) as turn:
            speeds = motion["speeds_m_s"]
            rates = turn["yaw_rates_rad_s"]
            movement, turning = motion["latents"], turn["latents"]
            if (not np.array_equal(speeds, turn["speeds_m_s"]) or movement.ndim != 3
                    or turning.shape != (len(rates), *movement.shape)
                    or movement.shape[0] != len(speeds) or movement.shape[2] != 256
                    or not np.all(np.diff(speeds) > 0) or not np.all(np.diff(rates) > 0)
                    or np.count_nonzero(rates == 0) != 1
                    or not np.isfinite(movement).all() or not np.isfinite(turning).all()):
                raise ValueError("Incompatible Q1 movement and turning latent tables")
            self.speeds, self.rates, self.movement, self.turning = (
                torch.as_tensor(value, dtype=torch.float32, device=device)
                for value in (speeds, rates, movement, turning)
            )
            self.zero_rate = int(np.flatnonzero(rates == 0)[0])
            self.stand = self.movement[0, 0]

    @staticmethod
    def _interval(knots, values):
        values = values.clamp(knots[0], knots[-1]).contiguous()
        high = torch.searchsorted(knots, values, right=True).clamp(1, len(knots) - 1)
        low = high - 1
        return low, high, ((values - knots[low]) / (knots[high] - knots[low])).unsqueeze(-1)

    def prompt(self, command):
        speed_low, speed_high, speed_mix = self._interval(self.speeds, command[:, 2])
        bearing_bins = self.movement.shape[1]
        bearing = torch.atan2(command[:, 1], command[:, 0]).remainder(2 * np.pi) * (bearing_bins / (2 * np.pi))
        bearing_low = bearing.floor().long().remainder(bearing_bins)
        bearing_high = (bearing_low + 1).remainder(bearing_bins)
        bearing_mix = bearing.frac().unsqueeze(-1)

        def interpolate(table):
            a = torch.lerp(table[speed_low, bearing_low], table[speed_low, bearing_high], bearing_mix)
            b = torch.lerp(table[speed_high, bearing_low], table[speed_high, bearing_high], bearing_mix)
            return torch.lerp(a, b, speed_mix)

        facing_error = torch.atan2(command[:, 4], command[:, 3])
        yaw_low, yaw_high, yaw_mix = self._interval(self.rates, 2.0 * facing_error)

        def turning_at(index):
            a = torch.lerp(self.turning[index, speed_low, bearing_low],
                           self.turning[index, speed_low, bearing_high], bearing_mix)
            b = torch.lerp(self.turning[index, speed_high, bearing_low],
                           self.turning[index, speed_high, bearing_high], bearing_mix)
            return torch.lerp(a, b, speed_mix)

        base = interpolate(self.movement)
        correction = torch.lerp(turning_at(yaw_low), turning_at(yaw_high), yaw_mix)
        neutral = interpolate(self.turning[self.zero_rate])
        return 16.0 * torch.nn.functional.normalize(base + 0.85 * (correction - neutral), dim=-1)

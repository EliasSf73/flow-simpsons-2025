# src/algorithms/consistency.py
import math
from copy import deepcopy
from typing import List, Tuple, Union

import torch
import torch.nn as nn

from src.base_model import BaseGenerativeModel
from src.algorithms.ve_edm import EDMVeScheduler
from ..utils import expand_t


class ConsistencyModel(BaseGenerativeModel):
    """
    Consistency-style training on VE/EDM noise levels with EMA teacher.

    - Scheduler: reuse EDMVeScheduler (x_t = x0 + sigma * eps)
    - Loss: MSE between student prediction at (xs, s) and EMA-teacher prediction at (xt, t)
            where s < t and xs, xt use the same noise realization.
    - Prediction/Preconditioning: EDM data prediction (x0_hat) at arbitrary sigma.
    - Sampling: Deterministic VE steps using predicted x0_hat (supports NFE 1–4).
    """

    def _setup(self, ema_decay: float = 0.999, rho: float = 7.0, **kwargs):
        self.ema_decay = float(ema_decay)
        self.rho = float(rho)
        # Create EMA teacher network
        self.teacher = deepcopy(self.network)
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    @property
    def ve_scheduler(self) -> EDMVeScheduler:
        assert isinstance(self.scheduler, EDMVeScheduler)
        return self.scheduler

    def update_ema(self):
        with torch.no_grad():
            d = self.ema_decay
            for p_t, p_s in zip(self.teacher.parameters(), self.network.parameters()):
                p_t.data.mul_(d).add_(p_s.data, alpha=1.0 - d)

    def _edm_coeffs(self, sigma: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sigma_data = self.ve_scheduler.sigma_data
        s2 = sigma * sigma
        sd2 = sigma_data * sigma_data
        c_in = 1.0 / torch.sqrt(s2 + sd2)
        c_skip = sd2 / (s2 + sd2)
        c_out = sigma * sigma_data / torch.sqrt(s2 + sd2)
        return c_in, c_skip, c_out

    def _predict_x0_with(self, net: nn.Module, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        c_in, c_skip, c_out = self._edm_coeffs(sigma)
        x_in = expand_t(c_in, x) * x
        tau = torch.log(torch.clamp(sigma, min=1e-12))
        net_out = net(x_in, timestep=tau)
        x0_hat = expand_t(c_skip, x) * x + expand_t(c_out, x) * net_out
        return x0_hat

    def compute_loss(self, data: torch.Tensor, noise: torch.Tensor, **kwargs) -> torch.Tensor:
        B = data.shape[0]
        device = data.device

        # Sample a larger sigma t, and a smaller s = u * t (u in (0,1))
        t = self.ve_scheduler.sample_timesteps(B, device)
        u = torch.rand(B, device=device)
        s = torch.clamp(u * t, min=self.ve_scheduler.sigma_min)

        # Shared noise realization
        eps = noise
        xt = self.ve_scheduler.forward_process(data, eps, t)
        xs = self.ve_scheduler.forward_process(data, eps, s)

        # Teacher predicts x0 at (xt, t); Student predicts x0 at (xs, s)
        with torch.no_grad():
            x0_hat_teacher = self._predict_x0_with(self.teacher, xt, t)
        x0_hat_student = self._predict_x0_with(self.network, xs, s)

        loss = torch.mean((x0_hat_student - x0_hat_teacher) ** 2)
        return loss

    @torch.no_grad()
    def predict(self, xt: torch.Tensor, t: torch.Tensor, **kwargs) -> torch.Tensor:
        # Return x0_hat using student network
        return self._predict_x0_with(self.network, xt, t)

    @torch.no_grad()
    def sample(
        self,
        shape: Tuple[int, ...],
        num_inference_timesteps: int = 1,
        return_traj: bool = False,
        verbose: bool = False,
        **kwargs,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        device = self.device
        B = shape[0]

        # Build Karras sigma schedule (descending)
        sigmas = self._karras_schedule(
            num_inference_timesteps,
            self.ve_scheduler.sigma_min,
            self.ve_scheduler.sigma_max,
            self.rho,
            device,
        )
        # Append final 0 for last projection
        sigmas = torch.cat([sigmas, torch.zeros_like(sigmas[:1])])

        # Initialize x_T ~ N(0, I) scaled by sigma_max
        x = torch.randn(shape, device=device) * sigmas[0]
        traj: List[torch.Tensor] = []
        if return_traj:
            traj.append(x.clone())

        for i in range(len(sigmas) - 1):
            t = sigmas[i].expand(B)
            t_next = sigmas[i + 1].expand(B)
            x0_hat = self.predict(x, t)
            # Deterministic VE step using predicted x0
            eps = 1e-12
            t_safe = torch.clamp(t, min=eps)
            ratio = expand_t(t_next / t_safe, x)
            x = x0_hat + ratio * (x - x0_hat)
            if return_traj:
                traj.append(x.clone())

        return traj if return_traj else x

    def _karras_schedule(
        self,
        N: int,
        sigma_min: float,
        sigma_max: float,
        rho: float,
        device: torch.device,
    ) -> torch.Tensor:
        i = torch.linspace(0, 1, steps=max(N, 1), device=device)
        min_inv = sigma_min ** (1.0 / rho)
        max_inv = sigma_max ** (1.0 / rho)
        sigmas = (max_inv + i * (min_inv - max_inv)) ** rho
        return sigmas


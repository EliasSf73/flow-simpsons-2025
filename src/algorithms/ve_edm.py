# src/algorithms/ve_edm.py
import math
from typing import List, Tuple, Union

import torch
import torch.nn as nn
from ..utils import expand_t 
from src.base_model import BaseScheduler, BaseGenerativeModel


class EDMVeScheduler(BaseScheduler):
    """
    EDM-style VE (sigma) scheduler.

    Train-time: sample sigma ~ LogUniform(sigma_min, sigma_max)
    Forward: x_t = x0 + sigma * eps
    Inference step (deterministic): x_{sigma_next} = x0_hat + (sigma_next / sigma) * (x_t - x0_hat)
    """

    def _setup(self, sigma_min: float = 0.002, sigma_max: float = 80.0, sigma_data: float = 0.5, **kwargs):
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.sigma_data = float(sigma_data)

    @torch.no_grad()
    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        # log-uniform sampling of sigma
        u = torch.rand(batch_size, device=device)
        log_sigma_min = math.log(self.sigma_min)
        log_sigma_max = math.log(self.sigma_max)
        log_sigma = log_sigma_min + u * (log_sigma_max - log_sigma_min)
        sigma = torch.exp(log_sigma)
        return sigma

    def forward_process(self, data: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # x_t = x0 + sigma * eps
        return data + expand_t(t, data) * noise

    @torch.no_grad()
    def reverse_process_step(self, xt: torch.Tensor, pred: torch.Tensor, t: torch.Tensor, t_next: torch.Tensor) -> torch.Tensor:
        # Deterministic VE update using predicted x0 (pred):
        # x_{sigma_next} = x0_hat + (sigma_next / sigma) * (x_t - x0_hat)
        eps = 1e-12
        t_safe = torch.clamp(t, min=eps)
        ratio = expand_t(t_next / t_safe, xt)
        return pred + ratio * (xt - pred)

    def get_target(self, data: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:

        return data


class EDMGenerativeModel(BaseGenerativeModel):
    """
    EDM/VE model with preconditioned data prediction.

    Network predicts F_theta on input c_in * x_t with timestep embedding tau (log sigma).
    Reconstructed x0_hat = c_skip * x_t + c_out * F_theta(...).
    Loss: MSE(x0_hat, x0).
    """

    def _setup(self, rho: float = 7.0, **kwargs):
        # rho used for Karras sigma schedule at inference
        self.rho = float(rho)

    def _edm_coeffs(self, sigma: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sigma_data = self.scheduler.sigma_data
        s2 = sigma * sigma
        sd2 = sigma_data * sigma_data
        c_in = 1.0 / torch.sqrt(s2 + sd2)
        c_skip = sd2 / (s2 + sd2)
        c_out = sigma * sigma_data / torch.sqrt(s2 + sd2)
        return c_in, c_skip, c_out

    def compute_loss(self, data: torch.Tensor, noise: torch.Tensor, **kwargs) -> torch.Tensor:
        B = data.shape[0]
        device = data.device

        # Sample sigma and construct noisy input
        sigma = self.scheduler.sample_timesteps(B, device)
        x_t = self.scheduler.forward_process(data, noise, sigma)

        # Preconditioning and network forward
        c_in, c_skip, c_out = self._edm_coeffs(sigma)
        x_in = expand_t(c_in, x_t) * x_t
        tau = torch.log(sigma)
        net_out = self.network(x_in, timestep=tau)
        x0_hat = expand_t(c_skip, x_t) * x_t + expand_t(c_out, x_t) * net_out

        loss = torch.mean((x0_hat - data) ** 2)
        return loss

    @torch.no_grad()
    def predict(self, xt: torch.Tensor, t: torch.Tensor, **kwargs) -> torch.Tensor:
        # Predict x0_hat given noisy xt at sigma=t
        c_in, c_skip, c_out = self._edm_coeffs(t)
        x_in = expand_t(c_in, xt) * xt
        tau = torch.log(t)
        net_out = self.network(x_in, timestep=tau)
        x0_hat = expand_t(c_skip, xt) * xt + expand_t(c_out, xt) * net_out
        return x0_hat

    @torch.no_grad()
    def sample(
        self,
        shape: Tuple[int, ...],
        num_inference_timesteps: int = 20,
        return_traj: bool = False,
        verbose: bool = False,
        **kwargs,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        device = self.device
        B = shape[0]

        # Build Karras sigma schedule (descending)
        sigmas = self._karras_schedule(
            num_inference_timesteps,
            self.scheduler.sigma_min,
            self.scheduler.sigma_max,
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
            x = self.scheduler.reverse_process_step(x, x0_hat, t, t_next)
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
        # Karras et al. schedule (monotonic in sigma)
        i = torch.linspace(0, 1, steps=N, device=device)
        min_inv = sigma_min ** (1.0 / rho)
        max_inv = sigma_max ** (1.0 / rho)
        sigmas = (max_inv + i * (min_inv - max_inv)) ** rho
        return sigmas


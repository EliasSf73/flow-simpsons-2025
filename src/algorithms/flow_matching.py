# src/algorithms/flow_matching.py

from typing import List, Tuple, Union

import torch
import torch.nn as nn

from src.base_model import BaseScheduler, BaseGenerativeModel
from ..utils import expand_t


def make_time_grid(K: int, device, schedule: str = "uniform", alpha: float = 2.0):
    if schedule == "uniform":
        ts = torch.linspace(1.0, 0.0, steps=K+1, device=device)
    elif schedule == "power":
        s = torch.linspace(0.0, 1.0, steps=K+1, device=device)
        ts = (1.0 - s**alpha)  
    elif schedule == "cosine":
        s = torch.linspace(0.0, 1.0, steps=K+1, device=device)
        ts = 0.5*(1.0 + torch.cos(s * torch.pi))  
    else:
        raise ValueError(schedule)
    return ts

class FlowMatchingScheduler(BaseScheduler):
    """
    Rectified Flow / Flow Matching scheduler.

    Train-time: sample t ~ Uniform(0,1), z ~ N(0,I)
    Forward path: x_t = (1 - t) x0 + t z
    Target velocity: u = z - x0
    Inference: Euler along t from 1 -> 0 using predicted velocity.
    """

    def _setup(self, **kwargs):
        pass

    @torch.no_grad()
    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.rand(batch_size, device=device)

    def forward_process(self, data: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return expand_t(1.0 - t, data) * data + expand_t(t, data) * noise

    @torch.no_grad()
    def reverse_process_step(self, xt: torch.Tensor, pred: torch.Tensor, t: torch.Tensor, t_next: torch.Tensor) -> torch.Tensor:
        # Euler update along the learned vector field u_pred
        dt = expand_t(t_next - t, xt)
        return xt + dt * pred

    def get_target(self, data: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return noise - data
    
    @torch.no_grad()
    def heun_step(self, xt, pred, t, t_next, model_predict):
        # k1 at t
        dt = expand_t(t_next - t, xt)
        x_euler = xt + dt * pred
        # k2 at t_next
        pred_next = model_predict(x_euler, t_next)
        # Heun: average the slopes
        return xt + 0.5 * dt * (pred + pred_next)

    @torch.no_grad()
    def midpoint_step(self, xt, pred, t, t_next, model_predict):
        dt = expand_t(t_next - t, xt)
        x_mid = xt + 0.5 * dt * pred
        pred_mid = model_predict(x_mid, 0.5 * (t + t_next))
        return xt + dt * pred_mid

class FlowMatchingModel(BaseGenerativeModel):
    """
    Flow Matching model that predicts velocity u = z - x0.
    Loss: MSE(u_pred, u) with optional time weighting.
    """

    def _setup(self, time_weighting: bool = False, **kwargs):
        self.time_weighting = bool(time_weighting)

    def _loss_weight(self, t: torch.Tensor) -> torch.Tensor:
        if not self.time_weighting:
            return torch.ones_like(t)
        # emphasize mid-times; avoid collapse near ends
        return t * (1.0 - t) * 4.0

    def compute_loss(self, data: torch.Tensor, noise: torch.Tensor, **kwargs) -> torch.Tensor:
        B = data.shape[0]
        device = data.device

        t = self.scheduler.sample_timesteps(B, device)
        z = noise  # noise as z ~ N(0,I)
        xt = self.scheduler.forward_process(data, z, t)

        u_target = self.scheduler.get_target(data, z, t)
        u_pred = self.network(xt, timestep=t)

        w = self._loss_weight(t)
        w = expand_t(w, u_pred)
        loss = torch.mean(w * (u_pred - u_target) ** 2)
        return loss

    @torch.no_grad()
    def predict(self, xt: torch.Tensor, t: torch.Tensor, **kwargs) -> torch.Tensor:
        # Predict velocity at (xt, t)
        return self.network(xt, timestep=t)

    @torch.no_grad()
    def sample_one_step(self, shape, t_star: float = 0.5) -> torch.Tensor:
        device = self.device
        B = shape[0]
        x = torch.randn(shape, device=device)  # start at t=1-ish
        t0 = torch.ones(B, device=device)
        t1 = torch.zeros_like(t0)
        t_m = torch.full((B,), float(t_star), device=device)   # t*
        u_m = self.predict(x, t_m)           # v(x_t*, t*)

        # plain Euler one-step down to t=0
        dt = expand_t(t1 - t0, x)          # negative
        x = x + dt * u_m
        return x

    @torch.no_grad()
    def sample(
        self,
        shape: Tuple[int, ...],
        num_inference_timesteps: int = 20,
        solver: str = "midpoint",     # "euler" | "heun" | "midpoint"
        grid: str = "cosine",     # "uniform" | "power" | "cosine"
        grid_alpha: float = 2.0,   # only for "power"
        nfe1_tstar: float = 0.5,   # used when NFE=1
        return_traj: bool = False,
        verbose: bool = False,
        **kwargs,
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        device = self.device
        B = shape[0]

        x = torch.randn(shape, device=device)
        traj: List[torch.Tensor] = []
        if return_traj:
            traj.append(x.clone())

        # if num_inference_timesteps == 1:
        #     return self.sample_one_step(shape, t_star=nfe1_tstar)
        # General K-step integration 1->0
        t_steps = make_time_grid(num_inference_timesteps, device, grid, grid_alpha)

        for i in range(num_inference_timesteps):
            t = t_steps[i].expand(B)
            t_next = t_steps[i + 1].expand(B)
            u_pred = self.predict(x, t)
            if solver == "heun":
                x = self.scheduler.heun_step(x, u_pred, t, t_next, self.predict)
            elif solver == "midpoint":
                x = self.scheduler.midpoint_step(x, u_pred, t, t_next, self.predict)
            else:
                x = self.scheduler.reverse_process_step(x, u_pred, t, t_next)
            if return_traj:
                traj.append(x.clone())

        return traj if return_traj else x


#!/usr/bin/env python3
"""
Template for implementing custom generative models
Students should create their own implementation by inheriting from the base classes.

This file provides skeleton code for implementing generative models.
Students need to implement the TODO sections in their own files.
"""

import torch
from src.base_model import BaseScheduler, BaseGenerativeModel
from src.network import UNet

from src.algorithms.ve_edm import EDMVeScheduler, EDMGenerativeModel
from src.algorithms.flow_matching import FlowMatchingScheduler, FlowMatchingModel
from src.algorithms.consistency import ConsistencyModel


# ============================================================================
# GENERATIVE MODEL SKELETON
# ============================================================================

class CustomScheduler(BaseScheduler):
    """
    Retained for backward compatibility. Not used when method is provided.
    """
    def sample_timesteps(self, batch_size: int, device: torch.device):
        raise NotImplementedError("Use one of the modular schedulers via --method (edm or flow)")
    def forward_process(self, data, noise, t):
        raise NotImplementedError
    def reverse_process_step(self, xt, pred, t, t_next):
        raise NotImplementedError
    def get_target(self, data, noise, t):
        raise NotImplementedError


class CustomGenerativeModel(BaseGenerativeModel):
    """
    Placeholder retained for compatibility; not used when method is provided.
    """
    def compute_loss(self, data, noise, **kwargs):
        raise NotImplementedError("Use one of the modular models via --method (edm or flow)")
    def predict(self, xt, t, **kwargs):
        raise NotImplementedError
    def sample(self, shape, num_inference_timesteps=20, return_traj=False, verbose=False, **kwargs):
        raise NotImplementedError


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

def create_custom_model(device="cpu", **kwargs):
    """
    Example function to create a custom generative model.
    
    Students should modify this function to create their specific model.
    
    Args:
        device: Device to place model on
        **kwargs: Additional arguments that can be passed to network or scheduler
                  (e.g., num_train_timesteps, use_additional_condition for scalar conditions
                   like step size in Shortcut Models or end timestep in Consistency Trajectory Models, etc.)
    """
    
    # Create U-Net backbone with FIXED hyperparameters
    # DO NOT MODIFY THESE HYPERPARAMETERS
    network = UNet(
        ch=128,
        ch_mult=[1, 2, 2, 2],
        attn=[1],
        num_res_blocks=4,
        dropout=0.1,
        use_additional_condition=kwargs.get('use_additional_condition', False)
    )
    
    method = kwargs.get("method", "edm").lower() 

    if method == "edm": 
        # EDM/VE defaults; can be overridden via kwargs
        scheduler = EDMVeScheduler(
            num_train_timesteps=kwargs.get('num_train_timesteps', 1000),
            sigma_min=kwargs.get('sigma_min', 0.002),
            sigma_max=kwargs.get('sigma_max', 80.0),
            sigma_data=kwargs.get('sigma_data', 0.5),
        )
        model = EDMGenerativeModel(
            network,
            scheduler,
            rho=kwargs.get('rho', 7.0),
        )
    elif method == "flow":
        scheduler = FlowMatchingScheduler(
            num_train_timesteps=kwargs.get('num_train_timesteps', 1000)
        )
        model = FlowMatchingModel(
            network,
            scheduler,
            time_weighting=kwargs.get('time_weighting', False),
        )
    elif method == "ctm":
        # Consistency training uses: VE scheduler with EDM preconditioning
        scheduler = EDMVeScheduler(
            num_train_timesteps=kwargs.get('num_train_timesteps', 1000),
            sigma_min=kwargs.get('sigma_min', 0.002),
            sigma_max=kwargs.get('sigma_max', 80.0),
            sigma_data=kwargs.get('sigma_data', 0.5),
        )
        model = ConsistencyModel(
            network,
            scheduler,
            ema_decay=kwargs.get('ema_decay', 0.999),
            rho=kwargs.get('rho', 7.0),
        )
    else:
        raise NotImplementedError(f"Unknown method '{method}'. Choose from ['edm', 'flow']")

    return model.to(device)



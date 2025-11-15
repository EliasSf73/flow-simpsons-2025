import random
import torch
import json
from typing import List, Dict, Any
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from datetime import datetime

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_current_time():
    now = datetime.now().strftime("%m-%d-%H%M%S")
    return now
    
def expand_t(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """
    Expand timestep tensor to match the spatial dimensions of x.
    
    Args:
        t: Timestep tensor of shape (batch_size,)
        x: Data tensor of shape (batch_size, channels, height, width)
        
    Returns:
        Expanded timestep tensor
    """
    for _ in range(x.ndim - 1):
        t = t.unsqueeze(-1)
    return t

def tensor_to_pil_image(tensor: torch.Tensor):
    """
    Convert tensor to PIL image.
    
    Args:
        tensor: Tensor of shape (batch_size, channels, height, width) or (channels, height, width)
    Returns:
        List of PIL images or single PIL image if a batch size is 1.
    """
    # Handle 3D tensors (single image)
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    single_image = tensor.shape[0] == 1

    # denormalize from [-1, 1] to [0, 1]
    tensor = (tensor * 0.5 + 0.5)
    
    # Clamp values to [0, 1] range
    tensor = torch.clamp(tensor, 0, 1)

    # Convert to PIL
    tensor = tensor.clone().detach().cpu().permute(0,2,3,1).numpy()
    images = (tensor * 255).round().astype("uint8")
    images = [Image.fromarray(image) for image in images]
    if single_image:
        return images[0]
    return images


def save_model(model, checkpoint_path: str, model_config: Dict[str, Any], config_path: str = None):
    """
    Save model checkpoint and configuration JSON file together.
    
    Args:
        model: The generative model to save
        checkpoint_path: Path to save the checkpoint (.pt file)
        model_config: Dictionary containing model configuration
        config_path: Path to save the config JSON file (default: same directory as checkpoint)
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Handle compiled model: temporarily unwrap the original model to save the correct state_dict
    compiled_network = None
    if hasattr(model.network, '_orig_mod'):
        compiled_network = model.network
        model.network = model.network._orig_mod  # unwrap
    
    state_dict_to_save = model.state_dict()

    if compiled_network is not None:
        model.network = compiled_network  # re-wrap

    # Save model state dict
    torch.save({"state_dict": state_dict_to_save}, checkpoint_path)
    
    # Save model config JSON
    if config_path is None:
        config_path = checkpoint_path.parent / 'model_config.json'
    else:
        config_path = Path(config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(config_path, 'w') as f:
        json.dump(model_config, f, indent=2)


def load_model(checkpoint_path: str, create_model_fn, device: str = "cpu", config_path: str = None):
    """
    Load model from checkpoint and configuration JSON file.
    
    Args:
        checkpoint_path: Path to the checkpoint (.pt file)
        create_model_fn: Function to create the model (e.g., create_custom_model)
        device: Device to load the model on
        config_path: Path to the config JSON file (default: same directory as checkpoint)
        
    Returns:
        Loaded model
    """
    checkpoint_path = Path(checkpoint_path)
    
    # Determine config path
    if config_path is None:
        config_path = checkpoint_path.parent / 'model_config.json'
    else:
        config_path = Path(config_path)
    
    # Load model config
    model_kwargs = {}
    if config_path.exists():
        with open(config_path, 'r') as f:
            saved_config = json.load(f)
        for key, value in saved_config.items():
            model_kwargs[key] = value
    
    # Create model architecture
    model = create_model_fn(device=device, **model_kwargs)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        # The new training script uses torch.compile, which changes the state_dict keys.
        # The keys are prefixed with `_orig_mod.`. Removing this prefix.
        new_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith("network._orig_mod."):
                new_key = key.replace("network._orig_mod.", "network.")
                new_state_dict[new_key] = value
            else:
                new_state_dict[key] = value
        model.load_state_dict(new_state_dict)
    else:
        model.load_state_dict(checkpoint)
    
    return model
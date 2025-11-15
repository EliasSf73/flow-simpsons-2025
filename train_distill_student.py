#!/usr/bin/env python3
"""
Train a 1-step distilled student generator from teacher samples.

Teacher data:
    - PNG images in a folder (e.g. distilled_teacher_2k/nfe=4)
    - Assumed 64x64, RGB.

Student:
    - Small conv net G: z -> x
      where z ~ N(0, I), same shape as x (3x64x64).
    - Trained with simple L2 loss between G(z) and teacher image.

Usage example:

    python train_distill_student.py \
        --teacher_dir distilled_teacher_2k/nfe=4 \
        --save_dir distilled_student_1step \
        --batch_size 64 \
        --num_steps 30000 \
        --lr 1e-4 \
        --device cuda
"""

import argparse
import glob
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as T
import torchvision.utils as vutils
from tqdm import tqdm

from src.utils import seed_everything, get_current_time


# -------------------------
# Dataset: teacher images
# -------------------------

class TeacherImageDataset(Dataset):
    def __init__(self, root_dir: str):
        self.root_dir = root_dir
        exts = ("*.png", "*.jpg", "*.jpeg")
        self.paths = []
        for ext in exts:
            self.paths.extend(glob.glob(os.path.join(root_dir, ext)))
        self.paths.sort()
        if len(self.paths) == 0:
            raise RuntimeError(f"No images found in {root_dir}")
        
        # Assume 64x64, RGB. If not, we resize.
        self.transform = T.Compose([
            T.Resize((64, 64)),
            T.ToTensor(),  # [0,1]
            T.Normalize(mean=[0.5, 0.5, 0.5],
                        std=[0.5, 0.5, 0.5])  # -> [-1,1]
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        return img


# -------------------------
# Student generator
# -------------------------

class StudentGenerator(nn.Module):
    """
    Small conv net mapping z ~ N(0,1) (3x64x64) to image x in [-1,1].

    Architecture: a few conv + GN + SiLU layers.
    """
    def __init__(self, in_channels=3, base_channels=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),

            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),

            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.GroupNorm(8, base_channels),
            nn.SiLU(),

            nn.Conv2d(base_channels, in_channels, 3, padding=1),
            nn.Tanh(),  # outputs in [-1,1]
        )

    def forward(self, z):
        return self.net(z)


# -------------------------
# Training loop
# -------------------------

def train(args):
    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Dataset / loader
    dataset = TeacherImageDataset(args.teacher_dir)
    print(f"Found {len(dataset)} teacher images in {args.teacher_dir}")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )

    # Model
    model = StudentGenerator(in_channels=3, base_channels=args.base_channels).to(device)
    print(f"Student params: {sum(p.numel() for p in model.parameters()):,}")

    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))

    # Save dir
    if args.save_dir == "./results":
        args.save_dir = f"./results/distilled_student_{get_current_time()}"
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving to: {save_dir}")

    # Fixed noise for previews
    fixed_z = torch.randn(args.sample_batch_size, 3, 64, 64, device=device)

    global_step = 0
    model.train()

    pbar = tqdm(range(args.num_steps), desc="Distillation training")
    data_iter = iter(loader)

    for step in pbar:
        global_step += 1

        # Get a teacher batch
        try:
            x_teacher = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            x_teacher = next(data_iter)

        x_teacher = x_teacher.to(device)

        # Sample random noise
        z = torch.randn_like(x_teacher)

        # Forward
        x_student = model(z)
        loss = torch.mean((x_student - x_teacher) ** 2)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        # Save preview grid
        if global_step % args.sample_interval == 0:
            model.eval()
            with torch.no_grad():
                x_preview = model(fixed_z).clamp(-1, 1)
            model.train()

            x_preview = (x_preview + 1.0) / 2.0  # [-1,1] -> [0,1]
            grid = vutils.make_grid(x_preview, nrow=8)
            vutils.save_image(grid, save_dir / f"preview_step_{global_step}.png")
            print(f"\nSaved preview at step {global_step}")

        # Save checkpoint
        if global_step % args.ckpt_interval == 0 or global_step == args.num_steps:
            ckpt_path = save_dir / f"student_step_{global_step}.pt"
            torch.save(
                {
                    "step": global_step,
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                },
                ckpt_path,
            )
            print(f"\nSaved checkpoint: {ckpt_path}")

    print("Training finished.")


def main():
    parser = argparse.ArgumentParser(description="Distill 4-step flow model into 1-step student")
    parser.add_argument("--teacher_dir", type=str, required=True,
                        help="Folder containing teacher PNGs (e.g. distilled_teacher_2k/nfe=4)")
    parser.add_argument("--save_dir", type=str, default="./results",
                        help="Where to save checkpoints & previews")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_steps", type=int, default=30000,
                        help="Number of training steps (iterations)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--base_channels", type=int, default=64,
                        help="Base channels for StudentGenerator")
    parser.add_argument("--sample_interval", type=int, default=1000,
                        help="Steps between preview grids")
    parser.add_argument("--ckpt_interval", type=int, default=5000,
                        help="Steps between checkpoints")
    parser.add_argument("--sample_batch_size", type=int, default=64,
                        help="Batch size for preview grids")
    parser.add_argument("--device", type=str, default="cuda",
                        help="cuda or cpu")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()













# #train_distill_student.py
# #!/usr/bin/env python3
# """
# Skeleton training script for generative models
# Students need to implement their own model classes and modify this script accordingly.
# """

# import json
# import argparse
# import torch
# import torch.optim as optim
# from pathlib import Path
# import matplotlib.pyplot as plt
# import os
# from tqdm import tqdm
# import torch.cuda.amp 
# from dataset import SimpsonsDataModule, get_data_iterator
# from src.utils import tensor_to_pil_image, get_current_time, save_model, seed_everything, load_model
# from custom_model import create_custom_model


# def train_model(
#     model,
#     train_iterator,
#     num_iterations=10000,
#     lr=1e-4,
#     save_dir="./results",
#     device="cuda",
#     log_interval=50,
#     save_interval=1000,
#     model_config=None,
#     max_checkpoints=5
# ):
#     """
#     Train a generative model.
    
#     Args:
#         model: Generative model to train
#         train_iterator: Training data iterator
#         num_iterations: Number of training iterations
#         lr: Learning rate
#         save_dir: Directory to save checkpoints
#         device: Device to run training on
#         log_interval: Interval for logging
#         save_interval: Interval for saving checkpoints and samples
#         model_config: Model configuration dictionary to save with checkpoints
#         max_checkpoints: Maximum number of checkpoints to keep. Oldest checkpoints will be deleted. Set to 0 for no limit.
#     """
    
#     # Create save directory
#     save_dir = Path(save_dir)
#     save_dir.mkdir(exist_ok=True, parents=True)
    
#     # Create optimizer
#     optimizer = optim.Adam(model.network.parameters(), lr=lr)
    
#     # Initialize GradScaler for Automatic Mixed Precision (AMP)
#     scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))
    
#     # Save training configuration
#     config = {
#         'num_iterations': num_iterations,
#         'lr': lr,
#         'log_interval': log_interval,
#         'save_interval': save_interval,
#         'device': str(device),
#         'max_checkpoints': max_checkpoints,
#     }
#     with open(save_dir / 'training_config.json', 'w') as f:
#         json.dump(config, f, indent=2)
#     print(f"Training config saved to: {save_dir / 'training_config.json'}")
    
#     # Training loop
#     train_losses = []
    
#     print(f"Starting training for {num_iterations} iterations...")
#     print(f"Model: {type(model).__name__}")
#     print(f"Device: {device}")
#     print(f"Save directory: {save_dir}")
    
#     model.train()
    
#     pbar = tqdm(range(num_iterations), desc="Training")
    
#     for iteration in pbar:
#         # Get batch from infinite iterator
#         data = next(train_iterator)
#         data = data.to(device)
        
#         # Generate Gaussian noise for schedulers (EDM: eps, Flow: z)
#         noise = torch.randn_like(data)
        
#         # Compute loss with Automatic Mixed Precision
#         with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == 'cuda')):
#             try:
#                 loss = model.compute_loss(data, noise)
#             except NotImplementedError:
#                 print("Error: compute_loss method not implemented!")
#                 print("Please implement the compute_loss method in your model class.")
#                 return
#             except Exception as e:
#                 print(f"Error computing loss: {e}")
#                 return
        
#         # Backward pass with scaler
#         optimizer.zero_grad()
#         scaler.scale(loss).backward()
#         scaler.step(optimizer)
#         scaler.update()

#         # update EMA teacher for methods that define it
#         try:
#             if hasattr(model, 'update_ema'):
#                 model.update_ema()
#         except Exception as _:
#             pass
        
#         train_losses.append(loss.item())
        
#         # Update progress bar
#         pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
        
#         # Logging and save loss curve
#         if (iteration + 1) % log_interval == 0:
#             avg_loss = sum(train_losses[-log_interval:]) / min(log_interval, len(train_losses))
#             print(f"Iteration {iteration+1}/{num_iterations}, Loss: {loss.item():.4f}, Avg Loss: {avg_loss:.4f}")
            
#             # Save training loss curve
#             try:
#                 plt.figure(figsize=(10, 6))
#                 plt.plot(train_losses)
#                 plt.xlabel('Iteration')
#                 plt.ylabel('Loss')
#                 plt.title('Training Loss')
#                 plt.grid(True)
#                 plt.tight_layout()
#                 plt.savefig(save_dir / "training_curves.png", dpi=150, bbox_inches='tight')
#                 plt.close()
#             except Exception as e:
#                 print(f"Warning: Could not save training curve: {e}")
        
#         if (iteration + 1) % save_interval == 0:
#             # Save checkpoint
#             checkpoint_path = save_dir / f"checkpoint_iter_{iteration+1}.pt"
#             save_model(model, str(checkpoint_path), model_config)
#             print(f"\n  Checkpoint saved: {checkpoint_path}")
#             print(f"  Config saved: {checkpoint_path.parent / 'model_config.json'}")

#             # Manage checkpoints
#             if max_checkpoints > 0:
#                 checkpoints = sorted(save_dir.glob("checkpoint_iter_*.pt"), key=os.path.getmtime)
#                 if len(checkpoints) > max_checkpoints:
#                     for ckpt_to_delete in checkpoints[:-max_checkpoints]:
#                         ckpt_to_delete.unlink()
#                         print(f"  Deleted old checkpoint: {ckpt_to_delete}")
        
#             # Generate samples
#             print("\n  Generating samples...")
#             model.eval()
#             shape = (4, 3, 64, 64)
#             samples = model.sample(shape, 
#                                     num_inference_timesteps=20)
#             model.train()
            
#             # Save samples
#             pil_images = tensor_to_pil_image(samples)
#             for i, img in enumerate(pil_images):
#                 img.save(save_dir / f"iter={iteration+1}_sample_{i}.png")
                
#     # Save final model
#     final_path = save_dir / "final_model.pt"
#     try:
#         save_model(model, str(final_path), model_config)
#         print(f"Final model saved: {final_path}")
#         print(f"Config saved: {final_path.parent / 'model_config.json'}")
#     except Exception as e:
#         print(f"Error saving final model: {e}")
    
#     print(f"\nTraining completed! Results saved to: {save_dir}")
#     print("Check the training_curves.png for loss visualization.")


# def main(args):
#     # Set seed for reproducibility
#     seed_everything(args.seed)
#     print(f"Seed set to: {args.seed}")
    
#     # Add timestamp if save directory is not specified
#     if args.save_dir == "./results":
#         args.save_dir = f"./results/{get_current_time()}"
    
#     # Set device
#     device = torch.device(args.device if torch.cuda.is_available() else "cpu")
#     print(f"Using device: {device}")
    
#     # Create model
#     print("Creating model...")

#     # Prepare kwargs for create_custom_model from args
#     model_kwargs = {}
#     # Pass all custom arguments except training-specific ones
#     # Network hyperparameters (ch, ch_mult, attn, num_res_blocks, dropout) are FIXED
#     # Students can add their own custom arguments for scheduler/model configuration
#     excluded_keys = ['device', 'batch_size', 'num_iterations', 
#                      'lr', 'save_dir', 'log_interval', 'save_interval', 'seed', 'max_checkpoints']
#     for key, value in args.__dict__.items():
#         if key not in excluded_keys and value is not None:
#             model_kwargs[key] = value

#     try:
#         model = create_custom_model(
#             device=device,
#             **model_kwargs
#         )
#         print(f"Model created: {type(model).__name__}")
#         print(f"Scheduler: {type(model.scheduler).__name__}")
#         print(f"Parameters: {sum(p.numel() for p in model.network.parameters()):,}")

#         # Apply torch.compile for speedup if available
#         if float(torch.__version__[:3]) >= 2.0:
#             print("Compiling model with torch.compile()...")
#             model.network = torch.compile(model.network)
#             print("Model compiled.")

#     except NotImplementedError as e:
#         print(f"Error: {e}")
#         print("Please implement the CustomScheduler and CustomGenerativeModel classes in custom_model.py")
#         return
#     except Exception as e:
#         print(f"Error creating model: {e}")
#         return
    
#     # initialize network weights from another checkpoint (e.g., warm-start CTM from FLOW)
#     if getattr(args, 'init_from_ckpt', None):
#         try:
#             print(f"Initializing network from: {args.init_from_ckpt}")
#             init_model = load_model(args.init_from_ckpt, create_custom_model, str(device), args.init_config_path)
#             init_net_state = init_model.network.state_dict()
#             missing, unexpected = model.network.load_state_dict(init_net_state, strict=False)
#             if missing:
#                 print(f"[init] Missing keys when loading into target network: {len(missing)}")
#             if unexpected:
#                 print(f"[init] Unexpected keys ignored from source network: {len(unexpected)}")
#             # If model has EMA teacher (e.g., CTM), sync teacher to student
#             if hasattr(model, 'teacher'):
#                 try:
#                     model.teacher.load_state_dict(model.network.state_dict())
#                     print("[init] Synced EMA teacher to student weights.")
#                 except Exception as _:
#                     pass
#         except Exception as e:
#             print(f"Warning: Failed to initialize from checkpoint: {e}")
    
#     # Prepare model configuration for reproducibility
#     # This will be saved together with each checkpoint
#     model_config = {
#         'model_type': type(model).__name__,
#         'scheduler_type': type(model.scheduler).__name__,
#         **model_kwargs  # Include all custom model arguments
#     }

#     # Load dataset
#     print("Loading dataset...")
#     try:
#         data_module = SimpsonsDataModule(
#             batch_size=args.batch_size,
#             num_workers=4
#         )
        
#         train_loader = data_module.train_dataloader()
#         train_iterator = get_data_iterator(train_loader)
        
#         print(f"Total iterations: {args.num_iterations}")
#     except Exception as e:
#         print(f"Error loading dataset: {e}")
#         return
    
#     # Train model
#     train_model(
#         model=model,
#         train_iterator=train_iterator,
#         num_iterations=args.num_iterations,
#         lr=args.lr,
#         save_dir=args.save_dir,
#         device=device,
#         log_interval=args.log_interval,
#         save_interval=args.save_interval,
#         model_config=model_config,
#         max_checkpoints=args.max_checkpoints
#     )


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="Train generative model")
#     parser.add_argument("--batch_size", type=int, default=32,
#                        help="Batch size for training")
#     parser.add_argument("--num_iterations", type=int, default=100000,
#                        help="Number of training iterations")
#     parser.add_argument("--lr", type=float, default=1e-4,
#                        help="Learning rate")
#     parser.add_argument("--save_dir", type=str, default="./results",
#                        help="Directory to save")
#     parser.add_argument("--device", type=str, default="cuda",
#                        help="Device to run training on")
#     parser.add_argument("--log_interval", type=int, default=100,
#                        help="Interval for logging")
#     parser.add_argument("--save_interval", type=int, default=10000,
#                        help="Interval for saving checkpoints and samples")
#     parser.add_argument("--max_checkpoints", type=int, default=5,
#                           help="Maximum number of checkpoints to keep (default: 5). Oldest are deleted. 0 to disable.")
#     parser.add_argument("--seed", type=int, default=42,
#                        help="Random seed for reproducibility (default: 42)")

#     # Model-specific arguments (students can add more)
#     # DO NOT MODIFY THE PROVIDED NETWORK HYPERPARAMETERS 
#     # (ch=128, ch_mult=[1,2,2,2], attn=[1], num_res_blocks=4, dropout=0.1)
#     parser.add_argument("--use_additional_condition", action="store_true",
#                        help="Use additional condition embedding in U-Net (e.g., step size for Shortcut Models or end timestep for Consistency Trajectory Models)")
#     parser.add_argument("--num_train_timesteps", type=int, default=1000,
#                        help="Number of training timesteps for scheduler")
    
#     # Students can add their own custom arguments below for their implementation
#     # For example:
#     # parser.add_argument("--sigma_min", type=float, default=0.001, help="Minimum noise level")
#     # parser.add_argument("--ema_decay", type=float, default=0.999, help="EMA decay rate")
#     # etc.
#     # Method selection and method-specific hyperparameters
#     parser.add_argument("--method", type=str, default="edm", choices=["edm", "flow", "ctm"],
#                        help="Which scheduler/loss combo to use: edm (VE/EDM) or flow (Flow Matching)")
#     # EDM/VE params
#     parser.add_argument("--sigma_min", type=float, default=0.002, help="EDM: minimum sigma")
#     parser.add_argument("--sigma_max", type=float, default=80.0, help="EDM: maximum sigma")
#     parser.add_argument("--sigma_data", type=float, default=0.5, help="EDM: sigma_data for preconditioning")
#     parser.add_argument("--rho", type=float, default=7.0, help="EDM: rho for Karras sigma schedule in sampling")
#     # Flow Matching params
#     parser.add_argument("--time_weighting", action="store_true", help="Flow: use t(1-t) loss weighting")
#     # Consistency (CTM) params
#     parser.add_argument("--ema_decay", type=float, default=0.999, help="CTM: EMA decay for teacher network")
    
#     # warm-start: copy only UNet weights from another checkpoint
#     parser.add_argument("--init_from_ckpt", type=str, default=None, help="Path to checkpoint to initialize network weights from (e.g., FLOW → CTM)")
#     parser.add_argument("--init_config_path", type=str, default=None, help="Config JSON for the init checkpoint (defaults to sidecar next to ckpt)")
    
#     args = parser.parse_args()

#     main(args)
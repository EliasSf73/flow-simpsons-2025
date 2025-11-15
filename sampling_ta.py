#!/usr/bin/env python3
"""
Sampling template script for batch processing.
This script is used as a template for running sampling on each submission.
"""

import argparse
import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm

# Import from src
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

try:
    from src.utils import tensor_to_pil_image, load_model, seed_everything
    from custom_model import create_custom_model
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)


def main(args):
    seed_everything(args.seed)
    save_dir = Path(args.save_dir)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print(f"Loading model from: {args.ckpt_path}")
    model = load_model(args.ckpt_path, create_custom_model, str(device), args.config_path)
    model.eval()

    num_batches = int(np.ceil(args.num_samples / args.batch_size))

    for nfe in args.nfe_list:
        nfe_dir = save_dir / f"nfe={nfe}"
        nfe_dir.mkdir(exist_ok=True, parents=True)

        print(f"Generating {args.num_samples} samples with NFE={nfe}...")

        for i in tqdm(range(num_batches), desc=f"NFE={nfe}"):
            sidx = i * args.batch_size
            eidx = min(sidx + args.batch_size, args.num_samples)
            B = eidx - sidx

            with torch.no_grad():
                samples = model.sample((B, 3, 64, 64),
                                       num_inference_timesteps=nfe,
                                       verbose=False)

            pil_images = tensor_to_pil_image(samples)
            for j, img in zip(range(sidx, eidx), pil_images):
                img.save(nfe_dir / f"{j:04d}.png")

        print(f"Saved to {nfe_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--config_path", type=str, default=None)
    parser.add_argument("--save_dir", type=str, default="./samples")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_samples", type=int, default=1000)
    parser.add_argument("--nfe_list", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    main(args)

'''
python sampling.py   --device cuda   --ckpt_path results/checkpoint_iter_64500.pt
   --save_dir samples_new_flow_64500
   
for n in 1 2 4; do   echo "=== FID for NFE=$n ===";   python measure_fid.py --generated_dir samples_new_flow_64500/nfe=$n; done 
'''

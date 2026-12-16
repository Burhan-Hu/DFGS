#!/usr/bin/env python
"""Evaluate a trained model on the D-NeRF test split.

    python eval4d.py -s ../data/hellwarrior -m output/hellwarrior [--save_images]
"""

import argparse
import os

import numpy as np
import torch

from dataset import read_dnerf
from metrics import create_lpips, lpips, psnr, ssim
from model4d import Gaussian4D
from renderer4d import render


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-s", "--source_path", required=True)
    p.add_argument("-m", "--model_path", required=True)
    p.add_argument("--checkpoint", default="gaussians_final.pth")
    p.add_argument("--downscale", type=float, default=2.0)
    p.add_argument("--white_background", action="store_true")
    p.add_argument("--save_images", action="store_true")
    args = p.parse_args()

    device = "cuda"
    cams = read_dnerf(args.source_path, "test", args.white_background, args.downscale, device)
    pc = Gaussian4D(device=device)
    state = torch.load(os.path.join(args.model_path, args.checkpoint), map_location=device,
                       weights_only=False)
    pc.restore(state)

    bg = torch.tensor([1.0, 1.0, 1.0] if args.white_background else [0.0, 0.0, 0.0], device=device)
    lp = create_lpips(device)

    save_dir = os.path.join(args.model_path, "test_renders")
    if args.save_images:
        os.makedirs(save_dir, exist_ok=True)

    ps, ss, ls = [], [], []
    with torch.no_grad():
        for i, cam in enumerate(cams):
            img = render(cam, pc, bg)["render"].clamp(0, 1)
            gt = cam.original_image.clamp(0, 1)
            ps.append(psnr(img, gt))
            ss.append(ssim(img, gt))
            ls.append(lpips(lp, img, gt))
            if args.save_images:
                from PIL import Image

                arr = (img.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
                Image.fromarray(arr).save(os.path.join(save_dir, f"{i:03d}_{cam.image_name}"))

    print(f"scene: {os.path.basename(args.source_path.rstrip('/'))}")
    print(f"  PSNR  {np.mean(ps):.2f}  (min {np.min(ps):.2f} / max {np.max(ps):.2f})")
    print(f"  SSIM  {np.mean(ss):.4f}")
    print(f"  LPIPS {np.mean(ls):.4f}")
    print(f"  #points {pc.num_points}")


if __name__ == "__main__":
    main()

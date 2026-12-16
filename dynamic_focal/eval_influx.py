#!/usr/bin/env python
"""Per-frame evaluation of a trained 7DGS checkpoint on an InFlux++ Synth scene.

Writes one CSV row per test frame so that PSNR/SSIM/LPIPS can be binned by the
focal-length excursion Delta fx = |fx_test - median(fx_train)| / median(fx_train).

This script only *imports* the 7dgs implementation; it does not modify it.

    python eval_influx.py --scene_dir <estimated-intrinsics-scene> \
        --gt_scene_dir <original-GT-scene> --model_path <7dgs/output/...> \
        --checkpoint gaussians_best.pth [--per_frame_intrinsics] \
        --out_csv /tmp/perframe.csv
"""

import argparse
import json
import math
import os
import statistics
import sys

import numpy as np
import torch

SEVEN = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "7dgs"))
sys.path.insert(0, SEVEN)
os.chdir(SEVEN)  # 7dgs modules assume cwd-relative paths

from dataset import read_dnerf  # noqa: E402
from metrics import create_lpips, lpips, psnr, ssim  # noqa: E402
from model4d import Gaussian4D  # noqa: E402
from renderer4d import render  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", required=True, help="scene used to load cameras and images")
    ap.add_argument("--gt_scene_dir", default=None,
                    help="scene supplying GT focal metadata; defaults to --scene_dir")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--checkpoint", default="gaussians_best.pth")
    ap.add_argument("--downscale", type=float, default=2.0)
    ap.add_argument("--white_background", action="store_true")
    ap.add_argument("--per_frame_intrinsics", action="store_true")
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--variant", default=None, help="A or B; inferred from --per_frame_intrinsics")
    ap.add_argument("--iter", type=int, default=-1, help="iteration the checkpoint came from")
    args = ap.parse_args()
    variant = args.variant or ("B" if args.per_frame_intrinsics else "A")

    scene = os.path.basename(args.scene_dir.rstrip("/"))
    device = "cuda"

    # ---- GT intrinsics from the converter output ----
    gt_scene_dir = args.gt_scene_dir or args.scene_dir
    with open(os.path.join(gt_scene_dir, "transforms_train.json")) as f:
        tr = json.load(f)
    with open(os.path.join(gt_scene_dir, "transforms_test.json")) as f:
        te = json.load(f)
    fx_train = [float(fr["fl_x"]) for fr in tr["frames"]]
    fx_test = [float(fr["fl_x"]) for fr in te["frames"]]
    fx_med = statistics.median(fx_train)
    fx_assumed = fx_med  # constant focal that a fixed-intrinsics pipeline assumes
    fovy_train = [float(fr["fl_y"]) for fr in tr["frames"]]
    fy_med = statistics.median(fovy_train)

    cams = read_dnerf(args.scene_dir, "test", args.white_background, args.downscale,
                      device, per_frame_intrinsics=args.per_frame_intrinsics)
    assert len(cams) == len(te["frames"]), f"{len(cams)} cams vs {len(te['frames'])} frames"
    with open(os.path.join(args.scene_dir, "transforms_test.json")) as f:
        render_te = json.load(f)
    assert len(cams) == len(render_te["frames"]), (
        f"{len(cams)} render cams vs {len(render_te['frames'])} render frames"
    )

    pc = Gaussian4D(device=device)
    state = torch.load(os.path.join(args.model_path, args.checkpoint), map_location=device,
                       weights_only=False)
    pc.restore(state)
    n_pts = pc.num_points
    it = args.iter

    bg = torch.tensor([1.0, 1.0, 1.0] if args.white_background else [0.0, 0.0, 0.0], device=device)
    lp = create_lpips(device)

    rows = []
    with torch.no_grad():
        for i, cam in enumerate(cams):
            img = render(cam, pc, bg)["render"].clamp(0, 1)
            gt = cam.original_image.clamp(0, 1)
            px = fx_test[i]
            rows.append(dict(
                frame=cam.image_name,
                time=float(render_te["frames"][i]["time"]),
                fx_gt=px,
                fx_assumed=fx_assumed,
                fx_err_pct=100.0 * abs(fx_assumed - px) / px,
                delta_fx_pct=100.0 * abs(px - fx_med) / fx_med,
                psnr=psnr(img, gt),
                ssim=ssim(img, gt),
                lpips=lpips(lp, img, gt),
            ))

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    with open(args.out_csv, "w") as f:
        f.write("scene,variant,iter,n_points,frame,time,fx_gt,fx_med_train,fy_med_train,"
                "fx_assumed,fx_err_pct,delta_fx_pct,psnr,ssim,lpips\n")
        for r in rows:
            f.write(f"{scene},{variant},{it},{n_pts},{r['frame']},{r['time']:.6f},"
                    f"{r['fx_gt']:.4f},{fx_med:.4f},{fy_med:.4f},{r['fx_assumed']:.4f},"
                    f"{r['fx_err_pct']:.4f},{r['delta_fx_pct']:.4f},"
                    f"{r['psnr']:.4f},{r['ssim']:.6f},{r['lpips']:.6f}\n")

    print(f"[{scene} {variant}] ckpt={args.checkpoint} it={it} n_points={n_pts} "
          f"frames={len(rows)}")
    print(f"  PSNR {np.mean([r['psnr'] for r in rows]):.2f}  "
          f"SSIM {np.mean([r['ssim'] for r in rows]):.4f}  "
          f"LPIPS {np.mean([r['lpips'] for r in rows]):.4f}")
    print(f"  wrote {args.out_csv}")


if __name__ == "__main__":
    main()

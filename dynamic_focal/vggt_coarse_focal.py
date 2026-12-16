#!/usr/bin/env python
"""VGGT-1B coarse per-frame focal extraction (Experiment R pin source).

Replicates the protocol audited in VGGT_OMEGA_FOCAL_DIAGNOSIS.md: overlapping
windows, official 9D pose encoding (absT_quaR_FoV) decoded with
pose_encoding_to_extri_intri, focal converted back to original-resolution
pixels, per-frame average over overlapping windows.

Output npz per scene: focal_px (n_train,), plus GT fx and times for scoring.
Absolute scale drift across windows is EXPECTED (diagnosed weakness) - the
Experiment R ratio graph supplies cross-window consistency and the frame-0
anchor fixes the absolute gauge, so this output is deliberately raw.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--window", type=int, default=20)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--model", default="facebook/VGGT-1B")
    args = ap.parse_args()

    scene_dir = Path(args.scene_dir)
    meta = json.loads((scene_dir / "transforms_train.json").read_text())
    frames = meta["frames"]
    def frame_path(f):
        fp = f["file_path"]
        p = scene_dir / fp
        if not p.exists() and not fp.endswith(".png"):
            p = scene_dir / (fp + ".png")
        return p

    paths = [frame_path(f) for f in frames]
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(p)
    n = len(paths)
    gt_fx = np.asarray([f["fl_x"] for f in frames], dtype=np.float64)

    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    model = VGGT.from_pretrained(args.model).to("cuda")
    model.eval()

    # per-frame focal accumulators (original-resolution pixels)
    acc = np.zeros(n)
    cnt = np.zeros(n)

    starts = list(range(0, n - args.window + 1, args.stride))
    if starts[-1] != n - args.window:
        starts.append(n - args.window)
    for w0 in starts:
        chunk = paths[w0:w0 + args.window]
        images = load_and_preprocess_images(chunk)
        Hr, Wr = int(images.shape[-2]), int(images.shape[-1])
        images = images[None].to("cuda")
        with torch.no_grad():
            preds = model(images)
        if "pose_enc" in preds:
            pose_enc = preds["pose_enc"]
        else:
            pose_enc = torch.stack(
                [preds[f"pose_enc_{i}"] for i in range(4)], dim=0
            ).mean(dim=0)  # (1, S, 9)
        _, intr = pose_encoding_to_extri_intri(pose_enc.cpu(),
                                               image_size_hw=(Hr, Wr))
        intr = intr[0].numpy()  # (S,3,3) in resized pixels
        fx_r = 0.5 * (intr[:, 0, 0] + intr[:, 1, 1])
        # original size: all frames share resolution in InFlux synth
        from PIL import Image
        W_o, H_o = Image.open(chunk[0]).size
        scale = (W_o / Wr + H_o / Hr) * 0.5
        fx_o = fx_r * scale
        for k in range(args.window):
            acc[w0 + k] += fx_o[k]
            cnt[w0 + k] += 1

    focal = acc / np.maximum(cnt, 1)
    err = np.median(np.abs(focal / gt_fx - 1))
    print(f"scene={scene_dir.name} frames={n} windows={len(starts)} "
          f"median_err={err:.4f}", flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, scene=scene_dir.name, focal_px=focal, gt_fx=gt_fx,
             times=np.asarray([f["time"] for f in frames]), counts=cnt)


if __name__ == "__main__":
    main()

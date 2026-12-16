#!/usr/bin/env python
"""VGGT-1B per-frame POSE extraction with cross-window chaining.

vggt_coarse_focal.py deliberately saved focal only; BA needs multi-view
CONSISTENT poses as its starting basin (chained essential-matrix VO proved
inconsistent: reprojection cost and focal accuracy were negatively correlated).
VGGT windows live in per-window gauges; consecutive windows are aligned on
their 10-frame overlap by Kabsch rotation alignment + Umeyama similarity on
camera centers, then composed into the first window's frame. Frame 0 is
finally mapped to identity (BA gauge). Focal is averaged over overlaps as
before.

Output npz: R_w2c (n,3,3), C (n,3), focal_px (n,), all in the frame-0 gauge.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation


def align_windows(Rl, Cl, Rg_prev, Cg_prev, idx_local, idx_global):
    """Similarity (s, Rq, tq) mapping window-local poses to the global gauge
    using overlapping frames: rotations by Procrustes, centers by Umeyama."""
    A = Rl[idx_local]           # (m,3,3) local rotations
    B = Rg_prev[idx_global]     # (m,3,3) global rotations of the same frames
    # rotation Procrustes: Rq B ≈ ... we want Rq such that Rq @ A ≈ B
    # minimize ||Rq A_i - B_i||_F over Rq -> Rq = U Vt of sum(A_i B_i^T)
    H = np.einsum('mij,mkj->jk', A, B)
    U, _, Vt = np.linalg.svd(H)
    Rq = Vt.T @ U.T
    if np.linalg.det(Rq) < 0:
        Vt[-1] *= -1
        Rq = Vt.T @ U.T
    # centers with rotation applied
    Pa = np.einsum('ij,mj->mi', Rq, Cl[idx_local])
    Pb = Cg_prev[idx_global]
    ma, mb = Pa.mean(0), Pb.mean(0)
    X = Pa - ma
    var_a = (X ** 2).sum()
    s = float(((Pb - mb) * X).sum() / var_a) if var_a > 1e-12 else 1.0
    tq = mb - s * ma
    return s, Rq, tq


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
        return p if p.exists() else scene_dir / (fp + ".png")

    paths = [frame_path(f) for f in frames]
    n = len(paths)
    gt_fx = np.asarray([f["fl_x"] for f in frames], dtype=np.float64)

    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from PIL import Image

    model = VGGT.from_pretrained(args.model).to("cuda")
    model.eval()

    starts = list(range(0, n - args.window + 1, args.stride))
    if starts[-1] != n - args.window:
        starts.append(n - args.window)

    Rg, Cg = None, None      # global gauge (frame-0-anchored later)
    f_acc = np.zeros(n)
    f_cnt = np.zeros(n)
    g_count = np.zeros(n)

    for w0 in starts:
        chunk = paths[w0:w0 + args.window]
        images = load_and_preprocess_images(chunk)
        Hr, Wr = int(images.shape[-2]), int(images.shape[-1])
        with torch.no_grad():
            preds = model(images[None].to("cuda"))
        pose_enc = preds["pose_enc"] if "pose_enc" in preds else torch.stack(
            [preds[f"pose_enc_{i}"] for i in range(4)], 0).mean(0)
        ext, intr = pose_encoding_to_extri_intri(pose_enc.cpu(),
                                                 image_size_hw=(Hr, Wr))
        ext = ext[0].numpy()                       # (S,3,4) world->cam
        intr = intr[0].numpy()                     # (S,3,3)
        Rl = ext[:, :3, :3]
        tl = ext[:, :3, 3]
        Cl = -np.einsum('mij,mj->mi', np.transpose(Rl, (0, 2, 1)), tl)
        fx_r = 0.5 * (intr[:, 0, 0] + intr[:, 1, 1])
        W_o, H_o = Image.open(chunk[0]).size
        scale = (W_o / Wr + H_o / Hr) * 0.5
        fx_o = fx_r * scale

        idx = np.arange(w0, w0 + args.window)
        if Rg is None:
            Rg = np.zeros((n, 3, 3))
            Cg = np.zeros((n, 3))
            Rg[idx] = Rl
            Cg[idx] = Cl
        else:
            ov = idx < (w0 + args.stride)          # overlap with previous gauge
            # previous global estimates exist for idx[ov]
            i_loc = np.flatnonzero(ov)
            i_glb = idx[ov]
            ok = g_count[i_glb] > 0
            if ok.sum() >= 3:
                s, Rq, tq = align_windows(Rl, Cl, Rg, Cg, i_loc[ok], i_glb[ok])
            else:
                s, Rq, tq = 1.0, np.eye(3), np.zeros(3)
            Rn = np.einsum('ij,mjk->mik', Rq, Rl)
            Cn = s * np.einsum('ij,mj->mi', Rq, Cl) + tq
            # write into global, averaging with existing estimates
            for k, fr in enumerate(idx):
                if g_count[fr] == 0:
                    Rg[fr] = Rn[k]
                    Cg[fr] = Cn[k]
                else:
                    # quaternion sign-safe averaging
                    q0 = Rotation.from_matrix(Rg[fr]).as_quat()
                    q1 = Rotation.from_matrix(Rn[k]).as_quat()
                    if np.dot(q0, q1) < 0:
                        q1 = -q1
                    q = q0 * (g_count[fr] / (g_count[fr] + 1)) + \
                        q1 * (1 / (g_count[fr] + 1))
                    Rg[fr] = Rotation.from_quat(q / np.linalg.norm(q)).as_matrix()
                    Cg[fr] = (Cg[fr] * g_count[fr] + Cn[k]) / (g_count[fr] + 1)
        g_count[idx] += 1
        f_acc[idx] += fx_o
        f_cnt[idx] += 1

    focal = f_acc / np.maximum(f_cnt, 1)

    # map gauge so frame 0 is identity: X_cam0 = R0 (X - C0)
    R0, C0 = Rg[0].copy(), Cg[0].copy()
    R_out = np.einsum('ij,mjk->mik', R0, Rg)
    C_out = np.einsum('ij,mj->mi', R0, Cg - C0)

    err = float(np.median(np.abs(focal / gt_fx - 1)))
    # rotation drift check: ||R_out[i] - R_vo?|| n/a; report center trajectory range
    print(f"scene={scene_dir.name} frames={n} windows={len(starts)} "
          f"focal_median_err={err:.4f} "
          f"C_range={np.linalg.norm(C_out.max(0)-C_out.min(0)):.2f}", flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, scene=scene_dir.name, R_w2c=R_out, C=C_out, focal_px=focal,
             gt_fx=gt_fx,
             times=np.asarray([f["time"] for f in frames]))


if __name__ == "__main__":
    main()

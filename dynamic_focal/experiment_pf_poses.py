#!/usr/bin/env python
"""Export PFNet global poses + focal -> scenes_pfnet/ for joint-GS training.

Sliding windows (stride 4) of PFNet predictions are chained into one global
gauge by similarity alignment on window overlaps (same recipe as
vggt_poses.py). Focal merged per-frame by median. Test-split cameras are
interpolated (GT-free). Output scene dirs carry the PFNet bundle
(poses + per-frame focal); 7DGS --joint_cam then refines residuals on top.

Usage: python experiment_pf_poses.py [train_state.pt]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_pfnet import PFNet, IN_H, IN_W  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402
from vggt_poses import align_windows  # noqa: E402

SCENES = {"070": HERE / "synth/indoors/indoors_000070",
          "523": HERE / "synth/indoors_full/indoors_000523"}
OUT = HERE / "scenes_pfnet"
STATE = sys.argv[1] if len(sys.argv) > 1 else str(
    HERE / "experiment_pfnet/train_state_r1.pt")


def rmat2quat(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        return np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s,
                         (R[1, 0] - R[0, 1]) / s, 0.25 * s])
    i = int(np.argmax([R[0, 0], R[1, 1], R[2, 2]]))
    if i == 0:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        return np.array([0.25 * s, (R[0, 1] + R[1, 0]) / s,
                         (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s])
    if i == 1:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        return np.array([(R[0, 1] + R[1, 0]) / s, 0.25 * s,
                         (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s])
    s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
    return np.array([(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s,
                     0.25 * s, (R[1, 0] - R[0, 1]) / s])


def quat2rmat(q):
    x, y, z, w = q / (np.linalg.norm(q) + 1e-12)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def w2c_to_blender(Rw, Ctr):
    ocv = np.eye(4)
    ocv[:3, :3] = Rw.T
    ocv[:3, 3] = Ctr
    out = ocv.copy()
    out[:, 1:3] *= -1.0
    return out


def main():
    from PIL import Image
    device = "cuda"
    model = PFNet().to(device)
    st = torch.load(STATE, map_location=device)
    own = dict(model.named_parameters())
    for k, v in st["delta"].items():
        own[k].data.copy_(v.float().to(device))
    model.eval()
    print(f"loaded PFNet {STATE} (step {st['step']})", flush=True)

    for name, sd in SCENES.items():
        meta = json.loads((sd / "transforms_train.json").read_text())
        n = len(meta["frames"])
        imgs = []
        for fr in meta["frames"]:
            p = sd / fr["file_path"]
            if not p.exists():
                p = p.with_suffix(".png")
            im = Image.open(p).convert("RGB").resize(
                (IN_W, IN_H), Image.BILINEAR)
            imgs.append(torch.from_numpy(np.asarray(im)).permute(2, 0, 1)
                        .float() / 255.0)
        Rg = np.zeros((n, 3, 3))
        Cg = np.zeros((n, 3))
        fvals = [[] for _ in range(n)]
        g_count = np.zeros(n)
        starts = list(range(0, n - 5, 4))
        if starts[-1] != n - 6:
            starts.append(n - 6)
        with torch.no_grad():
            for w0 in starts:
                w = torch.stack(imgs[w0:w0 + 6])[None].to(device)
                enc, _ = model(w)
                ext, _ = pose_encoding_to_extri_intri(
                    enc, image_size_hw=(IN_H, IN_W))
                Rl = ext[0, :, :3, :3].cpu().numpy()
                tl = ext[0, :, :3, 3].cpu().numpy()
                Cl = np.einsum("nij,nj->ni", np.transpose(Rl, (0, 2, 1)), -tl)
                fov_h = enc[0, :, 7].cpu().numpy()
                f = (720 / 2) / np.tan(np.clip(fov_h, 0.05, 3.0) / 2)
                idx = np.arange(w0, w0 + 6)
                if w0 == 0:
                    Rg[idx] = Rl
                    Cg[idx] = Cl
                else:
                    ov = idx <= (w0 + 3)
                    i_loc = np.flatnonzero(ov)
                    i_glb = idx[ov]
                    ok = g_count[i_glb] > 0
                    if ok.sum() >= 3:
                        s, Rq, tq = align_windows(
                            Rl, Cl, Rg, Cg, i_loc[ok], i_glb[ok])
                    else:
                        s, Rq, tq = 1.0, np.eye(3), np.zeros(3)
                    Rn = np.einsum("ij,mjk->mik", Rq, Rl)
                    Cn = s * np.einsum("ij,mj->mi", Rq, Cl) + tq
                    Rg[idx] = Rn
                    Cg[idx] = Cn
                for k in range(6):
                    fvals[w0 + k].append(f[k])
                g_count[idx] += 1
        focal = np.array([np.median(v) for v in fvals])
        print(f"{name}: gauge scale chained over {len(starts)} windows, "
              f"focal [{focal.min():.0f},{focal.max():.0f}]", flush=True)

        out = OUT / f"indoors_000{name}"
        out.mkdir(parents=True, exist_ok=True)
        tr_meta = json.loads((sd / "transforms_train.json").read_text())
        for fr, i in zip(tr_meta["frames"], range(n)):
            fr["transform_matrix"] = w2c_to_blender(Rg[i], Cg[i]).tolist()
            fr["fl_x"] = fr["fl_y"] = float(focal[i])
            fr["cx"], fr["cy"] = float(tr_meta["w"] / 2), float(tr_meta["h"] / 2)
        (out / "transforms_train.json").write_text(json.dumps(tr_meta))
        te_meta = json.loads((sd / "transforms_test.json").read_text())
        times_tr = np.array([f["time"] for f in tr_meta["frames"]])
        times_te = np.array([f["time"] for f in te_meta["frames"]])
        fv = np.exp(np.interp(times_te, times_tr, np.log(focal)))
        qtr = np.array([rmat2quat(Rg[i]) for i in range(n)])
        for k, fr in enumerate(te_meta["frames"]):
            t = fr["time"]
            j = int(np.clip(np.searchsorted(times_tr, t), 1, n - 1))
            a = (t - times_tr[j - 1]) / max(times_tr[j] - times_tr[j - 1], 1e-9)
            qa, qb = qtr[j - 1], qtr[j]
            if qa @ qb < 0:
                qb = -qb
            C_te = Cg[j - 1] * (1 - a) + Cg[j] * a
            fr["transform_matrix"] = w2c_to_blender(
                quat2rmat(qa * (1 - a) + qb * a), C_te).tolist()
            fr["fl_x"] = fr["fl_y"] = float(fv[k])
            fr["cx"], fr["cy"] = float(te_meta["w"] / 2), float(te_meta["h"] / 2)
        (out / "transforms_test.json").write_text(json.dumps(te_meta))
        link = out / "Image"
        if not link.exists():
            link.symlink_to(sd / "Image")
        print(f"{name}: prepared {out}", flush=True)


if __name__ == "__main__":
    main()

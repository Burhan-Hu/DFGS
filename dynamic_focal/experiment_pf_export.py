#!/usr/bin/env python
"""Export PFNet focal curves + gauge-free pose errors on the test scenes.

Uses the latest train_state.pt (fp16 delta over the VGGT base). Sliding
windows (stride 4) over each scene; focal merged by per-frame log-mean
(gauge-free, no window alignment needed); pose error reported as relative
rotation/translation vs GT within each window (also gauge-free).

Outputs:
  experiment_pfnet/pf_focal_{070,523}.npz   (focal curve at original px)
  experiment_pfnet/pf_eval.json             (metrics)
  experiment_pfnet/pf_curves_070_523.png    (f-frame plot vs GT & VGGT raw)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_pfnet import PFNet, IN_H, IN_W, rot_losses  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

SCENES = {"070": HERE / "synth/indoors/indoors_000070",
          "523": HERE / "synth/indoors_full/indoors_000523"}
STATE = HERE / "experiment_pfnet/train_state.pt"  # latest


def load_frames(sd):
    from PIL import Image
    meta = json.loads((sd / "transforms_train.json").read_text())
    imgs, gt_f = [], []
    for fr in meta["frames"]:
        p = sd / fr["file_path"]
        if not p.exists():
            p = p.with_suffix(".png")
        im = Image.open(p).convert("RGB").resize((IN_W, IN_H), Image.BILINEAR)
        imgs.append(torch.from_numpy(np.asarray(im)).permute(2, 0, 1)
                    .float() / 255.0)
        gt_f.append(float(fr["fl_x"]))
    return imgs, np.array(gt_f), np.array(
        [f["transform_matrix"] for f in meta["frames"]])


def gt_ext(mats):
    c2w = mats.astype(np.float64).copy()
    c2w[:, :3, 1:3] *= -1.0
    R = np.transpose(c2w[:, :3, :3], (0, 2, 1))
    C = c2w[:, :3, 3]
    t = np.einsum("nij,nj->ni", -R, C)
    return R, t


def main():
    device = "cuda"
    model = PFNet().to(device)
    st = torch.load(STATE, map_location=device)
    own = dict(model.named_parameters())
    for k, v in st["delta"].items():
        own[k].data.copy_(v.float().to(device))
    model.eval()
    print(f"loaded {STATE} (step {st['step']})", flush=True)

    report = {}
    curves = {}
    with torch.no_grad():
        for name, sd in SCENES.items():
            imgs, gt_f, mats = load_frames(sd)
            n = len(imgs)
            Rg, tg = gt_ext(mats)
            vals = [[] for _ in range(n)]
            rot_errs = []
            starts = list(range(0, n - 5, 4))
            if starts[-1] != n - 6:
                starts.append(n - 6)
            for s in starts:
                w = torch.stack(imgs[s:s + 6])[None].to(device)
                enc, _ = model(w)
                ext, _ = pose_encoding_to_extri_intri(
                    enc, image_size_hw=(IN_H, IN_W))
                Rp = ext[0, :, :3, :3].cpu().numpy()
                tp = ext[0, :, :3, 3].cpu().numpy()
                fov_h = enc[0, :, 7].cpu().numpy()
                f = (720 / 2) / np.tan(fov_h / 2)
                for k in range(6):
                    vals[s + k].append(f[k])
                Rp_t = torch.from_numpy(Rp).float()
                Rg_t = torch.from_numpy(Rg[s:s + 6]).float()
                i, j = torch.triu_indices(6, 6, offset=1)
                deg, _ = rot_losses(Rp_t[i] @ Rp_t[j].transpose(-1, -2),
                                    Rg_t[i] @ Rg_t[j].transpose(-1, -2))
                rot_errs += deg.tolist()
            f_pred = np.array([np.median(v) for v in vals])
            curves[name] = f_pred
            err = np.abs(f_pred / gt_f - 1)
            # VGGT raw focal for reference
            vg = np.load(HERE / f"experiment_r_vggt/vggt_focal_{name}.npz")
            key = "focal_px" if "focal_px" in vg else list(vg.keys())[0]
            vgf = vg[key][:n].astype(np.float64)
            vg_err = np.abs(vgf / gt_f - 1)
            report[name] = dict(
                focal_med=float(np.median(err)),
                focal_q90=float(np.quantile(err, 0.9)),
                vggt_focal_med=float(np.median(vg_err)),
                rot_med_deg=float(np.median(rot_errs)),
                rot_p90_deg=float(np.quantile(rot_errs, 0.9)),
            )
            np.savez(HERE / f"experiment_pfnet/pf_focal_{name}.npz",
                     focal=f_pred, gt=gt_f, vggt=vgf)
            print(name, json.dumps(report[name]), flush=True)

    (HERE / "experiment_pfnet/pf_eval.json").write_text(
        json.dumps({"step": int(st["step"]), "report": report}, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    for ax, (name, f_pred) in zip(axes, curves.items()):
        sd = SCENES[name]
        _, gt_f, _ = load_frames(sd)
        vg = np.load(HERE / f"experiment_r_vggt/vggt_focal_{name}.npz")
        key = "focal_px" if "focal_px" in vg else list(vg.keys())[0]
        vgf = vg[key][:len(gt_f)].astype(np.float64)
        fr = np.arange(len(gt_f))
        ax.plot(fr, gt_f, "k-", lw=2, label="GT")
        ax.plot(fr, vgf, color="tab:blue", lw=1.1, label="VGGT raw")
        ax.plot(fr, f_pred, color="tab:red", lw=1.3, label="PFNet")
        ax.set_ylabel(f"focal px [{name}]")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
    axes[1].set_xlabel("frame")
    fig.suptitle(f"PFNet (step {int(st['step'])}) focal curves vs GT / VGGT")
    fig.tight_layout()
    out = HERE / "experiment_pfnet/pf_curves_070_523.png"
    fig.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()

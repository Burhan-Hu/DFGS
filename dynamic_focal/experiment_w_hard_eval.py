#!/usr/bin/env python
"""Evaluate a W checkpoint on the RESERVED hard scenes 070/523 (real gap-1
and gap-2 pairs), protocol-identical to the Exp T/P2 gates."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_w import ZoomNet, SIZE, frame_path
from PIL import Image

def img_at(sd, meta, i):
    p = frame_path(sd, meta["frames"][i]["file_path"])
    im = Image.open(p).convert("RGB").resize((SIZE[1], SIZE[0]), Image.BILINEAR)
    return torch.from_numpy(np.asarray(im)).permute(2, 0, 1)[None].float().to("cuda") / 255.0

def main(ckpt):
    model = ZoomNet(32).to("cuda")
    model.load_state_dict(torch.load(ckpt, map_location="cuda"))
    model.eval()
    out = {}
    for name, sd in [("070", HERE / "synth/indoors/indoors_000070"),
                     ("523", HERE / "synth/indoors_full/indoors_000523")]:
        meta = json.loads((sd / "transforms_train.json").read_text())
        gt = np.array([fr["fl_x"] for fr in meta["frames"]])
        r = {}
        for gap in (1, 2):
            errs = []
            for i in range(0, len(gt) - gap):
                with torch.no_grad():
                    d = model(img_at(sd, meta, i), img_at(sd, meta, i + gap))[0, 0].item()
                errs.append(d - math.log(gt[i + gap] / gt[i]))
            errs = np.array(errs)
            r[f"gap{gap}"] = dict(r10=float((np.abs(errs) < 0.1).mean()),
                                  logrmse=float(np.sqrt((errs ** 2).mean())),
                                  med=float(np.median(np.abs(errs))))
        # single-frame absolute: anchored accumulation of gap-1 preds
        with torch.no_grad():
            d1 = [model(img_at(sd, meta, i), img_at(sd, meta, i + 1))[0, 0].item()
                  for i in range(len(gt) - 1)]
        chain = np.concatenate([[0.0], np.cumsum(d1)])
        abs_raw = gt[0] * np.exp(chain)
        r["single_raw"] = dict(
            r10=float(np.mean(np.abs(abs_raw / gt - 1) < 0.1)),
            med=float(np.median(np.abs(abs_raw / gt - 1))))
        # curve-level via production integrate_curve (robust fusion)
        sys.path.insert(0, str(HERE))
        from feature_focal_trend import integrate_curve
        rows = [dict(i=i, j=i + 1, log_ratio=d1[i], inliers=200,
                     inlier_ratio=0.9, median_error=1.0, coverage=0.5)
                for i in range(len(gt) - 1)]
        g = integrate_curve(len(gt), rows, curvature=0.03,
                            allow_disconnected=True)
        abs_int = gt[0] * np.exp(g)
        r["single_integrated"] = dict(
            r10=float(np.mean(np.abs(abs_int / gt - 1) < 0.1)),
            med=float(np.median(np.abs(abs_int / gt - 1))))
        out[name] = r
        print(f"{name}: single-frame R@10 raw={r['single_raw']['r10']*100:.1f}% "
              f"integrated={r['single_integrated']['r10']*100:.1f}% "
              f"(med {r['single_integrated']['med']*100:.1f}%)", flush=True)
        print(f"{name}: gap1 R@10={r['gap1']['r10']*100:.1f}% "
              f"logRMSE={r['gap1']['logrmse']:.3f} med={r['gap1']['med']*100:.1f}% | "
              f"gap2 R@10={r['gap2']['r10']*100:.1f}%", flush=True)
    stem = Path(ckpt).stem
    (HERE / "experiment_w" / f"hard_eval_{stem}.json").write_text(json.dumps(out, indent=2))

if __name__ == "__main__":
    main(sys.argv[1])

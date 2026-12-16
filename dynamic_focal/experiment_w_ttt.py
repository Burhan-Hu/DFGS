#!/usr/bin/env python
"""Experiment W Stage 3: test-time TTT of the <10K head.

Freeze encoder E; adapt only head H per test sequence on the triplet-closure
objective (GT-free):
    L = E_triplets || h(i,k) - (h(i,j) + h(j,k)) ||^2 + nu * ||th_H - th_H0||^2
nu trust-region prevents the trivial all-zero solution and keeps H in the
pretrained basin. GT is used ONLY for scoring (identical pre/post protocol).
"""
import argparse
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


def load_frames(sd):
    meta = json.loads((sd / "transforms_train.json").read_text())
    gt = np.array([fr["fl_x"] for fr in meta["frames"]])
    imgs = []
    for fr in meta["frames"]:
        p = frame_path(sd, fr["file_path"])
        im = Image.open(p).convert("RGB").resize((SIZE[1], SIZE[0]),
                                                 Image.BILINEAR)
        imgs.append(torch.from_numpy(np.asarray(im)).permute(2, 0, 1)
                    .float() / 255.0)
    return imgs, gt


@torch.no_grad()
def pair_eval(model, imgs, gt, gap):
    errs = []
    for i in range(0, len(gt) - gap):
        d = model(imgs[i][None].cuda(), imgs[i + gap][None].cuda())[0, 0].item()
        errs.append(d - math.log(gt[i + gap] / gt[i]))
    errs = np.array(errs)
    return dict(r10=float((np.abs(errs) < 0.1).mean()),
                logrmse=float(np.sqrt((errs ** 2).mean())))


def ttt(model, imgs, steps=300, lr=1e-3, nu=0.05, batch=24, seed=0,
        rounds=1):
    # multi-round TTT (TTT3R-style looping): each round re-anchors the trust
    # region at the current head and anneals nu so the head can move deeper
    # into the closure-consistency manifold without drifting to the trivial
    # all-zero solution.
    nus = [nu * (0.4 ** r) for r in range(rounds)]
    rng = np.random.default_rng(seed)
    for p in model.E.parameters():
        p.requires_grad_(False)
    n = len(imgs)
    for r in range(rounds):
        th0 = {k: v.detach().clone()
               for k, v in model.H.state_dict().items()}
        opt = torch.optim.AdamW(model.H.parameters(), lr=lr, weight_decay=0.0)
        nu_r = nus[r]
        for _ in range(steps):
            anchor = rng.integers(0, n - 2, size=batch)
            xa = torch.stack([imgs[i] for i in anchor]).cuda()
            xb = torch.stack([imgs[i + 1] for i in anchor]).cuda()
            xc = torch.stack([imgs[i + 2] for i in anchor]).cuda()
            h_ij = model(xa, xb)
            h_jk = model(xb, xc)
            h_ik = model(xa, xc)
            l_clo = ((h_ik - (h_ij + h_jk)) ** 2).mean()
            l_tr = sum(((p - th0[k].to(p.device)) ** 2).sum()
                       for k, p in model.H.named_parameters())
            loss = l_clo + nu_r * l_tr
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"    round {r}: nu={nu_r:.3f} clo={l_clo.item():.5f}",
              flush=True)
    return model


def gen_pairs(ckpt, out_path):
    """TTT the head per scene, then save gap-1/gap-2 dlogf predictions."""
    saved = {}
    for name, sd in [("070", HERE / "synth/indoors/indoors_000070"),
                     ("523", HERE / "synth/indoors_full/indoors_000523")]:
        imgs, gt = load_frames(sd)
        model = ZoomNet(32).cuda()
        model.load_state_dict(torch.load(ckpt, map_location="cuda"))
        model.eval()
        ttt(model, imgs, steps=300, nu=0.05)
        with torch.no_grad():
            d1 = [model(imgs[i][None].cuda(), imgs[i + 1][None].cuda())[0, 0].item()
                  for i in range(len(imgs) - 1)]
            d2 = [model(imgs[i][None].cuda(), imgs[i + 2][None].cuda())[0, 0].item()
                  for i in range(len(imgs) - 2)]
        np.savez(out_path / f"w_ttt_{name}.npz", d1=np.array(d1), d2=np.array(d2))
        print(f"saved {name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="experiment_w/ckpt_010000.pt")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--nu", type=float, default=0.05)
    ap.add_argument("--rounds", type=int, default=1)
    args = ap.parse_args()

    for name, sd in [("070", HERE / "synth/indoors/indoors_000070"),
                     ("523", HERE / "synth/indoors_full/indoors_000523")]:
        imgs, gt = load_frames(sd)
        model = ZoomNet(32).cuda()
        model.load_state_dict(torch.load(args.ckpt, map_location="cuda"))
        model.eval()
        pre1 = pair_eval(model, imgs, gt, 1)
        pre2 = pair_eval(model, imgs, gt, 2)
        ttt(model, imgs, steps=args.steps, nu=args.nu, rounds=args.rounds)
        post1 = pair_eval(model, imgs, gt, 1)
        post2 = pair_eval(model, imgs, gt, 2)
        print(f"{name}: gap1 R@10 {pre1['r10']*100:.1f}->{post1['r10']*100:.1f}% "
              f"logRMSE {pre1['logrmse']:.3f}->{post1['logrmse']:.3f} | "
              f"gap2 R@10 {pre2['r10']*100:.1f}->{post2['r10']*100:.1f}% "
              f"logRMSE {pre2['logrmse']:.3f}->{post2['logrmse']:.3f}",
              flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--gen":
        gen_pairs(sys.argv[2], HERE / "experiment_w")
    else:
        main()

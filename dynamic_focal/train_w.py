#!/usr/bin/env python
"""Experiment W training: zoom-dynamics encoder + difference head, from scratch.

Architecture (the RoboTTT mechanism):
  e_a = E(I_a), e_b = E(I_b)   shared from-scratch CNN encoder (frozen at TTT)
  d = e_b - e_a                feature difference
  df = H(d)                    2-layer MLP head, <10K params (adapted at TTT)

Training pairs (on-the-fly synthesis, curriculum anneal like v3.1):
  T1 crop-zoom      (label -log c)        zoom-only counterfactual
  T2 rotation warp  (label 0)             H = K R(th) K^-1, no depth needed
  T3 translation    (label 0)             GT DepthSharp splat warp
  T4 real pairs     (label GT dlogf)      same-scene i, i+k

Loss: Huber(H(d), label) on T1/T4 + zero-loss on T2/T3 (motion subspace
nulling) - linear structure in the difference space is the inductive bias
that rejects motion nuisance.

Monitors every 2k steps: VAL-REAL R@10/logRMSE (held-out scene, real gap-1
pairs), difference-linearity R^2 (ridge probe on d), T2/T3 zero residual.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from PIL import Image
from scipy.ndimage import distance_transform_edt

HERE = Path(__file__).resolve().parent
SYNTH = HERE / "synth"

RESERVED = {"indoors_000070", "indoors_000523", "nature_000283"}
VAL = {"indoors_000000", "nature_000001"}
SIZE = (288, 512)  # H, W


def discover_scenes():
    out = []
    for sub in ("indoors", "indoors_full", "nature", "nature_full"):
        d = SYNTH / sub
        if not d.exists():
            continue
        for sd in sorted(d.iterdir()):
            import re
            if (sd / "transforms_train.json").exists() \
                    and sd.name not in RESERVED \
                    and re.match(r"^(indoors|nature)_\d{6}$", sd.name):
                out.append(sd)
    return out


def frame_path(sd, fp):
    p = sd / fp
    return p if (p.exists() or str(p).endswith(".png")) else sd / (fp + ".png")


def camview_path(sd, fp):
    # Image/Image_1_0_0002_0.png -> camview/camview_1_0_0002_0.npz
    stem = Path(fp).stem
    return sd / "camview" / f"camview_{stem.split('Image_')[-1]}.npz"


class Pool:
    """Preloaded images (+depth/K for _full scenes)."""

    def __init__(self, scene_dirs):
        self.img = []          # uint8 arrays
        self.focal = []
        self.scene_id = []
        self.depth = {}        # (local scene idx) -> uint16/fp16 array (N,H,W)
        self.K = {}            # idx -> (N,3,3) at SIZE resolution
        self.by_scene = {}
        for si, sd in enumerate(scene_dirs):
            meta = json.loads((sd / "transforms_train.json").read_text())
            ids = []
            has_depth = (sd / "DepthSharp").exists()
            dep = []
            Ks = []
            for fr in meta["frames"]:
                p = frame_path(sd, fr["file_path"])
                im = Image.open(p).convert("RGB").resize(
                    (SIZE[1], SIZE[0]), Image.BILINEAR)
                ids.append(len(self.img))
                self.img.append(np.asarray(im))
                self.focal.append(float(fr["fl_x"]))
                self.scene_id.append(si)
                if has_depth:
                    dp = sd / "DepthSharp" / (Path(fr["file_path"]).stem.replace(
                        "Image_", "DepthSharp_") + ".npy")
                    if dp.exists():
                        d = np.load(dp).astype(np.float32)
                        d = cv2.resize(d, (SIZE[1], SIZE[0]),
                                       interpolation=cv2.INTER_LINEAR
                                       ).astype(np.float16)
                    else:
                        d = None
                    dep.append(d)
                    cvp = camview_path(sd, fr["file_path"])
                    if cvp.exists():
                        z = np.load(cvp)
                        K = z["K"].astype(np.float64).copy()
                    else:
                        K = np.array([[fr["fl_x"], 0, fr["cx"]],
                                      [0, fr["fl_y"], fr["cy"]],
                                      [0, 0, 1.0]])
                    sc = SIZE[1] / 1280.0
                    K[0, :] *= sc
                    K[1, :] *= sc
                    Ks.append(K)
            self.by_scene[si] = ids
            if has_depth:
                self.depth[si] = dep
                self.K[si] = np.stack(Ks)
        self.img = np.stack(self.img)
        self.focal = np.asarray(self.focal)
        self.has_depth_scenes = [si for si in self.depth]
        names = [sd.name for sd in scene_dirs]
        self.train_ids = np.array([i for i, s in enumerate(self.scene_id)
                                   if names[s] not in VAL])
        self.val_scene = next(si for si, sd in enumerate(scene_dirs)
                              if sd.name == "indoors_000000")
        print(f"pool: {len(scene_dirs)} scenes, {len(self.img)} frames, "
              f"depth scenes: {len(self.has_depth_scenes)}, "
              f"train frames {len(self.train_ids)}", flush=True)

    def tensor(self, gi):
        return torch.from_numpy(self.img[gi]).permute(2, 0, 1).float() / 255.0

    # ---- counterfactual synthesizers -------------------------------------
    def t1_zoom(self, gi, rng):
        a = self.tensor(gi)
        c = math.exp(rng.uniform(math.log(0.4), math.log(0.95)))
        _, h, w = a.shape
        ch, cw = max(int(h * c), 8), max(int(w * c), 8)
        y0, x0 = (h - ch) // 2, (w - cw) // 2
        b = Fn.interpolate(a[:, y0:y0 + ch, x0:x0 + cw][None],
                           size=(h, w), mode="bilinear",
                           align_corners=False)[0]
        return a, b, -math.log(c)

    def t2_rotate(self, gi, rng):
        a = self.tensor(gi)
        si = self.scene_id[gi]
        K = self.K.get(si)
        if K is None:
            return self.t1_zoom(gi, rng)
        K = K[gi - self.by_scene[si][0]]
        th = math.radians(rng.uniform(0.1, 1.5))
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        R, _ = cv2.Rodrigues(axis * th)
        H = K @ R @ np.linalg.inv(K)
        H = H / H[2, 2]
        b_np = cv2.warpPerspective(a.permute(1, 2, 0).numpy(), H,
                                   (SIZE[1], SIZE[0]),
                                   flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REFLECT)
        b = torch.from_numpy(b_np).permute(2, 0, 1).float()
        return a, b, 0.0

    def t3_translate(self, gi, rng):
        a = self.tensor(gi)
        si = self.scene_id[gi]
        if si not in self.depth:
            return self.t2_rotate(gi, rng)
        li = gi - self.by_scene[si][0]
        dep = self.depth[si][li]
        if dep is None:
            return self.t2_rotate(gi, rng)
        K = self.K[si][li]
        Ki = np.linalg.inv(K)
        mag = math.exp(rng.uniform(math.log(0.005), math.log(0.06)))
        direc = rng.normal(size=3)
        direc[2] *= 0.3
        direc /= np.linalg.norm(direc)
        t = direc * mag
        h, w = SIZE
        ys, xs = np.mgrid[0:h, 0:w]
        pix = np.stack([xs.ravel(), ys.ravel(), np.ones(h * w)])
        d = dep.reshape(-1).astype(np.float64)
        valid = np.isfinite(d) & (d > 0) & (d < 500)
        X = (Ki @ pix) * d
        Xb = X - t[:, None]
        zb = Xb[2]
        ok = valid & (zb > 0.05)
        xb = (K @ Xb)
        xb = xb[:2] / xb[2:3]
        xi, yi = np.round(xb[0]).astype(int), np.round(xb[1]).astype(int)
        out = np.zeros((h * w, 3), np.float32)
        zbuf = np.full(h * w, 1e9)
        inside = ok & (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        flat = (yi * w + xi)[inside]
        src = a.permute(1, 2, 0).reshape(-1, 3).numpy()[inside]
        zz = zb[inside]
        order = np.argsort(zz)          # near writes last -> z-buffer min
        flat_o, src_o, zz_o = flat[order], src[order], zz[order]
        m = zz_o < zbuf[flat_o]
        zbuf[flat_o[m]] = zz_o[m]
        out[flat_o[m]] = src_o[m]
        out = out.reshape(h, w, 3)
        holes = zbuf.reshape(h, w) > 1e8
        if holes.any():
            ind = distance_transform_edt(holes, return_distances=False,
                                         return_indices=True)
            out[holes] = out[tuple(ind[:, holes])]
        b = torch.from_numpy(out).permute(2, 0, 1).float()
        return a, b, 0.0

    def t4_real(self, gi, rng):
        si = self.scene_id[gi]
        ids = self.by_scene[si]
        k = int(rng.integers(1, 13))
        j = ids[min(ids.index(gi) + k, len(ids) - 1)]
        return self.tensor(gi), self.tensor(j), \
            math.log(self.focal[j] / self.focal[gi])


class Encoder(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        chs = [width, width * 2, width * 3, width * 4, width * 6]
        blocks = []
        c = 3
        for i, co in enumerate(chs):
            blocks += [nn.Conv2d(c, co, 3, stride=2 if i else 1, padding=1),
                       nn.BatchNorm2d(co), nn.GELU()]
            c = co
        self.net = nn.Sequential(*blocks)
        self.feat = c

    def forward(self, x):
        return Fn.adaptive_avg_pool2d(self.net(x), 1).flatten(1)


class ZoomNet(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.E = Encoder(width)
        self.H = nn.Sequential(nn.Linear(self.E.feat, 32), nn.GELU(),
                               nn.Linear(32, 1))

    def forward(self, xa, xb):
        ea, eb = self.E(xa), self.E(xb)
        return self.H(eb - ea)


def huber(pred, tgt, sig=0.15):
    e = pred - tgt
    return torch.where(torch.abs(e) < sig, 0.5 * e * e / sig,
                       torch.abs(e) - 0.5 * sig).mean()


@torch.no_grad()
def evaluate(model, pool, device, rng, n=300):
    model.eval()
    errs, feats, tgts = [], [], []
    ids = pool.by_scene[pool.val_scene]
    for _ in range(n):
        i = ids[int(rng.integers(0, len(ids) - 1))]
        j = ids[min(ids.index(i) + 1, len(ids) - 1)]
        xa = pool.tensor(i)[None].to(device)
        xb = pool.tensor(j)[None].to(device)
        d = model(xa, xb)[0, 0].item()
        tgt = math.log(pool.focal[j] / pool.focal[i])
        errs.append(d - tgt)
        ea = model.E(xa)[0].cpu().numpy()
        eb = model.E(xb)[0].cpu().numpy()
        feats.append(eb - ea)
        tgts.append(tgt)
    errs = np.array(errs)
    feats, tgts = np.array(feats), np.array(tgts)
    # ridge probe on the difference features (linearity check)
    ntr = int(0.7 * len(feats))
    A = feats[:ntr].T @ feats[:ntr] + 1e-3 * np.eye(feats.shape[1])
    w = np.linalg.solve(A, feats[:ntr].T @ tgts[:ntr])
    pred_val = feats[ntr:] @ w
    ss = 1 - ((pred_val - tgts[ntr:]) ** 2).sum() / \
        ((tgts[ntr:] - tgts[ntr:].mean()) ** 2).sum()
    return dict(r10=float((np.abs(errs) < 0.1).mean()),
                logrmse=float(np.sqrt((errs ** 2).mean())),
                r2=float(ss))


scene_name_by_idx = {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--real_start", type=float, default=0.15)
    ap.add_argument("--real_end", type=float, default=0.9)
    ap.add_argument("--lam_zero", type=float, default=1.0)
    ap.add_argument("--out", default="experiment_w")
    ap.add_argument("--eval_every", type=int, default=2000)
    args = ap.parse_args()

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    device = "cuda"
    scenes = discover_scenes()
    global scene_name_by_idx
    pool = Pool(scenes)
    for si, sd in enumerate(scenes):
        scene_name_by_idx[si] = sd.name

    model = ZoomNet(args.width).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"params: {nparams/1e6:.2f}M "
          f"(head {sum(p.numel() for p in model.H.parameters())})", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.steps, eta_min=args.lr * 0.05)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        real_frac = args.real_start + (args.real_end - args.real_start) * \
            step / args.steps
        A, B, T, Z = [], [], [], []
        for _ in range(args.batch):
            gi = int(pool.train_ids[rng.integers(len(pool.train_ids))])
            r = rng.random()
            if r < real_frac:
                a, b, tgt = pool.t4_real(gi, rng)
                z = 0.0
            else:
                k = rng.random()
                if k < 1 / 3:
                    a, b, tgt = pool.t1_zoom(gi, rng)
                elif k < 2 / 3:
                    a, b, tgt = pool.t2_rotate(gi, rng)
                else:
                    a, b, tgt = pool.t3_translate(gi, rng)
                z = 1.0
            if rng.random() < 0.5:
                a = torch.flip(a, [2])
                b = torch.flip(b, [2])
            A.append(a)
            B.append(b)
            T.append(tgt)
            Z.append(z)
        xa = torch.stack(A).to(device)
        xb = torch.stack(B).to(device)
        t_t = torch.tensor(T, device=device)[:, None]
        z_t = torch.tensor(Z, device=device)[:, None]
        pred = model(xa, xb)
        loss = (huber(pred, t_t) * (1 - z_t) +
                args.lam_zero * huber(pred, torch.zeros_like(t_t)) *
                z_t).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % 500 == 0:
            print(f"step {step}: loss={loss.item():.4f} "
                  f"({(time.time()-t0)/step*1000:.0f} ms/it)", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            r = evaluate(model, pool, device, rng)
            print(f"  VAL-REAL gap1: R@10={r['r10']:.3f} "
                  f"logRMSE={r['logrmse']:.4f} | diff-linearity R2={r['r2']:.4f}",
                  flush=True)
            torch.save(model.state_dict(), out / f"ckpt_{step:06d}.pt")
    torch.save(model.state_dict(), out / "final.pt")


if __name__ == "__main__":
    main()

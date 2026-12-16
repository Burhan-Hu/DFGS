#!/usr/bin/env python
"""Sliding-window frozen-pose BA for the full focal curve (Experiment S2).

Motivation (measured in Experiment S):
- frozen VGGT poses on a 40-frame window: focal median 2.53% (oracle-class,
  vs VGGT raw 17.9%) - tracks DO carry the focal information when pose drift
  inside the window is small;
- frozen poses on the full 220-frame scene: 18.8-20.4% - the 21-window chained
  VGGT poses accumulate alignment drift, and a frozen focal absorbs it.
So: run the validated frozen-pose BA inside overlapping 40-frame windows
(pose drift stays at the 2-window scale), then merge per-window log-focal
splines by distance-weighted averaging in overlaps. Frame-0 GT anchor fixes
the global gauge; per-window curves are already anchored to the same frame-0
at the spline level only if the window contains frame 0 - therefore each
window's curve is re-anchored to the GLOBAL running curve at the window's
first frame before merging (sequential propagation, like integrate_curve's
gauge but locally validated).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import experiment_s_ba as S
from ba_solver import solve_lm
from feature_focal_trend import load_scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", required=True)
    ap.add_argument("--match_cache", required=True)
    ap.add_argument("--vggt_npz", required=True)
    ap.add_argument("--poses_npz", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--window", type=int, default=40)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--knots", type=int, default=8)
    ap.add_argument("--max_tracks", type=int, default=12000)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--lam_pose", type=float, default=1e12)
    ap.add_argument("--ratio_npz", default="", help="W+TTT dlogf predictions")
    ap.add_argument("--w_ratio", type=float, default=0.0)
    ap.add_argument("--lam", type=float, default=0.3)
    args = ap.parse_args()

    scene = load_scene(Path(args.scene_dir), with_gt=True)
    gt = scene.gt_focal
    z = np.load(args.vggt_npz)
    vggt = z["focal_px"].astype(np.float64)
    zp = np.load(args.poses_npz)
    R_all, C_all = zp["R_w2c"], zp["C"]
    n = len(scene.images)
    pp = (scene.size[0] / 2.0, scene.size[1] / 2.0)
    times = scene.times

    gap1 = S.load_gap_pairs(args.match_cache, gap=1)
    ratio = None
    if args.ratio_npz and args.w_ratio > 0:
        zr = np.load(args.ratio_npz)
        d1, d2 = zr["d1"], zr["d2"]
        ia, ib, val = [], [], []
        for i in range(len(d1)):
            ia.append(i); ib.append(i + 1); val.append(d1[i])
        for i in range(len(d2)):
            ia.append(i); ib.append(i + 2); val.append(d2[i])
        ratio = (np.array(ia), np.array(ib), np.array(val),
                 np.full(len(ia), args.w_ratio))
        print(f"ratio obs loaded: {len(ia)} pairs, w={args.w_ratio}",
              flush=True)
    f_anchor = float(gt[0])

    # global log-curve accumulator (weighted mean)
    acc = np.zeros(n)
    wacc = np.zeros(n)

    starts = list(range(0, n - args.window + 1, args.stride))
    if starts[-1] != n - args.window:
        starts.append(n - args.window)
    logf_global_at = {}   # frame -> anchored logf from already-merged curve

    for w0 in starts:
        w1 = w0 + args.window
        sub = [(g[0] - w0, g[1], g[2], g[3]) for g in gap1
               if w0 <= g[0] < w1 - 1]
        tracks = [t for t in S.build_tracks(sub, args.window, min_len=3)
                  if t[-1][0] < args.window]
        # prune (same rule as experiment_s_ba)
        keep = np.ones(len(tracks), bool)
        Xl = []
        Rl = R_all[w0:w1]
        Cl = C_all[w0:w1]
        fl = vggt[w0:w1].copy()
        if w0 == 0:
            fl[0] = f_anchor
        for k, t in enumerate(tracks):
            (fa, xa) = t[0]
            (fb, xb) = t[-1]
            Xk, ok = S.triangulate_dlt(Rl[fa], Cl[fa], fl[fa], Rl[fb],
                                       Cl[fb], fl[fb], pp, xa[None, :],
                                       xb[None, :])
            Xl.append(Xk[0])
            zs = []
            good = True
            for fr, xy in t:
                d = Xk[0] - Cl[fr]
                zc = float((Rl[fr] @ d)[2])
                zs.append(zc)
                pr = fl[fr] * (Rl[fr] @ d)[:2] / \
                    (zc if abs(zc) > 1e-9 else 1e-9) + np.asarray(pp)
                if np.linalg.norm(pr - xy) > 10.0:
                    good = False
                    break
            if not good or min(zs) < 0.15 or max(zs) > 1e4:
                keep[k] = False
        tracks = [t for k, t in enumerate(tracks) if keep[k]]
        if len(tracks) < 50:
            print(f"win {w0}: {len(tracks)} tracks after prune, skipped",
                  flush=True)
            continue
        X_init = np.stack(Xl)[keep]
        obs_f = np.array([fr for t in tracks for fr, xy in t])
        obs_t = np.array([k for k, t in enumerate(tracks) for _ in t])
        obs_xy = np.array([xy for t in tracks for fr, xy in t])
        if len(tracks) < 200:
            print(f"win {w0}: only {len(tracks)} tracks, skipped", flush=True)
            continue
        Bw, _ = S.hat_basis(times[w0:w1], args.knots)
        kk = [np.flatnonzero(Bw[fr] > 0) for fr in range(args.window)]
        kni = np.array([k2 if len(k2) == 2 else np.pad(k2, (0, 2 - len(k2)))
                        for k2 in kk])
        ro = None
        if ratio is not None:
            m = (ratio[0] >= w0) & (ratio[1] < w1)
            if m.sum():
                ro = (ratio[0][m] - w0, ratio[1][m] - w0, ratio[2][m],
                      ratio[3][m])
        sol = solve_lm(Rl, Cl, np.log(fl), X_init, Bw, kni, obs_f, obs_t,
                       obs_xy, pp, f_anchor, lam_smooth=args.lam,
                       iters=args.iters, lam_pose=args.lam_pose, verbose=False,
                       ratio_obs=ro)
        logf_w = Bw @ sol["theta"]              # (window,) free gauge
        # re-anchor window curve to the global curve at the overlap frame:
        # shift so that at the window's first frame it agrees with the global
        # estimate (if that frame is already observed); else pin to the
        # running VGGT-free curve anchored at frame 0.
        if w0 == 0:
            shift = float(logf_w[0]) - np.log(f_anchor)
        else:
            # use the global curve value at frame w0 (from previous windows)
            if w0 in logf_global_at:
                shift = float(logf_w[0]) - logf_global_at[w0]
            else:
                shift = float(logf_w[0]) - np.log(f_anchor) - \
                    float(np.log(vggt[w0]) - np.log(vggt[0]))
        if abs(shift) > 0.15:
            print(f"win {w0}: shift {shift:+.3f} exceeds gate, rejected",
                  flush=True)
            continue
        lw = logf_w - shift
        for i in range(args.window):
            d = min(i, args.window - 1 - i) + 1.0   # distance-to-edge weight
            acc[w0 + i] += d * lw[i]
            wacc[w0 + i] += d
        for fr in (w0, min(w1 - 1, n - 1)):
            logf_global_at[fr] = float(lw[fr - w0])
        print(f"win {w0}-{w1}: tracks={len(tracks)} shift={shift:+.3f}",
              flush=True)

    covered = wacc > 0
    logf = np.where(covered, acc / np.maximum(wacc, 1e-9), np.log(vggt))
    # fill uncovered frames from VGGT's shape, normalized to the curve's gauge
    good = covered & (np.arange(n) > 0)
    if good.any():
        base_shift = float(logf[np.flatnonzero(good)[0]] -
                           np.log(vggt[np.flatnonzero(good)[0]]))
        logf = np.where(covered, logf, np.log(vggt) + base_shift)
    logf[0] = np.log(f_anchor)
    g = logf - logf[0]
    anchored = f_anchor * np.exp(g)
    med = float(np.median(np.abs(anchored / gt - 1)))
    r10 = float(np.mean(np.abs(anchored / gt - 1) < 0.1))
    vggt_med = float(np.median(np.abs(vggt / gt - 1)))
    print(f"RESULT {Path(args.scene_dir).name}: S2 median={med:.4f} "
          f"R@10={r10:.3f} | VGGT raw={vggt_med:.4f}", flush=True)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"{Path(args.scene_dir).name}_s2.npz", logf=logf, gt=gt,
             vggt=vggt)
    (out / f"{Path(args.scene_dir).name}_s2.json").write_text(json.dumps(dict(
        experiment="S2-slidingwindow-BA", scene=Path(args.scene_dir).name,
        frames=n, window=args.window, stride=args.stride, knots=args.knots,
        ba_median_error=med, ba_r10=r10, vggt_raw_median=vggt_med,
        gt_usage="GT poses never used; frame-0 GT focal anchor; GT scoring",
    ), indent=2))


if __name__ == "__main__":
    main()

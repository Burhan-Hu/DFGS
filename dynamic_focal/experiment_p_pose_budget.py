#!/usr/bin/env python
"""Experiment P: pose-source budget for epipolar focal-ratio estimation.

Question (2026-12-15): Experiment N consumes GT poses (relative R,t per pair).
InFlux-Real provides GT focal but no GT poses, so a pose replacement is
mandatory. Before choosing one, quantify how accurate the replacement must be,
and whether pose-free pair self-calibration can remove the dependency entirely.

Modes per synthetic two-view case (known ground truth, LoFTR-like 0.4 px noise):
  M1  current protocol: estimate_pair with NOISY fixed (R,t)        -> cost of trusting a pose estimator as-is
  M2  pose-free: F (8-pt) -> per-rho E decomposition -> joint GN refinement of
      {R (rotvec), t (unit dir), log_ratio} from correspondences only
  M3  hybrid rescue: M2 refinement initialised at the NOISY (R,t)  -> is a
      mediocre pose estimator sufficient as *initialisation*?

Perturbation model: R_ba' = expmap(sigma*g) @ R_ba ; t_ba' = expmap(sigma*g2) @ t_ba
(g, g2 iid N(0,I) rotation vectors, sigma in degrees). This is exactly the
quantity a feed-forward pose estimator (e.g. VGGT) would get wrong.

Pre-registered gates (same discipline as A-N):
  * production feature_focal_trend.py untouched (SHA-256 checked below);
  * accuracy metric |log_ratio_hat - log_ratio_true| on ACCEPTED pairs only,
    plus acceptance rate (production consensus gates);
  * negative control: shuffled correspondences must be rejected in all modes;
  * report per-cell median/p90 and pose rotation error of recovered R (M2/M3).

Verdict thresholds (fixed in advance):
  * M1 keeps median |log-ratio error| <= 0.5% up to sigma_rot = T  -> pose
    estimators with error <= T can be dropped in as-is;
  * M2 median <= 1% across zoom levels                        -> pose-free
    pair estimation replaces GT poses for the ratio graph;
  * M3 statistically matches M2                                -> even a coarse
    pose prior suffices as initialisation.
"""

import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from experiment_n_epipolar_ratio import (  # noqa: E402
    _skew, estimate_pair, synthetic_case,
)

PROD_SHA = "4874420beccad43fcc5ba44e3fba9d165c5db23e096a4429ca41b8bcdcf27ef4"

PP = (640.0, 360.0)
F_A = 1200.0
NOISE_PX = 0.4
BASELINE = 0.08
SEEDS = 30
SIGMAS_DEG = [0.0, 0.05, 0.1, 0.3, 0.5, 1.0]
LOG_RATIOS = [0.0, 0.4055, 0.6931, 1.3863]  # zoom x1, x1.5, x2, x4


def expmap(rvec):
    return Rotation.from_rotvec(rvec).as_matrix()


def perturb_pose(R, t, sigma_deg, rng):
    if sigma_deg == 0.0:
        return R.copy(), t.copy()
    s = math.radians(sigma_deg)
    Rp = expmap(rng.normal(0, s, 3)) @ R
    tp = expmap(rng.normal(0, s, 3)) @ t
    return Rp, tp


def fund_matrix_8pt(xa, xb, pp):
    """Hartley-conditioned 8-point F (all-inlier synthetic data)."""
    cx, cy = pp
    Tn = np.array([[1 / 640.0, 0, -cx / 640.0],
                   [0, 1 / 640.0, -cy / 640.0], [0, 0, 1.0]])
    ah = np.stack([xa[:, 0], xa[:, 1], np.ones(len(xa))], 1) @ Tn.T
    bh = np.stack([xb[:, 0], xb[:, 1], np.ones(len(xb))], 1) @ Tn.T
    A = np.stack([
        bh[:, 0] * ah[:, 0], bh[:, 0] * ah[:, 1], bh[:, 0],
        bh[:, 1] * ah[:, 0], bh[:, 1] * ah[:, 1], bh[:, 1],
        ah[:, 0], ah[:, 1], np.ones(len(ah)),
    ], 1)
    _, _, Vt = np.linalg.svd(A)
    F = Vt[-1].reshape(3, 3)
    U, S, Vt2 = np.linalg.svd(F)
    F = U @ np.diag([S[0], S[1], 0.0]) @ Vt2
    return Tn.T @ F @ Tn


def decompose_e(E):
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U @ Vt) < 0:
        Vt = -Vt
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    out = []
    for Rc in (U @ W @ Vt, U @ W.T @ Vt):
        for sc in (1.0, -1.0):
            tc = sc * U[:, 2]
            out.append((Rc, tc / np.linalg.norm(tc)))
    return out


def cheirality(R, t, xa, xb, pp, fa, fb):
    cx, cy = pp
    Ka = np.array([[fa, 0, cx], [0, fa, cy], [0, 0, 1.0]])
    Kb = np.array([[fb, 0, cx], [0, fb, cy], [0, 0, 1.0]])
    Pa = Ka @ np.hstack([np.eye(3), np.zeros((3, 1))])
    Pb = Kb @ np.hstack([R, t.reshape(3, 1)])
    ah = np.stack([xa[:, 0], xa[:, 1], np.ones(len(xa))], 1)
    bh = np.stack([xb[:, 0], xb[:, 1], np.ones(len(xb))], 1)
    A = np.zeros((len(xa), 4, 4))
    A[:, 0] = ah[:, 0:1] * Pa[2] - Pa[0]
    A[:, 1] = ah[:, 1:2] * Pa[2] - Pa[1]
    A[:, 2] = bh[:, 0:1] * Pb[2] - Pb[0]
    A[:, 3] = bh[:, 1:2] * Pb[2] - Pb[1]
    cnt = 0
    for i in range(len(xa)):
        _, _, V = np.linalg.svd(A[i])
        X = V[-1]
        X = X / X[3] if abs(X[3]) > 1e-9 else X
        Xa = X[:3] - np.zeros(3)
        depth_ok = Xa[2] > 0 and ((R @ X[:3] + t)[2] > 0)
        cnt += depth_ok
    return cnt


def joint_refine(xa, xb, pp, R0, t0, lr0, fa=F_A):
    """GN refinement of {rotvec, unit-t dir, log_ratio} on robust Sampson."""

    def unpack(p):
        R = expmap(p[:3])
        u = p[3:6]
        u = u / np.linalg.norm(u)
        return R, u, p[6]

    def resid(p):
        R, u, lr = unpack(p)
        from experiment_n_epipolar_ratio import sampson2
        r2 = sampson2(xa, xb, pp, R, u, math.log(fa), math.log(fa) + lr)
        return np.sqrt(np.maximum(r2, 0.0))

    r0 = Rotation.from_matrix(R0).as_rotvec()
    sol = least_squares(resid, np.concatenate([r0, t0, [lr0]]),
                        loss='soft_l1', f_scale=1.5, max_nfev=200)
    R, u, lr = unpack(sol.x)
    return R, u, lr


def m2_pose_free(xa, xb, pp, lr_bracket=(-1.2, 1.2), n_grid=25):
    F = fund_matrix_8pt(xa, xb, pp)
    lrs = np.linspace(*lr_bracket, n_grid)
    best = None
    for lr in lrs:
        fb = F_A * math.exp(lr)
        Kai = np.array([[1 / F_A, 0, -pp[0] / F_A], [0, 1 / F_A, -pp[1] / F_A],
                        [0, 0, 1.0]])
        Kbi = np.array([[1 / fb, 0, -pp[0] / fb], [0, 1 / fb, -pp[1] / fb],
                        [0, 0, 1.0]])
        E = Kbi.T @ F @ Kai
        try:
            hyps = decompose_e(E)
        except np.linalg.LinAlgError:
            continue
        if not hyps:
            continue
        R, t = max(hyps, key=lambda h: cheirality(h[0], h[1], xa[:120], xb[:120],
                                                 pp, F_A, fb))
        from experiment_n_epipolar_ratio import sampson2
        r = np.sqrt(np.maximum(sampson2(xa, xb, pp, R, t, math.log(F_A),
                                        math.log(F_A) + lr), 0))
        c = np.mean(np.sort(r)[: int(0.8 * len(r))])
        if best is None or c < best[0]:
            best = (c, R, t, lr)
    if best is None:
        return None
    _, R, t, lr = best
    return joint_refine(xa, xb, pp, R, t, lr)


def gates(xa, xb, pp, R, t, lr, inlier_thresh=6.0):
    """Mirror production estimate_pair acceptance on a finished solution."""
    from experiment_n_epipolar_ratio import sampson2, coverage_of
    r2 = sampson2(xa, xb, pp, R, t, math.log(F_A), math.log(F_A) + lr)
    inl = r2 < inlier_thresh ** 2
    n_inl = int(inl.sum())
    ratio = n_inl / len(xa)
    if n_inl < 40 or ratio < 0.5:
        return None
    med = float(np.median(np.sqrt(r2[inl])))
    if med > inlier_thresh * 0.5:
        return None
    if coverage_of(xa[inl], (720, 1280)) < 0.10:
        return None
    return dict(lr=float(lr), inliers=n_inl, inlier_ratio=float(ratio),
                median_error=med)


def run_cell(mode, sigma_deg, log_ratio, seed):
    tag = f"{mode}|{sigma_deg:.4f}|{log_ratio:.4f}|{seed}".encode()
    rng = np.random.default_rng(zlib.crc32(tag))
    xa, xb, conf, _ = synthetic_case(seed, n_pts=600, baseline=BASELINE,
                                     log_ratio=log_ratio, noise_px=NOISE_PX,
                                     pp=PP, f_a=F_A)
    # ground-truth relative pose of the synthetic scene
    theta_set = np.linspace(-0.06, 0.06, 1001)
    # recover exact R_ba/t_ba by regenerating deterministically
    # (synthetic_case uses its own rng; rebuild the same pose by reseeding)
    rs = np.random.default_rng(seed)
    _ = rs.uniform(-2, 2, 600), rs.uniform(-1.2, 1.2, 600), rs.uniform(2.0, 8.0, 600)
    th = rs.uniform(-0.06, 0.06)
    R_true = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0],
                       [-math.sin(th), 0, math.cos(th)]])
    C_b = R_true @ np.array([BASELINE, 0.004, 0.003])
    t_true = R_true.T @ (np.zeros(3) - C_b)
    R_noisy, t_noisy = perturb_pose(R_true, t_true, sigma_deg, rng)

    if mode == 'M1':
        row = estimate_pair(xa, xb, conf, PP, (720, 1280), R_noisy, t_noisy,
                            float(np.linalg.norm(t_noisy)))
        if row is None:
            return None
        return dict(lr_err=abs(row['log_ratio'] - log_ratio),
                    pose_err_deg=np.degrees(np.linalg.norm(
                        Rotation.from_matrix(R_noisy.T @ R_true).as_rotvec())))

    if mode == 'M2':
        sol = m2_pose_free(xa, xb, PP)
        if sol is None:
            return None
        R, t, lr = sol
    else:  # M3
        R, t, lr = joint_refine(xa, xb, PP, R_noisy, t_noisy, log_ratio * 0.0)

    g = gates(xa, xb, PP, R, t, lr)
    if g is None:
        return None
    pose_err = float(np.degrees(np.linalg.norm(
        Rotation.from_matrix(R.T @ R_true).as_rotvec())))
    return dict(lr_err=abs(g['lr'] - log_ratio), pose_err_deg=pose_err)


def main():
    import hashlib
    prod = (HERE / 'feature_focal_trend.py').read_bytes()
    sha = hashlib.sha256(prod).hexdigest()
    assert sha == PROD_SHA, f"production file changed: {sha}"

    out_dir = HERE / 'experiment_p_pose_budget'
    out_dir.mkdir(exist_ok=True)
    modes = ['M1', 'M2', 'M3']
    cells = {}
    for mode in modes:
        for sig in SIGMAS_DEG:
            for lr in LOG_RATIOS:
                errs, perrs, acc, n = [], [], 0, 0
                for seed in range(SEEDS):
                    r = run_cell(mode, sig, lr, seed)
                    n += 1
                    if r is not None:
                        acc += 1
                        errs.append(r['lr_err'])
                        perrs.append(r['pose_err_deg'])
                key = f"{mode}|sig={sig}|lr={lr}"
                cells[key] = dict(
                    mode=mode, sigma_deg=sig, log_ratio=lr, attempts=n,
                    accepted=acc,
                    acc_rate=round(acc / n, 3),
                    lr_err_med=round(float(np.median(errs)), 5) if errs else None,
                    lr_err_p90=round(float(np.percentile(errs, 90)), 5) if errs else None,
                    pose_err_med=round(float(np.median(perrs)), 4) if perrs else None,
                )
                print(key, cells[key], flush=True)

    # negative control: shuffled correspondences must be rejected everywhere
    neg = {}
    rng = np.random.default_rng(0)
    for mode in modes:
        rej = 0
        for seed in range(20):
            xa, xb, conf, _ = synthetic_case(seed, n_pts=600, baseline=BASELINE,
                                             log_ratio=0.4055, noise_px=NOISE_PX,
                                             pp=PP, f_a=F_A)
            xb = xb[rng.permutation(len(xb))]
            if mode == 'M1':
                Rs = np.eye(3)
                ts = np.array([1.0, 0, 0])
                row = estimate_pair(xa, xb, conf, PP, (720, 1280), Rs, ts, 1.0)
                rej += row is None
            elif mode == 'M2':
                sol = m2_pose_free(xa, xb, PP)
                rej += sol is None or gates(xa, xb, PP, *sol) is None
            else:
                R, t, lr = joint_refine(xa, xb, PP, np.eye(3),
                                        np.array([1.0, 0, 0]), 0.0)
                rej += gates(xa, xb, PP, R, t, lr) is None
        neg[mode] = dict(rejected=rej, total=20)
        print("NEG", mode, neg[mode], flush=True)

    summary = dict(
        config=dict(noise_px=NOISE_PX, baseline=BASELINE, seeds=SEEDS,
                    sigmas_deg=SIGMAS_DEG, log_ratios=LOG_RATIOS,
                    pp=PP, f_a=F_A, prod_sha=PROD_SHA),
        cells=cells, negative_control=neg,
    )
    (out_dir / 'pose_budget.json').write_text(json.dumps(summary, indent=1))
    print("WROTE", out_dir / 'pose_budget.json')


if __name__ == '__main__':
    main()

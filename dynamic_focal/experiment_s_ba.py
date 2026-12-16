#!/usr/bin/env python
"""Experiment S: bare self-calibrating bundle adjustment (spline focal).

The R3 architecture after Experiments P/Q/R: one global robust least-squares
over {all poses, a log-focal spline, sparse 3D points} against LoFTR track
reprojections. No pairwise estimation, no chain integration, no pins - the
structures that failed in Q (bootstrap divergence) and R (signed bias x chain
length) are absent by construction.

Gauges: frame-0 pose fixed to identity; f(t_0) pinned to the first-frame GT
focal (the protocol anchor); world scale fixed by pinning C_1.x (focal is
invariant to scene scaling, so this does not bias the focal curve).

Pose init: chained essential-matrix VO on gap-1 pairs (unit translations,
sign by motion continuity) - drift is fine, only the basin matters.
Focal init: VGGT coarse curve. Point init: two-view triangulation per track.

Solver: scipy least_squares(trf, soft_l1, sparse Jacobian with column
structure, lsmr). Residuals in pixels; smoothness regularizer on knot
differences (small, does not dominate reprojection).
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.sparse import coo_matrix

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2  # noqa: E402

from experiment_q_posefree_ratio import ransac_inliers  # noqa: E402
from feature_focal_trend import evaluate, load_scene  # noqa: E402

PROD_SHA = "4874420beccad43fcc5ba44e3fba9d165c5db23e096a4429ca41b8bcdcf27ef4"


# ---------------------------------------------------------------------------
# basis + geometry helpers
# ---------------------------------------------------------------------------
def hat_basis(times, K):
    """Piecewise-linear hat basis: log f(t_i) = sum_k B[i,k] theta_k."""
    t0, t1 = float(times[0]), float(times[-1])
    knots = np.linspace(t0, t1, K)
    B = np.zeros((len(times), K))
    idx = np.searchsorted(knots, times) - 1
    idx = np.clip(idx, 0, K - 2)
    dt = knots[1] - knots[0]
    frac = (times - knots[idx]) / dt
    rows = np.arange(len(times))
    B[rows, idx] = 1.0 - frac
    B[rows, idx + 1] = frac
    return B, knots


def project_points(R_all, C_all, f_all, pp, X, obs_f):
    d = X - C_all[obs_f]
    Xc = np.einsum('oij,oj->oi', R_all[obs_f], d)
    z = Xc[:, 2]
    proj = f_all[obs_f][:, None] * (Xc[:, :2] / z[:, None]) + pp
    return proj, z


def triangulate_dlt(Ra, Ca, fa, Rb, Cb, fb, pp, xa, xb):
    """Two-view DLT; returns (N,3) points and depths sign info."""
    cx, cy = pp
    Ka = np.array([[fa, 0, cx], [0, fa, cy], [0, 0, 1.0]])
    Kb = np.array([[fb, 0, cx], [0, fb, cy], [0, 0, 1.0]])
    Pa = Ka @ np.hstack([Ra, (-Ra @ Ca.reshape(3, 1))])
    Pb = Kb @ np.hstack([Rb, (-Rb @ Cb.reshape(3, 1))])
    ah = np.stack([xa[:, 0], xa[:, 1], np.ones(len(xa))], 1)
    bh = np.stack([xb[:, 0], xb[:, 1], np.ones(len(xb))], 1)
    A = np.zeros((len(xa), 4, 4))
    A[:, 0] = ah[:, 0:1] * Pa[2] - Pa[0]
    A[:, 1] = ah[:, 1:2] * Pa[2] - Pa[1]
    A[:, 2] = bh[:, 0:1] * Pb[2] - Pb[0]
    A[:, 3] = bh[:, 1:2] * Pb[2] - Pb[1]
    X = np.zeros((len(xa), 3))
    ok = np.zeros(len(xa), bool)
    for i in range(len(xa)):
        _, _, V = np.linalg.svd(A[i])
        h = V[-1]
        if abs(h[3]) < 1e-12:
            continue
        X[i] = h[:3] / h[3]
        ok[i] = True
    return X, ok


def decompose_f(F, fa, fb, pp):
    cx, cy = pp
    Kai = np.array([[1 / fa, 0, -cx / fa], [0, 1 / fa, -cy / fa], [0, 0, 1.0]])
    Kbi = np.array([[1 / fb, 0, -cx / fb], [0, 1 / fb, -cy / fb], [0, 0, 1.0]])
    E = Kbi.T @ F @ Kai
    U, S, Vt = np.linalg.svd(E)
    if np.linalg.det(U @ Vt) < 0:
        Vt = -Vt
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    hyps = []
    for Rc in (U @ W @ Vt, U @ W.T @ Vt):
        if abs(np.linalg.det(Rc) - 1.0) > 1e-6:
            continue
        for s in (1.0, -1.0):
            hyps.append((Rc, s * U[:, 2] / np.linalg.norm(U[:, 2])))
    return hyps


# ---------------------------------------------------------------------------
# track building from the Experiment R match cache (gap-1 chaining)
# ---------------------------------------------------------------------------
def load_gap_pairs(cache_path, gap=1):
    z = np.load(cache_path)
    out = []
    for k in range(int(z["n"])):
        i, j = int(z[f"i{k}"]), int(z[f"j{k}"])
        if j - i != gap:
            continue
        out.append((i, z[f"p0_{k}"].astype(np.float64),
                    z[f"p1_{k}"].astype(np.float64),
                    z[f"c_{k}"].astype(np.float64)))
    out.sort(key=lambda p: p[0])
    return out


def build_tracks(gap1, n_frames, min_len=3):
    """Greedy rolling chaining of gap-1 inlier correspondences.

    Chaining key = pixel coordinates: the same physical point sits at the
    same pixel in frame i whether it appears as p1 of pair (i-1,i) or p0 of
    pair (i,i+1). Pair-local match indices do NOT transfer across pairs (this
    was the 378px bug: index-based chaining linked unrelated points), so the
    previous frame's observations are indexed by a KD-tree on coordinates.
    """
    from scipy.spatial import cKDTree
    tracks = []
    prev_xy = None
    prev_tid = None
    for i, p0, p1, conf in gap1:
        if len(p0) > 1500:
            idx = np.argsort(-conf)[:1500]
            p0, p1 = p0[idx], p1[idx]
        m = ransac_inliers(p0, p1)
        if m is None:
            prev_xy = None
            prev_tid = None
            continue
        xa, xb = p0[m], p1[m]
        if prev_xy is not None:
            tree = cKDTree(prev_xy)
            dist, cand = tree.query(xa)
            link = np.where(dist < 1.5, prev_tid[cand], -1)
        else:
            link = np.full(len(xa), -1)
        cur_tid = np.full(len(xb), -1)
        used_tids = set()
        for a in range(len(xa)):
            tid = link[a]
            if tid < 0 or tid in used_tids:
                tracks.append([(i, xa[a])])
                tid = len(tracks) - 1
            b = a
            if cur_tid[b] >= 0:
                continue
            tracks[tid].append((i + 1, xb[b]))
            cur_tid[b] = tid
            used_tids.add(tid)
        prev_xy = xb
        prev_tid = cur_tid
    tracks = [t for t in tracks if len(t) >= min_len]
    return tracks


# ---------------------------------------------------------------------------
# VO pose initialization (chained gap-1 essential matrices, unit baseline)
# ---------------------------------------------------------------------------
def vo_init(gap1, n_frames, f_curve, pp):
    R_list = [np.eye(3)]
    C_list = [np.zeros(3)]
    prev_dir = None
    for i, p0, p1, conf in gap1:
        while len(R_list) < i + 1:
            R_list.append(R_list[-1].copy())
            C_list.append(C_list[-1].copy())
        if len(p0) > 1500:
            idx = np.argsort(-conf)[:1500]
            p0, p1 = p0[idx], p1[idx]
        m = ransac_inliers(p0, p1)
        if m is None:
            continue
        xa, xb = p0[m], p1[m]
        F, _ = cv2.findFundamentalMat(xa, xb, cv2.FM_RANSAC, 1.0, 0.999)
        if F is None or F.shape[0] != 3:
            continue
        hyps = decompose_f(F, f_curve[i], f_curve[i + 1], pp)
        if not hyps:
            continue
        Ri, Ci = R_list[i], C_list[i]
        best = None
        for Rrel, trel in hyps:
            # world->cam composition: C_new = C_i - R_i^T Rrel^T t_rel? derive:
            # X_cam_new = Rrel (X_cam_i) + trel ; X_cam_i = Ri (X - Ci)
            # => X_cam_new = Rrel Ri (X - Ci) + trel = Rrel Ri X - Rrel Ri Ci + trel
            # C_new = Ci - (Rrel Ri)^T trel
            Rn = Rrel @ Ri
            Cn = Ci - Rn.T @ trel
            if prev_dir is not None:
                cont = float(np.dot(Cn - Ci, prev_dir))
            else:
                cont = 1.0
            score = cont
            if best is None or score > best[0]:
                best = (score, Rn, Cn)
        if best is not None:
            _, Rn, Cn = best
            d = Cn - Ci
            n = np.linalg.norm(d)
            if n > 1e-9:
                prev_dir = d / n
            R_list.append(Rn)
            C_list.append(Cn)
    while len(R_list) < n_frames:
        R_list.append(R_list[-1].copy())
        C_list.append(C_list[-1].copy())
    return np.stack(R_list), np.stack(C_list)


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", required=True)
    ap.add_argument("--match_cache", required=True)
    ap.add_argument("--vggt_npz", required=True)
    ap.add_argument("--poses_npz", default="",
                    help="VGGT chained poses (vggt_poses.py); if given, used "
                         "as pose init instead of VO chaining")
    ap.add_argument("--output", required=True)
    ap.add_argument("--knots", type=int, default=16)
    ap.add_argument("--max_tracks", type=int, default=30000)
    ap.add_argument("--min_track_len", type=int, default=3)
    ap.add_argument("--max_nfev", type=int, default=400)
    ap.add_argument("--lam", type=float, default=0.3)
    ap.add_argument("--f_scale", type=float, default=1.5)
    ap.add_argument("--solver", choices=["custom", "scipy"], default="custom")
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--lam_pose", type=float, default=0.0)
    ap.add_argument("--lam_focal", type=float, default=0.0)
    ap.add_argument("--warm_start", default="",
                    help="stage-A npz for two-stage BA (release stage)")
    ap.add_argument("--tr_reg", type=int, default=0)
    ap.add_argument("--xscale", default="jac")
    ap.add_argument("--max_nfev2", type=int, default=0)
    ap.add_argument("--f_scale2", type=float, default=1.5)
    ap.add_argument("--limit_frames", type=int, default=0,
                    help="smoke-test: use only the first N frames")
    args = ap.parse_args()

    import hashlib
    prod = (HERE / 'feature_focal_trend.py').read_bytes()
    assert hashlib.sha256(prod).hexdigest() == PROD_SHA

    scene = load_scene(Path(args.scene_dir), with_gt=True)
    gt = scene.gt_focal
    z = np.load(Path(args.vggt_npz))
    vggt = z["focal_px"].astype(np.float64)
    n_all = len(scene.images)
    n = args.limit_frames if args.limit_frames else n_all
    times = scene.times[:n]
    gt = gt[:n]
    vggt = vggt[:n]
    pp = (scene.size[0] / 2.0, scene.size[1] / 2.0)

    gap1 = [g for g in load_gap_pairs(args.match_cache, gap=1) if g[0] < n - 1]
    t0 = time.time()
    tracks = build_tracks(gap1, n, min_len=args.min_track_len)
    tracks = [t for t in tracks if t[-1][0] < n]
    print(f"tracks built: {len(tracks)} ({time.time()-t0:.0f}s)", flush=True)

    # --- init poses -----------------------------------------------------------
    f_anchor = float(gt[0])
    f_init = vggt.copy()
    f_init[0] = f_anchor
    if args.poses_npz:
        zp = np.load(args.poses_npz)
        R_init = zp["R_w2c"][:n]
        C_init = zp["C"][:n]
    else:
        R_init, C_init = vo_init(gap1, n, f_init, pp)

    # --- init points by two-view triangulation (first/last obs) -------------
    tracks = sorted(tracks, key=len, reverse=True)[:args.max_tracks]
    X_init = np.zeros((len(tracks), 3))
    for k, t in enumerate(tracks):
        (fa, xa) = t[0]
        (fb, xb) = t[-1]
        X, ok = triangulate_dlt(R_init[fa], C_init[fa], f_init[fa],
                                R_init[fb], C_init[fb], f_init[fb], pp,
                                xa[None, :], xb[None, :])
        X_init[k] = X[0]
        if not ok[0] or not np.isfinite(X[0]).all():
            # fallback: point along the ray at unit depth
            d = R_init[fa].T @ np.array([(xa[0] - pp[0]) / f_init[fa],
                                         (xa[1] - pp[1]) / f_init[fa], 1.0])
            X_init[k] = C_init[fa] + d / np.linalg.norm(d) * 3.0

    # --- init-quality pruning: drop tracks with bad triangulation -----------
    # (near-camera points explode Jacobians: |dproj/dX| ~ f/z, and poison the
    # whole Schur complement - measured |b|max=5 vs expected 1e-9)
    keep = np.ones(len(tracks), bool)
    for k, t in enumerate(tracks):
        (fa, xa) = t[0]
        (fb, xb) = t[-1]
        Xk, ok = triangulate_dlt(R_init[fa], C_init[fa], f_init[fa],
                                 R_init[fb], C_init[fb], f_init[fb], pp,
                                 xa[None, :], xb[None, :])
        zs = []
        for fr, xy in t:
            d = Xk[0] - C_init[fr]
            zc = float((R_init[fr] @ d)[2])
            zs.append(zc)
            pr = f_init[fr] * (R_init[fr] @ d)[:2] /                 (zc if abs(zc) > 1e-9 else 1e-9) + np.asarray(pp)
            if np.linalg.norm(pr - xy) > 10.0:
                keep[k] = False
                break
        if keep[k] and (min(zs) < 0.15 or max(zs) > 1e4):
            keep[k] = False
    tracks = [t for k, t in enumerate(tracks) if keep[k]]
    print(f"tracks after init-quality pruning: {len(tracks)} "
          f"(dropped {int((~keep).sum())})", flush=True)
    X_init = X_init[keep]

    # --- observation arrays ---------------------------------------------------
    obs_f, obs_t, obs_xy = [], [], []
    for k, t in enumerate(tracks):
        for fr, xy in t:
            obs_f.append(fr)
            obs_t.append(k)
            obs_xy.append(xy)
    obs_f = np.asarray(obs_f)
    obs_t = np.asarray(obs_t)
    obs_xy = np.asarray(obs_xy)
    O = len(obs_f)

    B, knots = hat_basis(times, args.knots)
    kni_full = [np.flatnonzero(B[fr] > 0) for fr in range(n)]
    kni = np.array([k if len(k) == 2 else np.pad(k, (0, 2 - len(k)))
                    for k in kni_full])

    if args.solver == "custom":
        from ba_solver import solve_lm
        t0 = time.time()
        init_state = None
        if args.warm_start:
            zw = np.load(args.warm_start)
            init_state = dict(R=zw["R_w2c"], C=zw["C"], theta=zw["theta"],
                              X=zw["X"])
            print(f"warm start from {args.warm_start}", flush=True)
        sol = solve_lm(R_init, C_init, np.log(f_init), X_init, B, kni,
                       obs_f, obs_t, obs_xy, pp, f_anchor,
                       lam_smooth=args.lam, f_scale=args.f_scale,
                       iters=args.iters, lam_pose=args.lam_pose,
                       lam_focal=args.lam_focal, init_state=init_state)
        print(f"custom LM done in {time.time()-t0:.0f}s "
              f"cost={sol['cost']:.1f} iters={len(sol['history'])}",
              flush=True)
        logf = B @ sol["theta"]
        g = logf - float(B[0] @ sol["theta"])
        anchored = f_anchor * np.exp(g)
        med = float(np.median(np.abs(anchored / gt - 1)))
        r10 = float(np.mean(np.abs(anchored / gt - 1) < 0.1))
        vggt_med = float(np.median(np.abs(vggt / gt - 1)))
        print(f"RESULT {Path(args.scene_dir).name}: BA median={med:.4f} "
              f"R@10={r10:.3f} | VGGT raw median={vggt_med:.4f}", flush=True)
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        stem = Path(args.scene_dir).name + \
            (f"_lim{n}" if args.limit_frames else "")
        np.savez(out / f"{stem}_ba.npz",
                 logf=logf, R_w2c=sol["R"], C=sol["C"], theta=sol["theta"],
                 X=sol["X"], vggt=vggt, gt=gt,
                 cost=float(sol["cost"]), tracks=len(tracks),
                 observations=O, history=np.asarray(sol["history"]))
        (out / f"{stem}.json").write_text(json.dumps(dict(
            experiment="S-bare-BA-customLM", scene=Path(args.scene_dir).name,
            frames=n, knots=args.knots, tracks=len(tracks), observations=O,
            ba_median_error=med, ba_r10=r10, vggt_raw_median=vggt_med,
            cost=float(sol["cost"]),
            gt_usage="GT poses never used; frame-0 GT focal pins knot 0 "
                     "(protocol anchor); GT curve scoring only",
        ), indent=2))
        return

    # ---- scipy trf path (kept for reference; stalls on this problem) --------
    n_pose = (n - 1) * 6
    n_th = args.knots - 1          # knot 0 pinned to log anchor
    off_th = n_pose
    off_pt = n_pose + n_th
    p0 = np.zeros(off_pt + 3 * len(tracks))
    for i in range(1, n):
        p0[6 * (i - 1):6 * (i - 1) + 3] = Rotation.from_matrix(R_init[i]).as_rotvec()
        p0[6 * (i - 1) + 3:6 * (i - 1) + 6] = C_init[i]
    # theta init: fit free knots so that B @ theta ≈ log f_init with knot0 pinned
    log_target = np.log(f_init)
    rhs = log_target - B[:, 0] * math.log(f_anchor)
    Bf = B[:, 1:]
    theta_free0 = np.linalg.lstsq(Bf, rhs, rcond=None)[0]
    p0[off_th:off_th + n_th] = theta_free0
    p0[off_pt:] = X_init.ravel()

    # scale gauge: fix C_1.x (pose of frame 1, x-component)
    fix_idx = 6 * 0 + 3 if n > 1 else None
    if fix_idx is not None:
        p0[fix_idx] = C_init[1][0]

    # --- observation arrays ---------------------------------------------------
    obs_f, obs_t, obs_xy = [], [], []
    for k, t in enumerate(tracks):
        for fr, xy in t:
            obs_f.append(fr)
            obs_t.append(k)
            obs_xy.append(xy)
    obs_f = np.asarray(obs_f)
    obs_t = np.asarray(obs_t)
    obs_xy = np.asarray(obs_xy)
    obs_is_free = obs_f >= 1
    free_of = obs_f[obs_is_free] - 1
    O = len(obs_f)

    kni = [np.flatnonzero(B[fr] > 0) for fr in range(n)]

    def residuals(p):
        theta = np.empty(args.knots)
        theta[0] = math.log(f_anchor)
        theta[1:] = p[off_th:off_th + n_th]
        logf = B @ theta
        f_all = np.exp(logf)
        R_all = np.empty((n, 3, 3))
        C_all = np.empty((n, 3))
        R_all[0] = np.eye(3)
        C_all[0] = 0.0
        rv = p[:n_pose].reshape(n - 1, 6)
        R_all[1:] = Rotation.from_rotvec(rv[:, :3]).as_matrix()
        C_all[1:] = rv[:, 3:]
        X = p[off_pt:].reshape(-1, 3)
        proj, z = project_points(R_all, C_all, f_all, pp, X[obs_t], obs_f)
        r = (proj - obs_xy).ravel()
        rs = math.sqrt(args.lam) * np.diff(theta)
        # soft scale gauge: pin C_1.x near its init (focal is scale-invariant,
        # so this does not bias the focal curve; avoids a singular Jacobian)
        rfix = np.array([p[fix_idx] - C_init[1][0]])
        return np.concatenate([r, rs, rfix])

    # --- sparsity ---------------------------------------------------------------
    rows, cols = [], []
    r_i = 0
    ar6 = np.arange(6)
    ar3 = np.arange(3)
    for o in range(O):
        fr = obs_f[o]
        rr = [2 * o, 2 * o + 1]
        if fr >= 1:
            pc = 6 * (fr - 1) + ar6
            for c in pc:
                rows += [2 * o, 2 * o + 1]
                cols += [c, c]
        for c in kni[fr]:
            if c == 0:
                continue  # knot 0 is pinned to the anchor, not a parameter
            rows += [2 * o, 2 * o + 1]
            cols += [off_th + (c - 1), off_th + (c - 1)]
        pc = 3 * obs_t[o] + ar3
        for c in pc:
            rows += [2 * o, 2 * o + 1]
            cols += [c, c]
    # smoothness rows + scale-gauge row
    for k in range(args.knots - 1):
        rr = 2 * O + k
        cols_k = off_th + k - 1 if k >= 1 else None
        cols_k1 = off_th + k
        rows.append(rr); cols.append(cols_k1)
        if cols_k is not None:
            rows.append(rr); cols.append(cols_k)
    rows.append(2 * O + args.knots - 1); cols.append(fix_idx)
    sparsity = coo_matrix((np.ones(len(rows)), (rows, cols)),
                          shape=(2 * O + args.knots, len(p0))).tocsr()
    print(f"sparsity: {sparsity.shape} nnz={sparsity.nnz}", flush=True)

    t0 = time.time()
    sol = least_squares(residuals, p0, method='trf', loss='soft_l1',
                        f_scale=args.f_scale, jac_sparsity=sparsity,
                        tr_solver='lsmr', max_nfev=args.max_nfev,
                        x_scale=(None if args.xscale=="none" else args.xscale), diff_step=1e-4, verbose=2, tr_options={"regularize": bool(args.tr_reg)})
    print(f"BA round1 done in {time.time()-t0:.0f}s cost={sol.cost:.1f} "
          f"nfev={sol.nfev}", flush=True)
    if args.max_nfev2 > 0:
        t0 = time.time()
        sol = least_squares(residuals, sol.x, method='trf', loss='soft_l1',
                            f_scale=args.f_scale2, jac_sparsity=sparsity,
                            tr_solver='lsmr', max_nfev=args.max_nfev2,
                            x_scale=(None if args.xscale=="none" else args.xscale), diff_step=1e-4, verbose=2, tr_options={"regularize": bool(args.tr_reg)})
        print(f"BA round2 done in {time.time()-t0:.0f}s cost={sol.cost:.1f} "
              f"nfev={sol.nfev}", flush=True)
    p = sol.x
    theta = np.empty(args.knots)
    theta[0] = math.log(f_anchor)
    theta[1:] = p[off_th:off_th + n_th]
    logf = B @ theta
    g = logf - math.log(f_anchor)
    anchored = f_anchor * np.exp(g)
    med = float(np.median(np.abs(anchored / gt - 1)))
    r10 = float(np.mean(np.abs(anchored / gt - 1) < 0.1))
    vggt_med = float(np.median(np.abs(vggt / gt - 1)))
    print(f"RESULT {Path(args.scene_dir).name}: BA median={med:.4f} "
          f"R@10={r10:.3f} | VGGT raw median={vggt_med:.4f}", flush=True)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.scene_dir).name + (f"_lim{n}" if args.limit_frames else "")
    np.savez(out / f"{stem}_ba.npz",
             logf=logf, poses_rotvec=p[:n_pose].reshape(n - 1, 6),
             vggt=vggt, gt=gt, cost=float(sol.cost), nfev=int(sol.nfev),
             tracks=len(tracks), observations=O)
    (out / f"{stem}.json").write_text(json.dumps(dict(
        experiment="S-bare-BA", scene=Path(args.scene_dir).name,
        frames=n, knots=args.knots, tracks=len(tracks), observations=O,
        ba_median_error=med, ba_r10=r10, vggt_raw_median=vggt_med,
        cost=float(sol.cost), nfev=int(sol.nfev),
        gt_usage="GT poses never used; frame-0 GT focal pins knot 0 "
                 "(protocol anchor); GT curve scoring only",
    ), indent=2))


if __name__ == "__main__":
    main()

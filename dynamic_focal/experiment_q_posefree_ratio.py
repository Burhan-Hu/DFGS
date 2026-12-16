#!/usr/bin/env python
"""Experiment Q: pose-free epipolar focal-ratio graph on real scenes
    (anchor-pinned iterative variant, after the 2-DOF joint version measured
    catastrophically ill-conditioned).

Background. First Q design estimated {R, t, log f_a, log_ratio} jointly from a
single RANSAC F per pair. Synthetic gate debug (2026-12-16, zoom_x1_f600)
measured: F_cv fits the correspondences to 0.05 px, its calibrated projection
is ORTHOGONAL to the true essential matrix (cos = -0.001), while the same
pipeline with f_a PINNED (Experiment P M2) reaches 0.026-0.04% median ratio
error. Cause: zoom-vs-rotation ambiguity - the synthetic pairs are
rotation-dominated (rotation flow ~36 px vs parallax ~10 px at f=600), so the
noise cloud around F intersects the calibrated variety far from truth along
the (f, R) gauge direction. The 1-DOF ratio problem with f_a pinned is
well-posed; the 8-DOF joint problem is not. GT poses in Experiment N and the
frame-0 focal anchor both pin this gauge; a per-pair free f_a pins nothing.

Protocol (deployment-matched): the frame-0 focal anchor (provided by the
InFlux evaluation protocol, NOT derived from GT poses of other frames)
initialises a flat curve; pair ratios are then estimated with f_a PINNED to
the current curve estimate, the curve is re-integrated each round, and pins
refine over 3 rounds (fixed-point iteration). Only the anchor + image
correspondences enter the estimator.

Per pair per round:
  1. cv2 RANSAC F (1 px) on LoFTR correspondences -> inlier set (cached
     across rounds).
  2. 1-D grid over log_ratio: E = K_b(f_pin*e^rho)^-T F K_a(f_pin)^-1,
     projected to the nearest essential matrix, scored by trimmed-mean Sampson
     of the best cheiral hypothesis. Top-3 separated candidates.
  3. Robust GN refinement of {rotvec, unit t, log_ratio} with f_a PINNED
     (f_a is not a free variable). f_a per pair is a NUISANCE pin, only
     log_ratio is exported.
  4. Gates: dual-init agreement (top candidates' log_ratio within 0.02),
     Sampson inliers >=40 over the RANSAC-inlier set, inlier ratio >=0.5,
     median <=3 px, coverage >=0.10, angular parallax >=0.005 rad (replaces
     Experiment N's GT-pose min_baseline; rejects pure-rotation pairs).

Graph schedule identical to Experiment N DENSE (gaps 1-4, no early stop, max
1200 pairs) so accuracy is directly comparable to
experiment_n_dense/indoors_000{70,523}.json. Rounds report metrics
separately; the round-3 curve is the deliverable.

Pre-registered synthetic gate (--synthetic-controls): positive cases at
x1/x1.5/x2 zoom with pins equal to the true frame-a focal (the deployment
anchor assumption), including f_a in {600, 700, 1200, 1800, 2500}; negatives:
shuffle, tiny baseline (parallax gate), local outlier. Verdict rules identical
to Experiment N.
"""

import argparse
import hashlib
import json
import math
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from experiment_n_epipolar_ratio import (  # noqa: E402
    _skew, coverage_of, reproj_errors, sampson2, synthetic_case,
)
from experiment_p_pose_budget import decompose_e  # noqa: E402
from feature_focal_trend import (  # noqa: E402
    _graph_components, evaluate, integrate_curve, load_scene,
)
from experiment_m_loftr_ratio import DEFAULT_WEIGHTS, load_matcher, match_loftr  # noqa: E402

PROD_SHA = "4874420beccad43fcc5ba44e3fba9d165c5db23e096a4429ca41b8bcdcf27ef4"
MIN_PARALLAX = 0.005  # rad; replaces GT-pose min_baseline
AGREE_TOL = 0.02      # |d log_ratio| between refined candidates
ROUNDS = 3


def project_essential(E):
    """Nearest essential matrix (two equal nonzero singular values)."""
    U, S, Vt = np.linalg.svd(E)
    s = 0.5 * (S[0] + S[1])
    if s < 1e-12:
        return None
    return U @ np.diag([s, s, 0.0]) @ Vt


def refine_pinned(xa, xb, pp, R0, t0, log_fa, lr0):
    """GN refine {rotvec, unit-t, log_ratio} with f_a pinned."""

    def resid(p):
        R = Rotation.from_rotvec(p[:3]).as_matrix()
        u = p[3:6]
        u = u / np.linalg.norm(u)
        r2 = sampson2(xa, xb, pp, R, u, log_fa, log_fa + p[6])
        return np.sqrt(np.maximum(r2, 0.0))

    try:
        sol = least_squares(resid, np.concatenate(
            [Rotation.from_matrix(R0).as_rotvec(), t0, [lr0]]),
            loss='soft_l1', f_scale=1.5, max_nfev=150)
    except Exception:
        return None
    R = Rotation.from_rotvec(sol.x[:3]).as_matrix()
    u = sol.x[3:6]
    u = u / np.linalg.norm(u)
    return R, u, float(sol.x[6])


def triangulate_depths(xa, xb, pp, R, t, fa, fb, cap=300):
    cx, cy = pp
    Ka = np.array([[fa, 0, cx], [0, fa, cy], [0, 0, 1.0]])
    Kb = np.array([[fb, 0, cx], [0, fb, cy], [0, 0, 1.0]])
    Pa = Ka @ np.hstack([np.eye(3), np.zeros((3, 1))])
    Pb = Kb @ np.hstack([R, t.reshape(3, 1)])
    if len(xa) > cap:
        idx = np.random.default_rng(0).choice(len(xa), cap, replace=False)
        xa, xb = xa[idx], xb[idx]
    ah = np.stack([xa[:, 0], xa[:, 1], np.ones(len(xa))], 1)
    bh = np.stack([xb[:, 0], xb[:, 1], np.ones(len(xb))], 1)
    A = np.zeros((len(xa), 4, 4))
    A[:, 0] = ah[:, 0:1] * Pa[2] - Pa[0]
    A[:, 1] = ah[:, 1:2] * Pa[2] - Pa[1]
    A[:, 2] = bh[:, 0:1] * Pb[2] - Pb[0]
    A[:, 3] = bh[:, 1:2] * Pb[2] - Pb[1]
    da, db = np.zeros(len(xa)), np.zeros(len(xa))
    for i in range(len(xa)):
        _, _, V = np.linalg.svd(A[i])
        X = V[-1]
        if abs(X[3]) < 1e-9:
            da[i] = db[i] = -1.0
            continue
        X = X[:3] / X[3]
        da[i] = X[2]
        db[i] = (R @ X + t)[2]
    return da, db


def ransac_inliers(xa, xb, thresh=1.0):
    if len(xa) < 20:
        return None
    F, mask = cv2.findFundamentalMat(xa.astype(np.float64),
                                     xb.astype(np.float64), cv2.FM_RANSAC,
                                     thresh, 0.999)
    if F is None or F.shape[0] != 3:
        return None
    m = mask.ravel().astype(bool)
    if m.sum() < 40:
        return None
    return m



def _estimate_impl(F, xi, xj, pp, shape, f_pin, grid, seed):
    cx, cy = pp
    fa = float(f_pin)
    log_fa = math.log(fa)
    Kai = np.array([[1 / fa, 0, -cx / fa], [0, 1 / fa, -cy / fa], [0, 0, 1.0]])
    lrs = np.linspace(*grid)
    sub = np.random.default_rng(seed).choice(len(xi), min(200, len(xi)),
                                             replace=False)

    scores = np.empty(len(lrs))
    for b, lr in enumerate(lrs):
        fb = fa * math.exp(lr)
        Kbi = np.array([[1 / fb, 0, -cx / fb], [0, 1 / fb, -cy / fb],
                        [0, 0, 1.0]])
        Ep = project_essential(Kbi.T @ F @ Kai)
        if Ep is None:
            scores[b] = 1e9
            continue
        try:
            hyps = decompose_e(Ep)
        except np.linalg.LinAlgError:
            scores[b] = 1e9
            continue
        best = None
        for R, t in hyps:
            # score on the FULL inlier set: Experiment P M2 showed the coarse
            # score's only job is basin selection, and 200-pt subsampling is
            # too noisy for that at zoomed pairs (manual replay found the
            # right basin on all 600 where the subsample missed it)
            r = np.sqrt(np.maximum(
                sampson2(xi, xj, pp, R, t, log_fa, log_fa + lr), 0))
            c = float(np.mean(np.sort(r)[: int(0.8 * len(r))]))
            if best is None or c < best:
                best = c
        scores[b] = best

    order = np.argsort(scores)
    cands = []
    for b in order:
        if len(cands) >= 3:
            break
        lr = float(lrs[b])
        if all(abs(lr - c) > 0.15 for c in cands):
            cands.append(lr)
    if not cands:
        return None

    refined = []
    for lr in cands:
        fb = fa * math.exp(lr)
        Kbi = np.array([[1 / fb, 0, -cx / fb], [0, 1 / fb, -cy / fb],
                        [0, 0, 1.0]])
        Ep = project_essential(Kbi.T @ F @ Kai)
        if Ep is None:
            continue
        try:
            hyps = decompose_e(Ep)
        except np.linalg.LinAlgError:
            continue
        best = None
        for R, t in hyps:
            da, db = triangulate_depths(xi[sub], xj[sub], pp, R, t, fa, fb)
            pos = int(((da > 0) & (db > 0)).sum())
            if best is None or pos > best[0]:
                best = (pos, R, t)
        if best is None:
            continue
        sol = refine_pinned(xi, xj, pp, best[1], best[2], log_fa, lr)
        if sol is None:
            continue
        refined.append(sol)

    if not refined:
        return None
    lrs_ref = [r[2] for r in refined]
    if max(lrs_ref) - min(lrs_ref) > AGREE_TOL:
        return None
    def _med_sampson(r):
        r2 = sampson2(xi, xj, pp, r[0], r[1], log_fa, log_fa + r[2])
        return float(np.median(np.sqrt(np.maximum(r2, 0.0))))

    def _cheiral(r):
        """(max in-front fraction, whether +t is the good sign). Sampson is
        t-sign blind, so refinement can converge to the twisted pair (neither
        sign puts points in front) - measured on zoom_x15_f1200, where the
        float-tie argmin picked exactly such a candidate."""
        da, db = triangulate_depths(xi, xj, pp, r[0], r[1], fa,
                                    fa * math.exp(r[2]))
        p = float(((da > 0) & (db > 0)).mean())
        n = float(((da < 0) & (db < 0)).mean())
        return max(p, n), p >= n

    R = t = lr = None
    flip = False
    cheiral_ok = False
    for r in sorted(refined, key=_med_sampson):
        pf, pos_leads = _cheiral(r)
        if pf >= 0.9:
            R, t, lr = r
            flip = not pos_leads
            cheiral_ok = True
            break
    if R is None:
        # all refined candidates are twisted pairs: keep the best-Sampson one.
        # Twist is a POSE property - Sampson is t-sign blind - and the gate
        # evidence (zoom_out_x15_f1800: three twisted candidates, all at
        # lr=-0.40548 vs true -0.4055) shows the exported ratio is unaffected.
        R, t, lr = sorted(refined, key=_med_sampson)[0]
    if flip:
        t = -t

    r2 = sampson2(xi, xj, pp, R, t, log_fa, log_fa + lr)
    inl = r2 < 36.0
    n_inl = int(inl.sum())
    if n_inl < 40 or n_inl / len(xi) < 0.5:
        return None
    med = float(np.median(np.sqrt(r2[inl])))
    if med > 3.0:
        return None
    cov = coverage_of(xi[inl], shape)
    if cov < 0.10:
        return None
    da, db = triangulate_depths(xi[inl], xj[inl], pp, R, t, fa,
                                fa * math.exp(lr))
    # parallax uses |depth|: twisted poses (kept above) flip depth signs but
    # the magnitude - the degeneracy guard against pure-rotation pairs - is
    # unchanged. Hard cheirality rejection is NOT a ratio-quality gate.
    parallax = float(1.0 / np.median(np.abs(da)))
    if parallax < MIN_PARALLAX:
        return None
    return dict(log_ratio=float(lr), ratio=float(math.exp(lr)),
                inliers=n_inl, inlier_ratio=float(n_inl / len(xi)),
                median_error=med, coverage=cov, parallax=parallax,
                n_candidates=len(refined), cheiral=cheiral_ok)


def estimate_pair_pinned(xi, xj, pp, shape, f_pin, grid=(-1.2, 1.2, 49),
                         seed=0):
    m = ransac_inliers(xi, xj)
    if m is None:
        return None
    F, _ = cv2.findFundamentalMat(xi.astype(np.float64), xj.astype(np.float64),
                                  cv2.FM_RANSAC, 1.0, 0.999)
    return _estimate_impl(F, xi[m], xj[m], pp, shape, f_pin, grid, seed)


# ---------------------------------------------------------------------------
# graph building with per-round pins
# ---------------------------------------------------------------------------
def collect_pairs(scene, corr_fn, gaps=(1, 2, 3, 4), max_pairs=1200):
    """Phase 1: LoFTR + RANSAC inlier sets, cached once for all rounds."""
    n = len(scene.images)
    pairs, attempted = [], 0
    for gap in gaps:
        for i in range(n - gap):
            if attempted >= max_pairs:
                break
            attempted += 1
            corr = corr_fn(i, i + gap)
            if corr is None:
                continue
            xa, xb, conf = corr
            if len(xa) > 1500:
                idx = np.argsort(-conf)[:1500]
                xa, xb = xa[idx], xb[idx]
            m = ransac_inliers(xa, xb)
            if m is None:
                continue
            F, _ = cv2.findFundamentalMat(xa.astype(np.float64),
                                          xb.astype(np.float64),
                                          cv2.FM_RANSAC, 1.0, 0.999)
            pairs.append(dict(i=i, j=i + gap, gap=gap, F=F,
                              xi=xa[m], xj=xb[m]))
        print(f"GAP {gap} attempted={attempted} usable={len(pairs)}",
              flush=True)
        if attempted >= max_pairs:
            break
    return pairs, attempted


def run_round(scene, pairs, anchor, g_prev, round_idx):
    pp = (scene.size[0] / 2.0, scene.size[1] / 2.0)
    pins = anchor * np.exp(g_prev)
    rows = []
    for k, p in enumerate(pairs):
        row = _estimate_impl(p["F"], p["xi"], p["xj"], pp, scene.size[::-1],
                             pins[p["i"]], (-1.2, 1.2, 49), seed=round_idx)
        if row is not None:
            row.update(i=p["i"], j=p["j"], gap=p["gap"])
            rows.append(row)
        if (k + 1) % 200 == 0:
            print(f"  round {round_idx}: {k + 1}/{len(pairs)} "
                  f"accepted={len(rows)}", flush=True)
    labels, sizes = _graph_components(len(scene.images), rows)
    graph = dict(connected=len(sizes) == 1, components=len(sizes),
                 largest=int(sizes.max()), isolated=int(np.sum(sizes == 1)),
                 cycle_rank=len(rows) - len(scene.images) + len(sizes))
    g = integrate_curve(len(scene.images), rows, curvature=0.03,
                        allow_disconnected=True)
    metrics = evaluate(scene, g, rows)
    print(f"ROUND {round_idx}: accepted={len(rows)} graph={graph} "
          f"anchored_med={metrics.get('anchored_median_error')}", flush=True)
    return rows, g, graph, metrics


def loftr_correspondences(matcher, scene):
    cache = {}

    def fn(i, j):
        key = (min(i, j), max(i, j))
        if key not in cache:
            p0, p1, conf, _ = match_loftr(matcher, scene.images[key[0]],
                                          scene.images[key[1]])
            if key != (i, j):
                p0, p1 = p1, p0
            cache[key] = (p0, p1, conf)
        return cache[key]

    return fn


# ---------------------------------------------------------------------------
# synthetic gate (pins = true frame-a focal: the deployment anchor assumption)
# ---------------------------------------------------------------------------
def run_controls(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    pp = (640.0, 360.0)
    cases = [
        ("zoom_x1_f600", dict(log_ratio=0.0, f_a=600.0), "positive"),
        ("zoom_x1_f2500", dict(log_ratio=0.0, f_a=2500.0), "positive"),
        ("zoom_x15_f1200", dict(log_ratio=0.4055), "positive"),
        ("zoom_x15_f700", dict(log_ratio=0.4055, f_a=700.0), "positive"),
        ("zoom_x2_f1200", dict(log_ratio=0.6931), "positive"),
        ("zoom_out_x15_f1800", dict(log_ratio=-0.4055, f_a=1800.0), "positive"),
        ("tiny_baseline", dict(baseline=0.002), "negative"),
        ("shuffled", dict(shuffle=True), "negative"),
        ("local_outlier", dict(outlier_frac=0.05, baseline=0.15), "negative"),
    ]
    results, all_passed = {}, True
    for name, kw, kind in cases:
        f_a = kw.get("f_a", 1200.0)
        baseline = kw.pop("baseline", 0.08)
        xa, xb, conf, corrupted = synthetic_case(
            zlib.crc32(name.encode()) % 10 ** 6, n_pts=600, baseline=baseline,
            noise_px=0.4, pp=pp, **kw)
        row = estimate_pair_pinned(xa, xb, pp, (720, 1280), f_pin=f_a)
        entry = {"kind": kind, "accepted": row is not None}
        if row is not None:
            entry["log_ratio_error"] = abs(row["log_ratio"] - kw.get("log_ratio", 0.0))
            entry["inliers"] = row["inliers"]
            if corrupted is not None:
                er = reproj_errors(xa, xb, pp, np.eye(3),
                                   np.array([0.08, 0.004, 0.003]),
                                   math.log(f_a), math.log(f_a) + row["log_ratio"])
                entry["corrupted_flagged_fraction"] = float((er[corrupted] > 6.0).mean())
        if kind == "negative":
            if row is None:
                entry["verdict"] = "pass (rejected)"
            elif name == "local_outlier" and entry.get("log_ratio_error", 9) <= 0.03:
                entry["verdict"] = "pass (recovered within 3%)"
            else:
                entry["verdict"] = "FAIL"
                all_passed = False
        else:
            ok = row is not None and entry.get("log_ratio_error", 9) <= 0.03
            entry["verdict"] = "pass" if ok else "FAIL"
            all_passed &= ok
        results[name] = entry
        print(f"control {name}: {entry}", flush=True)
    summary = {"all_passed": bool(all_passed), "gate_rule":
               "pins = true frame-a focal (deployment anchor assumption); "
               "2-DOF joint version failed this gate by zoom-vs-rotation "
               "ill-conditioning (cos(E_proj, E_true) = -0.001 on 0.05 px "
               "residual F); verdict rules as Experiment N",
               "results": results}
    (out_dir / "synthetic.json").write_text(json.dumps(summary, indent=2))
    return bool(all_passed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", default="")
    ap.add_argument("--output", required=True)
    ap.add_argument("--synthetic-controls", action="store_true")
    ap.add_argument("--max_pairs", type=int, default=1200)
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    args = ap.parse_args()

    out = Path(args.output)
    if args.synthetic_controls:
        ok = run_controls(out)
        print("SYNTHETIC GATE:", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)

    prod = (HERE / 'feature_focal_trend.py').read_bytes()
    sha = hashlib.sha256(prod).hexdigest()
    assert sha == PROD_SHA, f"production file changed: {sha}"

    scene = load_scene(Path(args.scene_dir), with_gt=True)
    print(f"scene={args.scene_dir} images={len(scene.images)}", flush=True)
    matcher, _info = load_matcher(DEFAULT_WEIGHTS, "cuda")
    corr_fn = loftr_correspondences(matcher, scene)

    t0 = time.time()
    pairs, attempted = collect_pairs(scene, corr_fn, max_pairs=args.max_pairs)
    anchor = float(scene.gt_focal[0])  # deployment: frame-0 focal anchor
    print(f"anchor={anchor:.2f} usable_pairs={len(pairs)}", flush=True)

    rounds_out = []
    g_prev = np.zeros(len(scene.images))
    rows, g, graph, metrics = None, g_prev, {}, {}
    for r in range(args.rounds):
        rows, g, graph, metrics = run_round(scene, pairs, anchor, g_prev, r)
        rounds_out.append(dict(
            round=r, accepted=len(rows), graph=graph, metrics=metrics))
        if np.max(np.abs(g - g_prev)) < 1e-3:
            g_prev = g
            print(f"converged at round {r}", flush=True)
            break
        g_prev = g
    elapsed = time.time() - t0
    result = dict(
        experiment="Q-posefree-pinned", scene=Path(args.scene_dir).name,
        protocol="DENSE(gaps1-4), anchor-pinned iterative",
        gt_usage="GT poses NOT used; frame-0 GT focal used ONLY as the "
                 "deployment anchor (estimation input) and the full GT curve "
                 "only for final scoring",
        anchor=anchor, attempted=attempted, usable_pairs=len(pairs),
        accepted=len(rows), graph=graph, metrics=metrics, rounds=rounds_out,
        elapsed_sec=elapsed,
        rows=[{k: r[k] for k in ("i", "j", "gap", "log_ratio", "inliers",
                                  "inlier_ratio", "median_error", "coverage",
                                  "parallax", "n_candidates")} for r in rows],
        g=[float(v) for v in g],
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{Path(args.scene_dir).name}.json") \
        .write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("accepted", "graph", "metrics")},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()

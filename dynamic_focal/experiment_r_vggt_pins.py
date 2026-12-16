#!/usr/bin/env python
"""Experiment R: VGGT-pinned pose-free ratio graph (the R3 architecture).

After Experiment Q falsified single-anchor bootstrap (both scenes diverge:
070 37->94->100%, 523 12->53->92%), the pin source becomes an external coarse
curve from VGGT-1B (vggt_coarse_focal.py). This run answers the deployment
question: given VGGT's window-level focal (10-16% error, cross-window scale
drift), does the Q estimator + production integrate_curve + frame-0 anchor
recover a curve at <= 2x Experiment N's accuracy (070 <= 21.8%, 523 <= 19%)?

Protocol:
  pins(round A) = raw VGGT focal curve (absolute, per train frame)
  -> Q's _estimate_impl per pair (1-DOF, f_a pinned), DENSE gaps 1-4
  -> integrate_curve -> evaluate (frame-0 GT anchor; GT only for scoring)
  pins(round B) = anchored curve from round A (one refinement step; Q showed
  iteration can diverge - report whether VGGT-quality pins are inside the
  convergence basin)

LoFTR raw matches are cached to disk (npz) so future variants skip the
hours-long matching phase. RANSAC F and inlier sets are recomputed per run
(cheap, keeps estimator code as the only variable).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import cv2  # noqa: E402

from experiment_q_posefree_ratio import (  # noqa: E402
    _estimate_impl, loftr_correspondences, ransac_inliers,
)
from experiment_m_loftr_ratio import DEFAULT_WEIGHTS, load_matcher, match_loftr  # noqa: E402
from feature_focal_trend import (  # noqa: E402
    _graph_components, evaluate, integrate_curve, load_scene,
)

ROUNDS = 2


def collect_pairs_cached(scene, corr_fn, cache_path, gaps=(1, 2, 3, 4),
                         max_pairs=1200):
    """LoFTR raw matches cached to disk; RANSAC/inlier extraction per run."""
    cache_path = Path(cache_path)
    n = len(scene.images)
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=False)
        raw = []
        for k in range(int(z["n"])):
            raw.append((int(z[f"i{k}"]), int(z[f"j{k}"]),
                        z[f"p0_{k}"], z[f"p1_{k}"], z[f"c_{k}"]))
        print(f"match cache loaded: {len(raw)} pairs from {cache_path}",
              flush=True)
    else:
        raw, attempted = [], 0
        for gap in gaps:
            for i in range(n - gap):
                if attempted >= max_pairs:
                    break
                attempted += 1
                corr = corr_fn(i, i + gap)
                if corr is None:
                    continue
                xa, xb, conf = corr
                raw.append((i, i + gap, xa, xb, conf))
            print(f"GAP {gap} attempted={attempted} matched={len(raw)}",
                  flush=True)
            if attempted >= max_pairs:
                break
        payload = {"n": len(raw)}
        for k, (i, j, xa, xb, conf) in enumerate(raw):
            payload[f"i{k}"] = i
            payload[f"j{k}"] = j
            payload[f"p0_{k}"] = xa.astype(np.float32)
            payload[f"p1_{k}"] = xb.astype(np.float32)
            payload[f"c_{k}"] = conf.astype(np.float32)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, **payload)
        print(f"match cache written: {len(raw)} pairs -> {cache_path}",
              flush=True)

    pairs = []
    for i, j, xa, xb, conf in raw:
        if len(xa) > 1500:
            idx = np.argsort(-conf)[:1500]
            xa, xb = xa[idx], xb[idx]
        m = ransac_inliers(xa, xb)
        if m is None:
            continue
        F, _ = cv2.findFundamentalMat(xa.astype(np.float64),
                                      xb.astype(np.float64),
                                      cv2.FM_RANSAC, 1.0, 0.999)
        pairs.append(dict(i=i, j=j, gap=j - i, F=F, xi=xa[m], xj=xb[m]))
    print(f"usable pairs after RANSAC: {len(pairs)}", flush=True)
    return pairs


def run_round(scene, pairs, pins, round_idx):
    pp = (scene.size[0] / 2.0, scene.size[1] / 2.0)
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
    # integration is gauge g0=0; evaluate anchors at GT[0] like N and Q
    g = integrate_curve(len(scene.images), rows, curvature=0.03,
                        allow_disconnected=True)
    metrics = evaluate(scene, g, rows)
    print(f"ROUND {round_idx}: accepted={len(rows)} graph={graph} "
          f"anchored_med={metrics.get('anchored_median_error')}", flush=True)
    return rows, g, graph, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_dir", required=True)
    ap.add_argument("--vggt_npz", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--match_cache", default="")
    args = ap.parse_args()

    scene = load_scene(Path(args.scene_dir), with_gt=True)
    z = np.load(Path(args.vggt_npz))
    vggt_focal = z["focal_px"].astype(np.float64)
    assert len(vggt_focal) == len(scene.images), \
        f"VGGT curve length {len(vggt_focal)} != {len(scene.images)}"
    gt = scene.gt_focal
    vggt_err = float(np.median(np.abs(vggt_focal / gt - 1)))
    print(f"scene={args.scene_dir} VGGT raw median err={vggt_err:.4f}",
          flush=True)

    cache = args.match_cache or str(
        Path(args.output) / f"match_cache_{Path(args.scene_dir).name}.npz")
    matcher, _info = load_matcher(DEFAULT_WEIGHTS, "cuda")
    corr_fn = loftr_correspondences(matcher, scene)

    t0 = time.time()
    pairs = collect_pairs_cached(scene, corr_fn, cache)

    rounds_out = []
    g_prev = None
    rows = g = graph = metrics = None
    pins = vggt_focal
    for r in range(ROUNDS):
        rows, g, graph, metrics = run_round(scene, pairs, pins, r)
        rounds_out.append(dict(round=r, accepted=len(rows), graph=graph,
                               metrics=metrics))
        if r == 0:
            # round B pins: the anchored curve implied by round A's g
            pins = gt[0] * np.exp(g)
    elapsed = time.time() - t0
    result = dict(
        experiment="R-vggt-pins", scene=Path(args.scene_dir).name,
        protocol="DENSE(gaps1-4), VGGT pins, 1 refinement round",
        gt_usage="GT poses never used; frame-0 GT focal is the scoring anchor "
                 "(evaluate) and full GT curve for scoring only; VGGT curve "
                 "is the only estimation prior",
        vggt_raw_median_error=vggt_err,
        accepted=len(rows), graph=graph, metrics=metrics, rounds=rounds_out,
        elapsed_sec=elapsed,
        g=[float(v) for v in g],
    )
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{Path(args.scene_dir).name}.json") \
        .write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in
                      ("vggt_raw_median_error", "accepted", "graph",
                       "metrics")}, indent=2), flush=True)


if __name__ == "__main__":
    main()

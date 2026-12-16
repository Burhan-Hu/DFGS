"""Experiment M: isolated LoFTR dense-matcher relative-focal experiment.

Production feature code is imported read-only. GT is loaded only after all pair
fits and graph integration have completed, and is used only for final scoring.
See EXPERIMENT_M_LOFTR_RATIO.md for the pre-registered protocol.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from kornia.feature import LoFTR
import kornia.feature.loftr.loftr as loftr_module

import feature_focal_trend as production


DEFAULT_WEIGHTS = Path(os.environ.get(
    "LOFTR_WEIGHTS",
    Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "loftr_indoor.ckpt",
))
DEFAULT_GAPS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_matcher(weights: Path, device: str = "cuda"):
    if not weights.is_file():
        raise FileNotFoundError(f"LoFTR weights not found: {weights}")
    config = copy.deepcopy(loftr_module.default_cfg)
    # The official indoor checkpoint uses the original positional encoding.
    # Kornia only enables temp_bug_fix automatically for "indoor_new".
    config["coarse"]["temp_bug_fix"] = False
    matcher = LoFTR(pretrained=None, config=config)
    checkpoint = torch.load(weights, map_location="cpu")
    if "state_dict" not in checkpoint:
        raise RuntimeError("LoFTR checkpoint has no state_dict")
    matcher.load_state_dict(checkpoint["state_dict"], strict=True)
    matcher = matcher.to(device).eval()
    metadata = {
        "weights": str(weights),
        "weight_bytes": weights.stat().st_size,
        "weight_sha256": file_sha256(weights),
        "strict_load": True,
        "parameters": sum(parameter.numel() for parameter in matcher.parameters()),
        "config": config,
        "device": device,
        "input": "original grayscale uint8 -> float32 / 255; no resize or enhancement",
        "confidence_handling": "all matches; clip scores to [0.01, 1.0] as fit weights",
    }
    return matcher, metadata


def match_loftr(matcher, image0: np.ndarray, image1: np.ndarray):
    if image0.shape != image1.shape:
        raise ValueError("M1 requires equal-size image pairs")
    tensor0 = torch.from_numpy(image0).float()[None, None] / 255.0
    tensor1 = torch.from_numpy(image1).float()[None, None] / 255.0
    device = next(matcher.parameters()).device
    started = time.perf_counter()
    with torch.inference_mode():
        output = matcher({"image0": tensor0.to(device), "image1": tensor1.to(device)})
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    points0 = output["keypoints0"].detach().cpu().numpy().astype(np.float64)
    points1 = output["keypoints1"].detach().cpu().numpy().astype(np.float64)
    confidence = output["confidence"].detach().cpu().numpy().astype(np.float64)
    return points0, points1, confidence, elapsed


def fit_matched_pair(scene, matcher, i: int, j: int, compensate_rotation: bool = True):
    points0, points1, confidence, elapsed = match_loftr(
        matcher, scene.images[i], scene.images[j]
    )
    record = {
        "i": i,
        "j": j,
        "gap": j - i,
        "matcher": "LoFTR indoor",
        "matches": len(points0),
        "elapsed_seconds": elapsed,
        "fit_status": "rejected",
    }
    if len(points0) < 12:
        record["reject_reason"] = "fewer_than_12_matches"
        return None, record
    record["confidence"] = {
        "min": float(confidence.min()),
        "median": float(np.median(confidence)),
        "max": float(confidence.max()),
    }
    center = np.asarray(scene.size, dtype=np.float64) / 2.0
    rotation = np.eye(2)
    if compensate_rotation:
        relative = scene.poses[j, :3, :3].T @ scene.poses[i, :3, :3]
        rotation = relative[:2, :2]
        rotation /= max(np.sqrt(abs(np.linalg.det(rotation))), 1e-12)
    row = production.fit_pair_zoom(points0, points1, confidence, center, rotation)
    if row is None:
        record["reject_reason"] = "production_fit_acceptance_failed"
        return None, record
    row.update(i=i, j=j, gap=j - i, matcher="LoFTR indoor",
               elapsed_seconds=elapsed)
    record["fit_status"] = "accepted"
    record["fit"] = row
    return row, record


def graph_diagnostics(n: int, rows: list[dict]) -> dict:
    labels, sizes = production._graph_components(n, rows)
    return {
        "connected": bool(len(sizes) == 1),
        "components": int(len(sizes)),
        "largest": int(sizes.max()),
        "isolated": int(np.sum(sizes == 1)),
        "cycle_rank": int(len(rows) - n + len(sizes)),
        "accepted_adjacent": int(sum(row["gap"] == 1 for row in rows)),
    }


def integrate_or_report(scene, rows: list[dict], curvature: float = .03):
    graph = graph_diagnostics(len(scene.images), rows)
    if not graph["connected"]:
        return None, graph
    if graph["isolated"] and len(rows) > 0:
        first_label = production._graph_components(len(scene.images), rows)[0][0]
        if production._graph_components(len(scene.images), rows)[1][first_label] == 1:
            return None, graph
    curve = production.integrate_curve(len(scene.images), rows, curvature=curvature)
    return curve, graph


def frozen_pairs(k_path: Path, backend: str, protocol: str) -> list[tuple[int, int]]:
    data = json.loads(k_path.read_text())
    block = data["backends"][backend][protocol]
    return [(int(item["i"]), int(item["j"])) for item in block["attempts"]]


def run_protocol(scene, matcher, pairs: list[tuple[int, int]], protocol: str,
                 curvature: float = .03) -> dict:
    rows = []
    attempts = []
    for index, (i, j) in enumerate(pairs, 1):
        row, attempt = fit_matched_pair(scene, matcher, i, j)
        attempts.append(attempt)
        if row is not None:
            rows.append(row)
        if index % 25 == 0 or index == len(pairs):
            graph = graph_diagnostics(len(scene.images), rows)
            print(f"{protocol} attempted={index}/{len(pairs)} accepted={len(rows)} "
                  f"components={graph['components']} adjacent={graph['accepted_adjacent']}",
                  flush=True)
    curve, graph = integrate_or_report(scene, rows, curvature)
    result = {
        "protocol": protocol,
        "attempted": len(pairs),
        "accepted": len(rows),
        "graph": graph,
        "attempts": attempts,
        "pairs": rows,
        "g": None if curve is None else curve.tolist(),
    }
    if curve is not None:
        result["metrics"] = production.evaluate(scene, curve, rows)
    return result


def run_k2(scene, matcher, max_pairs: int = 1200,
           gaps=DEFAULT_GAPS, curvature: float = .03) -> dict:
    n = len(scene.images)
    rows = []
    attempts = []
    attempted = 0
    labels, sizes = production._graph_components(n, rows)
    for gap in gaps:
        for i in range(n - gap):
            if attempted >= max_pairs:
                break
            j = i + gap
            if gap > 1 and labels[i] == labels[j]:
                continue
            attempted += 1
            row, attempt = fit_matched_pair(scene, matcher, i, j)
            attempts.append(attempt)
            if row is not None:
                rows.append(row)
                labels, sizes = production._graph_components(n, rows)
            if attempted % 25 == 0:
                graph = graph_diagnostics(n, rows)
                print(f"K2 attempted={attempted} accepted={len(rows)} "
                      f"components={graph['components']} adjacent={graph['accepted_adjacent']}",
                      flush=True)
        _, sizes = production._graph_components(n, rows)
        print(f"K2 GAP {gap} attempted={attempted} accepted={len(rows)} "
              f"components={len(sizes)}", flush=True)
        if len(sizes) == 1 or attempted >= max_pairs:
            break
    curve, graph = integrate_or_report(scene, rows, curvature)
    result = {
        "protocol": "K2_production_gap_schedule",
        "attempted": attempted,
        "accepted": len(rows),
        "graph": graph,
        "attempts": attempts,
        "pairs": rows,
        "g": None if curve is None else curve.tolist(),
    }
    if curve is not None:
        result["metrics"] = production.evaluate(scene, curve, rows)
    return result


def transform_image(image: np.ndarray, scale: float, translation=(0.0, 0.0),
                    angle_degrees: float = 0.0) -> np.ndarray:
    height, width = image.shape
    center = np.array([width / 2.0, height / 2.0], dtype=np.float64)
    angle = np.deg2rad(angle_degrees)
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]], dtype=np.float64)
    matrix = np.zeros((2, 3), dtype=np.float64)
    matrix[:, :2] = scale * rotation
    matrix[:, 2] = center - scale * rotation @ center + np.asarray(translation)
    return cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)


def synthetic_controls(matcher, seed: int = 20261215) -> dict:
    rng = np.random.default_rng(seed)
    height, width = 360, 640
    base = rng.normal(0, 1, (height * 2, width * 2)).astype(np.float32)
    base = cv2.GaussianBlur(base, (0, 0), 1.0)
    base = np.clip(base * 55 + 128, 0, 255).astype(np.uint8)
    base = base[:height, :width]
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    cases = []

    def add_case(name, image1, expected_ratio, expect_accepted, rotation=None):
        scene = production.Scene(name, [base.copy(), image1], poses,
                                np.array([0.0, 1.0]), poses[:, :3, 3], None)
        row, attempt = fit_matched_pair(scene, matcher, 0, 1,
                                        compensate_rotation=rotation is not None)
        if rotation is not None and row is None and attempt["matches"] >= 12:
            # Synthetic controls have known image-plane rotation. Real scenes
            # obtain the same compensation from their known camera poses.
            points0, points1, confidence, _ = match_loftr(matcher, base, image1)
            center = np.asarray(scene.size, dtype=np.float64) / 2.0
            row = production.fit_pair_zoom(points0, points1, confidence, center,
                                           rotation)
            if row is not None:
                attempt["fit_status"] = "accepted"
                attempt["fit"] = row
        passed = (row is not None) if expect_accepted else (row is None)
        error = None if row is None else abs(float(np.log(row["ratio"] / expected_ratio)))
        if expect_accepted:
            passed = passed and error is not None and error <= 0.01
        cases.append({
            "name": name,
            "expected_ratio": expected_ratio,
            "expect_accepted": expect_accepted,
            "accepted": row is not None,
            "abs_log_ratio_error": error,
            "passed": bool(passed),
            "attempt": attempt,
        })
        print("CONTROL", name, "passed", passed, "accepted", row is not None,
              "error", error, flush=True)

    add_case("pure_zoom", transform_image(base, 1.12), 1.12, True)
    add_case("zoom_translation", transform_image(base, 0.91, (13.0, -9.0)), 0.91, True)
    angle = np.deg2rad(4.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle)],
                         [np.sin(angle), np.cos(angle)]])
    add_case("zoom_rotation", transform_image(base, 1.07, angle_degrees=4.0),
             1.07, True, rotation=rotation)

    # A smooth non-rigid deformation has no single valid global zoom.
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    map_x = xx + 7.0 * np.sin(yy / 37.0) + 2.0 * np.sin(xx / 53.0)
    map_y = yy + 5.0 * np.sin(xx / 41.0)
    nonrigid = cv2.remap(base, map_x, map_y, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT_101)
    add_case("nonrigid_negative", nonrigid, 1.0, False)

    unrelated = rng.normal(0, 1, (height, width)).astype(np.float32)
    unrelated = np.clip(unrelated * 55 + 128, 0, 255).astype(np.uint8)
    add_case("unrelated_negative", unrelated, 1.0, False)

    valid = transform_image(base, 1.09, (4.0, -3.0))
    points0, points1, confidence, _ = match_loftr(matcher, base, valid)
    shuffled = points1.copy()
    rng.shuffle(shuffled)
    scene = production.Scene("shuffled_output_negative", [base, valid], poses,
                            np.array([0.0, 1.0]), poses[:, :3, 3], None)
    center = np.asarray(scene.size, dtype=np.float64) / 2.0
    row = production.fit_pair_zoom(points0, shuffled, confidence, center)
    cases.append({"name": "shuffled_output_negative", "expect_accepted": False,
                  "accepted": row is not None, "passed": row is None,
                  "matches": len(points0)})
    print("CONTROL shuffled_output_negative passed", row is None, flush=True)

    # Corrupt one compact image region while retaining the valid global matches.
    corrupted = points1.copy()
    region = (points0[:, 0] > width * .4) & (points0[:, 0] < width * .6) & \
             (points0[:, 1] > height * .4) & (points0[:, 1] < height * .6)
    corrupted[region] += np.array([45.0, -35.0])
    row = production.fit_pair_zoom(points0, corrupted, confidence, center)
    error = None if row is None else abs(float(np.log(row["ratio"] / 1.09)))
    # Strict pre-registration: every negative control must be rejected. The
    # original implementation incorrectly passed an accepted fit with small
    # ratio error; preserve that defect in historical JSON, not in this code.
    passed = row is None
    cases.append({"name": "local_outlier_negative", "expect_accepted": False,
                  "accepted": row is not None, "abs_log_ratio_error": error,
                  "passed": bool(passed), "matches": len(points0),
                  "corrupted_matches": int(region.sum())})
    print("CONTROL local_outlier_negative passed", passed, "accepted", row is not None,
          "error", error, flush=True)
    return {"seed": seed, "all_passed": bool(all(case["passed"] for case in cases)),
            "cases": cases}


def production_integration_control() -> dict:
    """Reuse production rows and verify M's integration wrapper is identical."""
    scene = production.make_synthetic_scene(seed=7, n=80)
    curve, rows = production.estimate_trend(scene)
    wrapped_curve, graph = integrate_or_report(scene, rows)
    if wrapped_curve is None:
        raise RuntimeError("production control graph was unexpectedly rejected")
    difference = float(np.max(np.abs(wrapped_curve - curve)))
    metrics = production.evaluate(scene, wrapped_curve, rows)
    result = {
        "production_feature_sha256": file_sha256(Path(production.__file__)),
        "frames": len(scene.images),
        "accepted_pairs": len(rows),
        "graph": graph,
        "max_abs_curve_difference": difference,
        "metrics": metrics,
        "passed": bool(difference <= 1e-12 and graph["connected"]),
    }
    print("PRODUCTION_CONTROL", json.dumps(result), flush=True)
    return result


def evaluate_success(result: dict, scene_name: str) -> dict:
    graph = result["K1"]["graph"]
    metrics = result["K1"].get("metrics", {})
    adjacent_target = 210 if scene_name == "indoors_000070" else 219
    median_target = .10 if scene_name == "indoors_000070" else .03
    r10_target = .60 if scene_name == "indoors_000070" else .75
    checks = {
        "accepted_adjacent": graph["accepted_adjacent"] >= adjacent_target,
        "components": graph["components"] <= 5,
        "anchored_median": metrics.get("anchored_median_error", 1.0) <= median_target,
        "anchored_r10": metrics.get("anchored_r10", 0.0) >= r10_target,
    }
    return {"checks": checks, "passed": bool(all(checks.values())),
            "targets": {"accepted_adjacent": adjacent_target,
                        "components": 5, "anchored_median": median_target,
                        "anchored_r10": r10_target}}


def run_real_scene(scene_dir: Path, output: Path, matcher, matcher_metadata: dict,
                   k_path: Path, protocols=("K1", "K2")) -> dict:
    scene = production.load_scene(scene_dir, with_gt=False)
    result = {
        "experiment": "M_loftr_ratio",
        "scene": scene.name,
        "scene_dir": str(scene_dir),
        "production_feature_sha256": file_sha256(Path(production.__file__)),
        "gt_usage": "Evaluation only after fitting; no GT-based filtering or selection.",
        "matcher": matcher_metadata,
        "config": {"curvature": .03, "gaps": list(DEFAULT_GAPS), "max_pairs": 1200},
    }
    for protocol in protocols:
        if protocol == "K1":
            pairs = frozen_pairs(k_path, "sift_control", "K1")
            result["K1"] = run_protocol(scene, matcher, pairs,
                                        "K1_frozen_historical_attempts")
        elif protocol == "K2":
            result["K2"] = run_k2(scene, matcher)
        else:
            raise ValueError(protocol)
    # GT enters only here, after every M pair fit and curve integration is done.
    scene_with_gt = production.load_scene(scene_dir, with_gt=True)
    for protocol in protocols:
        if result[protocol]["g"] is not None:
            result[protocol]["metrics"] = production.evaluate(
                scene_with_gt, np.asarray(result[protocol]["g"]), result[protocol]["pairs"]
            )
    result["success"] = evaluate_success(result, scene.name)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
    print("SUMMARY", json.dumps({"scene": scene.name,
                                 "K1_graph": result["K1"]["graph"],
                                 "K1_metrics": result["K1"].get("metrics"),
                                 "success": result["success"]}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-dir", type=Path)
    parser.add_argument("--k-json", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--synthetic-controls", action="store_true")
    parser.add_argument("--production-control", action="store_true")
    parser.add_argument("--protocols", nargs="+", choices=("K1", "K2"), default=("K1", "K2"))
    args = parser.parse_args()
    if args.synthetic_controls and args.scene_dir is not None:
        parser.error("choose synthetic controls or a real scene, not both")
    if args.production_control and (args.synthetic_controls or args.scene_dir is not None):
        parser.error("production control cannot be combined with another run")
    if not args.synthetic_controls and not args.production_control and \
            (args.scene_dir is None or args.k_json is None):
        parser.error("real scenes require --scene-dir and --k-json")
    if args.production_control:
        result = {"experiment": "M_loftr_ratio", "control": production_integration_control()}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2))
        if not result["control"]["passed"]:
            raise SystemExit(2)
        return
    matcher, metadata = load_matcher(args.weights, args.device)
    if args.synthetic_controls:
        result = {"experiment": "M_loftr_ratio", "matcher": metadata,
                  "controls": synthetic_controls(matcher)}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2))
        print("SUMMARY", json.dumps({"all_passed": result["controls"]["all_passed"]}),
              flush=True)
        if not result["controls"]["all_passed"]:
            raise SystemExit(2)
    else:
        run_real_scene(args.scene_dir, args.output, matcher, metadata, args.k_json,
                       args.protocols)


if __name__ == "__main__":
    main()

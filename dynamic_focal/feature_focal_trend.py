"""Image-feature relative focal trend, anchored at the first training frame.

This is an image-only pilot: no 7DGS training and no GT focal in matching,
filtering, model selection, or fitting. GT focal is read only by the evaluation
functions after the estimated curve has been produced.

Model:
    log f_t = log f_0 + g_t,  g_0 = 0.

For each frame pair we robustly fit a principal-point-centred zoom/similarity
model. Pair log-ratios are integrated on a weighted graph with a weak curvature
penalty. A synthetic pure-zoom control validates the complete pipeline.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares


@dataclass
class Scene:
    name: str
    images: list[np.ndarray]
    poses: np.ndarray
    times: np.ndarray
    centers: np.ndarray
    gt_focal: np.ndarray | None
    path: Path | None = None

    @property
    def size(self) -> tuple[int, int]:
        return self.images[0].shape[1], self.images[0].shape[0]


def load_scene(scene_dir: Path, with_gt: bool = False) -> Scene:
    meta = json.loads((scene_dir / "transforms_train.json").read_text())
    frames = meta["frames"]
    images = [cv2.imread(str(scene_dir / f["file_path"]), cv2.IMREAD_GRAYSCALE)
              for f in frames]
    if any(im is None for im in images):
        raise RuntimeError(f"failed to read an image under {scene_dir}")
    poses = np.asarray([f["transform_matrix"] for f in frames], dtype=np.float64)
    # JSON is Blender c2w; OpenCV c2w flips the Y/Z basis columns.
    poses[:, :3, 1:3] *= -1.0
    gt = np.asarray([f["fl_x"] for f in frames], dtype=np.float64) if with_gt else None
    return Scene(scene_dir.name, images, poses,
                 np.asarray([f["time"] for f in frames], dtype=np.float64),
                 poses[:, :3, 3], gt, scene_dir)


def make_synthetic_scene(seed: int = 7, n: int = 80) -> Scene:
    """Pure zoom of a fixed texture with known non-monotonic focal trend."""
    rng = np.random.default_rng(seed)
    h, w = 360, 640
    base = rng.normal(0, 1, (h * 3, w * 3)).astype(np.float32)
    base = gaussian_filter1d(base, 1.2, axis=0)
    base = gaussian_filter1d(base, 1.2, axis=1)
    base = np.clip(base * 55 + 128, 0, 255).astype(np.uint8)
    t = np.linspace(0, 1, n)
    focal = 420 * np.exp(.65 * np.sin(2 * np.pi * t) - .35 * t)
    images = []
    for f in focal:
        s = f / focal[0]
        # Sample the source so that source = c + (target-c)/s: target zoom=s.
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        sx = ((xx - w / 2) / s + w / 2).astype(np.float32)
        sy = ((yy - h / 2) / s + h / 2).astype(np.float32)
        images.append(cv2.remap(base, sx, sy, cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT_101))
    poses = np.repeat(np.eye(4)[None], n, axis=0)
    return Scene("synthetic_pure_zoom", images, poses, t,
                 poses[:, :3, 3], focal)


def _sharpness_metrics(gray: np.ndarray) -> dict[str, float]:
    """Resolution-normalized image-only blur proxies, not a blur-kernel fit."""
    h, w = gray.shape
    scale = 640.0 / max(h, w)
    small = cv2.resize(gray, (max(1, round(w * scale)), max(1, round(h * scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1 else gray
    g = small.astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    energy = max(float(np.mean(g * g)), 1e-12)
    return {"laplacian_var_norm": float(np.var(lap) / energy),
            "tenengrad_norm": float(np.mean(grad * grad) / energy)}


def _matching_image(gray: np.ndarray, mode: str = "none") -> np.ndarray:
    """Enhance only the copy used for correspondence extraction.

    The original scene image is never modified and is still the reconstruction
    target.  ``clahe`` improves local contrast; ``unsharp`` is a conservative
    matching aid, not a claim to recover true high-frequency detail.
    """
    if mode == "none":
        return gray
    if mode == "clahe":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if mode == "unsharp":
        blur = cv2.GaussianBlur(gray, (0, 0), 1.2)
        return cv2.addWeighted(gray, 1.6, blur, -0.6, 0)
    raise ValueError(f"unknown matching image mode: {mode}")


def _blur_confidence(metrics: dict[str, float]) -> float:
    """Conservative image-only confidence in [0.35, 1.0].

    The thresholds are fixed operating points, not fitted to GT.  Blur reduces
    descriptor trust but never removes a frame from the graph.
    """
    lap = metrics["laplacian_var_norm"]
    ten = metrics["tenengrad_norm"]
    lap_q = float(np.clip((np.log(max(lap, 1e-12)) - np.log(.005)) /
                          (np.log(.08) - np.log(.005)), 0.0, 1.0))
    ten_q = float(np.clip((np.log(max(ten, 1e-12)) - np.log(.01)) /
                          (np.log(.25) - np.log(.01)), 0.0, 1.0))
    return float(np.clip(.35 + .65 * np.sqrt(lap_q * ten_q), .35, 1.0))


def extract_sift(images: list[np.ndarray], nfeatures: int = 5000,
                 matching_image: str = "none"):
    cv2.setNumThreads(2)
    sift = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=0.004)
    feats = [sift.detectAndCompute(_matching_image(im, matching_image), None)
             for im in images]
    if any(des is None for _, des in feats):
        raise RuntimeError("SIFT produced no descriptors")
    return feats


def _match_at_scale(feats, i: int, j: int, ratio: float, cross_check: bool,
                     scale: float = 1.0):
    kp0, des0 = feats[i]
    kp1, des1 = feats[j]
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    raw = matcher.knnMatch(des0, des1, k=2)
    good = [m for m, n in raw if m.distance < ratio * n.distance]
    if cross_check:
        reverse = matcher.match(des1, des0)
        good = [m for m in good if reverse[m.trainIdx].trainIdx == m.queryIdx]
    if len(good) < 12:
        return None
    accepted = {(m.queryIdx, m.trainIdx) for m in good}
    pairs = [(m, n) for m, n in raw
             if m.distance < ratio * n.distance and (m.queryIdx, m.trainIdx) in accepted]
    p0 = np.float32([kp0[m.queryIdx].pt for m, _ in pairs]) / scale
    p1 = np.float32([kp1[m.trainIdx].pt for m, _ in pairs]) / scale
    scores = np.float32([1 - m.distance / max(n.distance, 1e-12) for m, n in pairs])
    return p0, p1, scores


def match_pair(feats, i: int, j: int, ratio: float = .8,
               cross_check: bool = True, half_feats=None):
    """Match at full resolution, using half resolution only as a fallback.

    Concatenating both scales lets numerous weak half-resolution matches
    dominate the robust fit and can disconnect an otherwise valid frame graph.
    Full-resolution matches are therefore preferred; half-resolution matches
    are used only when too few full-resolution matches are available.  No GT
    or focus metadata enters this function.
    """
    full = _match_at_scale(feats, i, j, ratio, cross_check, 1.0)
    if half_feats is None or (full is not None and len(full[0]) >= 24):
        return full
    half = _match_at_scale(half_feats, i, j, ratio, cross_check, 2.0)
    if full is None:
        return half
    if half is None:
        return full
    return tuple(np.concatenate((a, b), axis=0) for a, b in zip(full, half))


def _residuals(params, p0, p1, center, weights, rotation):
    # params = [log zoom, tx, ty]. Rotation is known-pose compensation.
    r = np.exp(params[0])
    q = (p0 - center) @ rotation.T * r + center + params[1:3]
    return ((q - p1) * np.sqrt(weights)[:, None]).ravel()


def fit_pair_zoom(p0, p1, scores, center, rotation=None, max_scale: float = 8.0,
                   min_inliers: int = 12, min_inlier_ratio: float = .25,
                   max_median_error: float = 3.0, min_coverage: float = .01):
    """Robust zoom fit; returns diagnostics, never a GT-dependent quantity."""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    weights = np.clip(np.asarray(scores, dtype=np.float64), .01, 1.0)
    if rotation is None:
        rotation = np.eye(2)
    # Initialization from a robust full affine/similarity estimate.
    M, _ = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC,
                                       ransacReprojThreshold=3.0, maxIters=3000)
    if M is None:
        return None
    A = M[:2, :2]
    zoom = float(np.sqrt(max(np.linalg.det(A), 1e-12)))
    zoom = float(np.clip(zoom, 1 / max_scale, max_scale))
    init = np.array([np.log(zoom), M[0, 2], M[1, 2]])
    lo = np.array([-np.log(max_scale), -np.inf, -np.inf])
    hi = np.array([np.log(max_scale), np.inf, np.inf])
    try:
        res = least_squares(_residuals, init, bounds=(lo, hi),
                            args=(p0, p1, center, weights, rotation),
                            loss="soft_l1", f_scale=1.5, max_nfev=150)
    except (ValueError, np.linalg.LinAlgError):
        return None
    r = float(np.exp(res.x[0]))
    raw = _residuals(res.x, p0, p1, center, weights, rotation).reshape(-1, 2)
    errors = np.linalg.norm(raw, axis=1)
    inliers = errors <= max_median_error
    n_in = int(inliers.sum())
    if n_in < min_inliers or n_in / len(p0) < min_inlier_ratio:
        return None
    # Spatial coverage: reject a fit supported only by one small image region.
    q = p0[inliers]
    cov = np.cov(q.T) if len(q) > 2 else np.eye(2)
    coverage = float(np.sqrt(max(np.linalg.det(cov), 0)) / max(np.prod(center * 2), 1))
    if coverage < min_coverage:
        return None
    return dict(log_ratio=float(np.log(r)), ratio=r, matches=len(p0),
                inliers=n_in, inlier_ratio=float(n_in / len(p0)),
                median_error=float(np.median(errors[inliers])), coverage=coverage,
                translation=res.x[1:3].tolist())


def _graph_components(n: int, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Return component labels and sizes for the accepted frame-pair graph."""
    parent = list(range(n))
    size = [1] * n

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if size[ra] < size[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        size[ra] += size[rb]

    for row in rows:
        union(row["i"], row["j"])
    labels = np.asarray([find(i) for i in range(n)], dtype=np.int64)
    _, labels = np.unique(labels, return_inverse=True)
    sizes = np.bincount(labels)
    return labels, sizes


def integrate_curve(n: int, rows: list[dict], curvature: float = .03,
                    allow_disconnected: bool = False,
                    frame_confidence: np.ndarray | None = None) -> np.ndarray:
    """Weighted graph integration of pair log-ratios with g_0 fixed to zero.

    A disconnected graph has no defined relative offset between components.  By
    default it is rejected.  With ``allow_disconnected=True`` the curvature term
    supplies an explicit minimum-curvature interpolation across unobservable
    intervals; those offsets are a temporal modeling assumption, not image
    evidence, and must be reported as such.
    """
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    labels, sizes = _graph_components(n, rows)
    if len(sizes) != 1 and not allow_disconnected:
        raise RuntimeError(
            f"frame graph is disconnected: {len(sizes)} components, "
            f"largest={int(sizes.max())}, isolated={int(np.sum(sizes == 1))}"
        )
    if sizes[labels[0]] == 1:
        raise RuntimeError(
            "frame zero is isolated: no accepted pair anchors the focal curve; "
            "refusing to fabricate an absolute relative-focal gauge"
        )
    if frame_confidence is None:
        frame_confidence = np.ones(n, dtype=np.float64)
    frame_confidence = np.asarray(frame_confidence, dtype=np.float64)
    if frame_confidence.shape != (n,):
        raise ValueError("frame confidence must have one value per frame")
    A = np.zeros((n, n), dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    for row in rows:
        i, j = row["i"], row["j"]
        # Conservative confidence: inlier count, ratio, residual and coverage.
        w = (row["inliers"] * row["inlier_ratio"] / (1 + row["median_error"] ** 2)
             * min(row["coverage"] / .15, 1.0)
             * np.sqrt(frame_confidence[i] * frame_confidence[j]))
        w = float(np.clip(w, 1e-6, None))
        A[i, i] += w
        A[j, j] += w
        A[i, j] -= w
        A[j, i] -= w
        b[i] -= w * row["log_ratio"]
        b[j] += w * row["log_ratio"]
    D2 = np.diff(np.eye(n), n=2, axis=0)
    A += curvature * (D2.T @ D2)
    A[0, :] = 0
    A[:, 0] = 0
    A[0, 0] = 1
    b[0] = 0
    g = np.linalg.solve(A, b)
    # A few robust reweighting passes suppress cycle-inconsistent pair ratios
    # without using GT.  Tree edges have zero residual and are unchanged.
    for _ in range(3):
        residual = np.asarray([g[r["j"]] - g[r["i"]] - r["log_ratio"] for r in rows])
        scale = max(float(np.median(np.abs(residual - np.median(residual)))) * 1.4826,
                    .01)
        robust = np.minimum(1.0, 2.5 * scale / np.maximum(np.abs(residual), 1e-12))
        A = np.zeros((n, n), dtype=np.float64)
        b = np.zeros(n, dtype=np.float64)
        for row, rw in zip(rows, robust):
            i, j = row["i"], row["j"]
            w = (row["inliers"] * row["inlier_ratio"] / (1 + row["median_error"] ** 2)
                 * min(row["coverage"] / .15, 1.0)
                 * np.sqrt(frame_confidence[i] * frame_confidence[j]) * float(rw))
            w = float(np.clip(w, 1e-6, None))
            A[i, i] += w
            A[j, j] += w
            A[i, j] -= w
            A[j, i] -= w
            b[i] -= w * row["log_ratio"]
            b[j] += w * row["log_ratio"]
        A += curvature * (D2.T @ D2)
        A[0, :] = 0
        A[:, 0] = 0
        A[0, 0] = 1
        b[0] = 0
        g = np.linalg.solve(A, b)
    return g


def estimate_trend(scene: Scene, gaps=(1, 2, 3, 4, 6, 8, 12, 16, 24, 32),
                   max_pairs: int = 1200, ratio: float = .8,
                   curvature: float = .03, compensate_rotation: bool = True,
                   allow_disconnected: bool = False, multiscale: bool = False,
                   blur_weighting: bool = False, matching_image: str = "none",
                   cross_check: bool = False, min_inliers: int = 12,
                   min_inlier_ratio: float = .25, min_coverage: float = .01):
    """Build a temporal graph, then integrate first-frame-anchored zoom.

    Adjacent frames are always attempted first.  Larger gaps are added only
    until every frame belongs to one component, so the result never depends on
    a lucky random sparse sample.  If ``allow_disconnected`` is true, a final
    minimum-curvature interpolation bridges featureless intervals and the graph
    diagnostics are returned for auditing.

    ``multiscale`` adds half-resolution SIFT as a fallback when full-resolution
    matching is sparse, avoiding dilution by weak coarse-scale matches.
    ``blur_weighting`` uses image-only sharpness to downweight pair evidence,
    never to discard a frame.  ``matching_image`` enhances only the feature
    extraction copy; reconstruction always uses the original images.
    """
    if multiscale:
        half = [cv2.resize(im, (max(1, im.shape[1] // 2), max(1, im.shape[0] // 2)),
                           interpolation=cv2.INTER_AREA) for im in scene.images]
        feats = extract_sift(scene.images, matching_image=matching_image)
        half_feats = extract_sift(half, matching_image=matching_image)
    else:
        feats = extract_sift(scene.images, matching_image=matching_image)
        half_feats = None
    blur_conf = np.ones(len(scene.images), dtype=np.float64)
    if blur_weighting:
        blur_conf = np.asarray([_blur_confidence(_sharpness_metrics(im))
                                for im in scene.images], dtype=np.float64)
    w, h = scene.size
    center = np.array([w / 2, h / 2], dtype=np.float64)
    n = len(scene.images)
    if max_pairs < n - 1:
        raise ValueError(f"max_pairs={max_pairs} cannot connect {n} frames")

    rows: list[dict] = []
    attempted = 0
    connected = False
    labels, sizes = _graph_components(n, rows)
    for gap in gaps:
        for i in range(n - gap):
            if attempted >= max_pairs:
                break
            j = i + gap
            # Adjacent edges provide the temporal backbone.  For larger gaps,
            # spend the pair budget only on edges that can merge components;
            # otherwise many redundant within-component pairs exhaust the
            # budget before isolated frame ranges are reached.
            if gap > 1 and labels[i] == labels[j]:
                continue
            attempted += 1
            matched = match_pair(feats, i, j, ratio, cross_check=cross_check,
                                 half_feats=None if half_feats is None else half_feats)
            if matched is not None:
                p0, p1, scores = matched
                rotation = np.eye(2)
                if compensate_rotation:
                    R = scene.poses[j, :3, :3].T @ scene.poses[i, :3, :3]
                    # Small-rotation image-plane approximation, normalized to
                    # remove the determinant drift of a truncated rotation.
                    rotation = R[:2, :2]
                    rotation /= max(np.sqrt(abs(np.linalg.det(rotation))), 1e-12)
                row = fit_pair_zoom(p0, p1, scores, center, rotation,
                                    min_inliers=min_inliers,
                                    min_inlier_ratio=min_inlier_ratio,
                                    min_coverage=min_coverage)
                if row is not None:
                    row.update(i=i, j=j, gap=gap)
                    rows.append(row)
                    labels, sizes = _graph_components(n, rows)
            if attempted % 25 == 0:
                print(f"PAIRS attempted={attempted} accepted={len(rows)} "
                      f"components={len(sizes)} largest={int(sizes.max())}", flush=True)
        _, sizes = _graph_components(n, rows)
        print(f"GAP {gap} attempted={attempted} accepted={len(rows)} "
              f"components={len(sizes)} largest={int(sizes.max())}", flush=True)
        if len(sizes) == 1:
            connected = True
            break
        if attempted >= max_pairs:
            break
    if not connected and not allow_disconnected:
        _, sizes = _graph_components(n, rows)
        raise RuntimeError(
            f"could not connect frame graph after {attempted} pairs: "
            f"{len(sizes)} components, largest={int(sizes.max())}, "
            f"isolated={int(np.sum(sizes == 1))}"
        )
    g = integrate_curve(n, rows, curvature, allow_disconnected=allow_disconnected,
                        frame_confidence=blur_conf if blur_weighting else None)
    return g, rows


def shape_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    p = np.log(np.maximum(pred, 1e-12))
    y = np.log(np.maximum(gt, 1e-12))
    p = p - p.mean()
    y = y - y.mean()
    return dict(shape_rmse=float(np.sqrt(np.mean((p - y) ** 2))),
                shape_corr=float(np.corrcoef(p, y)[0, 1]) if np.std(p) > 1e-12 else 0.0)


def evaluate(scene: Scene, g: np.ndarray, rows: list[dict]) -> dict:
    if scene.gt_focal is None:
        return {}
    gt = scene.gt_focal
    anchored = gt[0] * np.exp(g)
    out = shape_metrics(anchored, gt)
    out.update(anchored_median_error=float(np.median(np.abs(anchored / gt - 1))),
               anchored_r10=float(np.mean(np.abs(anchored / gt - 1) < .1)),
               constant_median_error=float(np.median(np.abs(gt[0] / gt - 1))),
               constant_shape_rmse=shape_metrics(np.full_like(gt, gt[0]), gt)["shape_rmse"])
    if rows:
        ratios = np.asarray([r["ratio"] for r in rows])
        gt_ratios = np.asarray([gt[r["j"]] / gt[r["i"]] for r in rows])
        out.update(pair_ratio_median_error=float(np.median(np.abs(ratios / gt_ratios - 1))),
                   pair_ratio_r10=float(np.mean(np.abs(ratios / gt_ratios - 1) < .1)),
                   pair_count=len(rows),
                   pair_inlier_ratio=float(np.median([r["inlier_ratio"] for r in rows])))
    return out


def write_intrinsics(scene: Scene, g: np.ndarray, output: Path,
                     anchor_focal: float | None = None) -> None:
    """Write first-frame-anchored per-frame intrinsics for both splits.

    ``anchor_focal`` is the supplied first-frame focal.  When omitted, the
    scene's first training ``fl_x`` is used.  Test frames are evaluated at the
    same continuous curve, so no test-frame focal is needed.
    """
    if len(g) != len(scene.images):
        raise ValueError("curve length does not match the training frame count")
    if anchor_focal is None:
        if scene.gt_focal is None:
            raise ValueError("an anchor focal is required when GT focal is unavailable")
        anchor_focal = float(scene.gt_focal[0])
    anchor_focal = float(anchor_focal)
    if not np.isfinite(anchor_focal) or anchor_focal <= 0:
        raise ValueError("anchor focal must be finite and positive")
    focal = anchor_focal * np.exp(np.asarray(g, dtype=np.float64))
    if not np.all(np.isfinite(focal)) or np.any(focal <= 0):
        raise ValueError("estimated focal curve is not finite and positive")
    w, h = scene.size
    cx, cy = w / 2.0, h / 2.0
    train_meta = json.loads((scene.path / "transforms_train.json").read_text())
    test_meta = json.loads((scene.path / "transforms_test.json").read_text())
    train_times = np.asarray([f["time"] for f in train_meta["frames"]], dtype=np.float64)
    test_times = np.asarray([f["time"] for f in test_meta["frames"]], dtype=np.float64)
    if not np.allclose(train_times, scene.times):
        raise ValueError("training times do not match the fitted curve")
    log_curve = np.log(focal)
    test_focal = np.exp(np.interp(test_times, train_times, log_curve))
    for meta, values in ((train_meta, focal), (test_meta, test_focal)):
        for frame, value in zip(meta["frames"], values):
            frame["fl_x"] = float(value)
            frame["fl_y"] = float(value)
            frame["cx"] = float(cx)
            frame["cy"] = float(cy)
    output.mkdir(parents=True, exist_ok=True)
    (output / "transforms_train.json").write_text(json.dumps(train_meta, indent=2))
    (output / "transforms_test.json").write_text(json.dumps(test_meta, indent=2))
    (output / "intrinsics_per_frame.json").write_text(json.dumps({
        "model": "log f_t = log f_0 + g_t; g_0=0",
        "anchor_focal": anchor_focal,
        "frames": [dict(time=float(t), fx=float(f), fy=float(f), cx=cx, cy=cy)
                   for t, f in zip(train_times, focal)],
    }, indent=2))
    print(f"INTRINSICS anchor={anchor_focal:.3f} train_range=[{focal.min():.2f},{focal.max():.2f}] "
          f"test_range=[{test_focal.min():.2f},{test_focal.max():.2f}] -> {output}", flush=True)


def run_scene(scene: Scene, output: Path, **kwargs) -> dict:
    g, rows = estimate_trend(scene, **kwargs)
    metrics = evaluate(scene, g, rows)
    _, sizes = _graph_components(len(g), rows)
    result = dict(scene=scene.name, frames=len(g), model="log f_t = log f_0 + g_t; g_0=0",
                  config=dict(kwargs),
                  graph=dict(connected=bool(len(sizes) == 1), components=len(sizes),
                             largest=int(sizes.max()), isolated=int(np.sum(sizes == 1))),
                  metrics=metrics, g=g.tolist(), pairs=rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, default=lambda value: value.tolist()
                                 if isinstance(value, np.ndarray) else float(value)))
    print("SUMMARY", json.dumps(dict(scene=scene.name, **result["graph"], **metrics)), flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-dir", type=Path)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-pairs", type=int, default=1200)
    ap.add_argument("--ratio", type=float, default=.8)
    ap.add_argument("--curvature", type=float, default=.03)
    ap.add_argument("--gaps", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8, 12, 16, 24, 32])
    ap.add_argument("--no-rotation-compensation", action="store_true")
    ap.add_argument("--allow-disconnected", action="store_true",
                    help="interpolate featureless intervals with a minimum-curvature prior")
    ap.add_argument("--multiscale", action="store_true",
                    help="add half-resolution SIFT support for large motion/zoom")
    ap.add_argument("--blur-weighting", action="store_true",
                    help="downweight pair evidence using image-only blur confidence")
    ap.add_argument("--matching-image", choices=("none", "clahe", "unsharp"), default="none",
                    help="enhance only the feature-extraction copy, never reconstruction images")
    ap.add_argument("--cross-check", action="store_true",
                    help="require mutual nearest-neighbour matches")
    ap.add_argument("--min-inliers", type=int, default=12)
    ap.add_argument("--min-inlier-ratio", type=float, default=.25)
    ap.add_argument("--min-coverage", type=float, default=.01)
    ap.add_argument("--write-intrinsics", type=Path,
                    help="write anchored transforms JSONs into this directory")
    ap.add_argument("--anchor-focal", type=float, default=None,
                    help="supplied first-frame focal; defaults to the first training fl_x")
    args = ap.parse_args()
    if args.synthetic:
        scene = make_synthetic_scene()
    elif args.scene_dir is not None:
        scene = load_scene(args.scene_dir, with_gt=True)
    else:
        ap.error("provide --scene-dir or --synthetic")
    result = run_scene(scene, args.output, max_pairs=args.max_pairs, ratio=args.ratio,
                       curvature=args.curvature, gaps=tuple(args.gaps),
                       compensate_rotation=not args.no_rotation_compensation,
                       allow_disconnected=args.allow_disconnected,
                       multiscale=args.multiscale, blur_weighting=args.blur_weighting,
                       matching_image=args.matching_image, cross_check=args.cross_check,
                       min_inliers=args.min_inliers,
                       min_inlier_ratio=args.min_inlier_ratio,
                       min_coverage=args.min_coverage)
    if args.write_intrinsics is not None:
        if args.synthetic:
            ap.error("--write-intrinsics requires --scene-dir")
        write_intrinsics(scene, np.asarray(result["g"], dtype=np.float64),
                         args.write_intrinsics, args.anchor_focal)


if __name__ == "__main__":
    main()

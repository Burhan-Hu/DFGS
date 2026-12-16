"""Convert one extracted InFlux++ Synth scene into the D-NeRF-style layout that
`7dgs/dataset.py::read_dnerf` already understands -- without touching 7DGS code.

The converter writes JSON sidecars *into* the extracted scene directory, so the
frames are never duplicated on disk.

What it writes
--------------
transforms_train.json / transforms_test.json
    Exactly the schema read_dnerf expects:
        {"camera_angle_x": <global fovx>,
         "frames": [{"file_path": ..., "time": ..., "transform_matrix": 4x4}]}
    `transform_matrix` is emitted in the Blender convention the reader assumes
    (it applies `c2w[:3, 1:3] *= -1` itself to reach COLMAP/OpenCV), so we flip
    the Y/Z basis columns of the InFlux camera-to-world matrix here.

intrinsics_per_frame.json
    Per-frame fx, fy, cx, cy and the full 3x3 K, plus LFL / LTO / CFL.
    read_dnerf ignores this file today; it exists so that supporting dynamic
    focal length later is a ~6-line change in the reader (see NOTES below)
    instead of a re-conversion.

Each frame entry additionally carries fl_x / fl_y / cx / cy. The current reader
ignores unknown keys, so these are forward-compatible extras.

NOTES -- what a dynamic-K reader needs (NOT applied, code left untouched)
------------------------------------------------------------------------
read_dnerf uses a single global `camera_angle_x` for every frame. To honour
per-frame intrinsics, the reader would need, per frame:
    fovx_i = 2 * atan((W / 2) / fl_x_i)
    fovy_i = 2 * atan((H / 2) / fl_y_i)
and asymmetric cx/cy would additionally require building the projection matrix
from fl_x/fl_y/cx/cy instead of from a symmetric FoV. Those two numbers are
already written per frame below.

Usage
-----
    python influx_synth_to_dnerf.py --scene-dir <.../indoors/indoors_000000> \
        [--test-every 12] [--dry-run]
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from pathlib import Path

import numpy as np

IMG_EXTS = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff")


def _sorted_images(scene_dir: Path) -> list[Path]:
    img_dir = scene_dir / "Image"
    if not img_dir.is_dir():
        raise FileNotFoundError(f"missing {img_dir}")
    files: list[str] = []
    for ext in IMG_EXTS:
        files.extend(glob.glob(str(img_dir / ext)))
    if not files:
        raise FileNotFoundError(f"no frames in {img_dir}")
    return [Path(p) for p in sorted(files)]


def _sorted_npz(scene_dir: Path) -> list[Path]:
    cv = scene_dir / "camview"
    if not cv.is_dir():
        raise FileNotFoundError(f"missing {cv}")
    return [Path(p) for p in sorted(glob.glob(str(cv / "*.npz")))]


def _float(x) -> float:
    a = np.asarray(x).reshape(-1)
    return float(a[0]) if a.size else float("nan")


def build(scene_dir: Path, test_every: int, fixed_fx: str = "median") -> dict:
    imgs = _sorted_images(scene_dir)
    npzs = _sorted_npz(scene_dir)
    if len(imgs) != len(npzs):
        raise ValueError(f"{scene_dir}: {len(imgs)} images vs {len(npzs)} npz")
    n = len(imgs)

    # resolution comes from the camview HW field, so no image library is needed
    with np.load(npzs[0], allow_pickle=True) as z:
        hw = np.asarray(z["HW"]).reshape(-1)
    H, W = int(hw[0]), int(hw[1])

    per_frame = []
    for i in range(n):
        with np.load(npzs[i], allow_pickle=True) as z:
            K = np.asarray(z["K"], dtype=np.float64)
            T = np.asarray(z["T"], dtype=np.float64)
            lfl = _float(z["LFL"]) if "LFL" in z else float("nan")
            lto = _float(z["focus_distance"]) if "focus_distance" in z else float("nan")
            cfl = _float(z["CFL"]) if "CFL" in z else float("nan")

        # InFlux Synth T is camera->world with +X right, +Y down, +Z forward.
        # read_dnerf assumes a Blender-style c2w and then flips its Y/Z basis
        # columns, so pre-flip here; diag(1,-1,-1) is its own inverse.
        M = T.copy()
        M[:3, 1:3] *= -1.0

        per_frame.append(
            dict(
                idx=i,
                file_path=os.path.relpath(imgs[i], scene_dir),
                time=i / max(n - 1, 1),
                transform_matrix=M.tolist(),
                K=K.tolist(),
                fx=float(K[0, 0]),
                fy=float(K[1, 1]),
                cx=float(K[0, 2]),
                cy=float(K[1, 2]),
                LFL=lfl,
                LTO=lto,
                CFL=cfl,
            )
        )

    # global fovx for the fixed-intrinsics variant (A). The median is the default
    # because the first frame can sit at either extreme of the zoom range, which
    # would bias the baseline in one direction.
    fxs_all = sorted(f["fx"] for f in per_frame)
    if fixed_fx == "first":
        fx0 = per_frame[0]["fx"]
    else:
        fx0 = fxs_all[len(fxs_all) // 2]
    fovx0 = 2.0 * math.atan((W / 2.0) / fx0)

    test_idx = set(range(0, n, max(test_every, 1)))

    def frames_for(is_test: bool) -> list[dict]:
        out = []
        for f in per_frame:
            if (f["idx"] in test_idx) != is_test:
                continue
            out.append(
                {
                    "file_path": f["file_path"],
                    "time": f["time"],
                    "transform_matrix": f["transform_matrix"],
                    # forward-compatible extras (ignored by the current reader)
                    "fl_x": f["fx"],
                    "fl_y": f["fy"],
                    "cx": f["cx"],
                    "cy": f["cy"],
                }
            )
        return out

    return dict(
        n=n,
        W=W,
        H=H,
        fovx0=fovx0,
        per_frame=per_frame,
        train=frames_for(False),
        test=frames_for(True),
        testsplit=sorted(test_idx),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-dir", required=True)
    ap.add_argument("--test-every", type=int, default=12,
                    help="hold out every k-th frame for testing (default 12 -> 20 of 240)")
    ap.add_argument("--fixed-fx", choices=["first", "median"], default="median",
                    help="focal length used by the fixed-intrinsics (A) variant")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    scene_dir = Path(args.scene_dir).resolve()
    info = build(scene_dir, args.test_every, args.fixed_fx)

    hdr = {
        "camera_angle_x": info["fovx0"],
        "w": info["W"],
        "h": info["H"],
        "_comment": "fixed-intrinsics variant (frame-0 fx); see intrinsics_per_frame.json",
    }
    train = dict(hdr, frames=info["train"])
    test = dict(hdr, frames=info["test"])
    intr = {
        "note": "per-frame intrinsics; K built from CFL, images undistorted",
        "w": info["W"],
        "h": info["H"],
        "frames": {
            os.path.basename(f["file_path"]): {
                "fx": f["fx"], "fy": f["fy"], "cx": f["cx"], "cy": f["cy"],
                "K": f["K"], "LFL_mm": f["LFL"], "LTO_m": f["LTO"], "CFL_mm": f["CFL"],
            }
            for f in info["per_frame"]
        },
    }

    fxs = [f["fx"] for f in info["per_frame"]]
    summary = dict(
        scene=str(scene_dir),
        frames=info["n"], resolution=[info["W"], info["H"]],
        test_frames=len(info["test"]), train_frames=len(info["train"]),
        fx_min=min(fxs), fx_max=max(fxs),
        fx_rel_range=(max(fxs) - min(fxs)) / (0.5 * (max(fxs) + min(fxs))),
        fovx0_deg=math.degrees(info["fovx0"]),
    )
    print(json.dumps(summary, indent=2))

    if args.dry_run:
        print("[dry-run] nothing written")
        return

    for name, payload in (
        ("transforms_train.json", train),
        ("transforms_test.json", test),
        ("intrinsics_per_frame.json", intr),
    ):
        with open(scene_dir / name, "w") as f:
            json.dump(payload, f)
    print(f"wrote transforms_train.json / transforms_test.json / intrinsics_per_frame.json")


if __name__ == "__main__":
    main()

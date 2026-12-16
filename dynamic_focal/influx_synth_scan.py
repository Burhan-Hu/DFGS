"""Stage 0: scan every InFlux++ Synth `camview.tar.gz` and characterise its
dynamic-focal-length / dynamic-focus trajectory.

Reads the .npz members straight out of the tar (no extraction to disk), so the
whole 1,841-scene sweep costs only the ~0.1 GiB of archives.

Produces `scene_stats.csv` with one row per scene:
    partition, scene, n_frames,
    lfl_min, lfl_max, lfl_range        (mm, lens focal length  -> zoom)
    lto_min, lto_max, lto_range        (m,  lens-to-object    -> focus)
    cfl_min, cfl_max, cfl_rel_range    (mm, camera focal length, includes breathing)
    fx_min,  fx_max,  fx_rel_range     (px, from K)
    cx_range, cy_range                 (px)
    w, h

Usage:
    python influx_synth_scan.py --meta-root <dir> --out scene_stats.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import tarfile
from pathlib import Path

import numpy as np


def _npz_from_bytes(b: bytes) -> dict:
    with np.load(io.BytesIO(b), allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def _as_float(v) -> float:
    a = np.asarray(v).reshape(-1)
    return float(a[0]) if a.size else float("nan")


def scan_scene(tar_path: Path) -> dict:
    lfl, lto, fx, fy, cx, cy, cfl = [], [], [], [], [], [], []
    w = h = 0
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile() or not m.name.endswith(".npz"):
                continue
            f = tf.extractfile(m)
            if f is None:
                continue
            d = _npz_from_bytes(f.read())
            K = np.asarray(d["K"], dtype=np.float64)
            fx.append(float(K[0, 0]))
            fy.append(float(K[1, 1]))
            cx.append(float(K[0, 2]))
            cy.append(float(K[1, 2]))
            lfl.append(_as_float(d["LFL"]))
            lto.append(_as_float(d["focus_distance"]))
            cfl.append(_as_float(d["CFL"]))
            if "HW" in d:
                hw = np.asarray(d["HW"]).reshape(-1)
                if hw.size >= 2:
                    h, w = int(hw[0]), int(hw[1])

    def rng(v):
        v = np.asarray(v, dtype=np.float64)
        v = v[np.isfinite(v)]
        if v.size == 0:
            return (np.nan, np.nan, np.nan)
        return (float(v.min()), float(v.max()), float(v.max() - v.min()))

    lfl_min, lfl_max, lfl_r = rng(lfl)
    lto_min, lto_max, lto_r = rng(lto)
    cfl_min, cfl_max, cfl_r = rng(cfl)
    fx_min, fx_max, fx_r = rng(fx)
    _, _, cx_r = rng(cx)
    _, _, cy_r = rng(cy)
    cfl_mid = 0.5 * (cfl_min + cfl_max) if np.isfinite(cfl_min + cfl_max) else np.nan
    fx_mid = 0.5 * (fx_min + fx_max) if np.isfinite(fx_min + fx_max) else np.nan

    return dict(
        n_frames=len(fx),
        lfl_min=lfl_min, lfl_max=lfl_max, lfl_range=lfl_r,
        lto_min=lto_min, lto_max=lto_max, lto_range=lto_r,
        cfl_min=cfl_min, cfl_max=cfl_max,
        cfl_rel_range=(cfl_r / cfl_mid) if cfl_mid and np.isfinite(cfl_mid) else np.nan,
        fx_min=fx_min, fx_max=fx_max,
        fx_rel_range=(fx_r / fx_mid) if fx_mid and np.isfinite(fx_mid) else np.nan,
        cx_range=cx_r, cy_range=cy_r, w=w, h=h,
    )


FIELDS = [
    "partition", "scene", "n_frames",
    "lfl_min", "lfl_max", "lfl_range",
    "lto_min", "lto_max", "lto_range",
    "cfl_min", "cfl_max", "cfl_rel_range",
    "fx_min", "fx_max", "fx_rel_range",
    "cx_range", "cy_range", "w", "h",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-root", required=True)
    ap.add_argument("--out", default="scene_stats.csv")
    args = ap.parse_args()

    root = Path(args.meta_root)
    tars = sorted(root.rglob("camview.tar.gz"))
    print(f"found {len(tars)} camview.tar.gz under {root}", flush=True)

    rows = []
    for i, t in enumerate(tars, 1):
        rel = t.relative_to(root)
        partition, scene = rel.parts[0], rel.parts[1]
        try:
            st = scan_scene(t)
        except Exception as exc:  # keep going, record the failure
            print(f"[warn] {partition}/{scene}: {exc}", flush=True)
            st = dict(n_frames=0)
        rows.append(dict(partition=partition, scene=scene, **{
            k: st.get(k, float("nan")) for k in FIELDS if k not in ("partition", "scene")
        }))
        if i % 200 == 0:
            print(f"  {i}/{len(tars)}", flush=True)

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    print(f"wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()

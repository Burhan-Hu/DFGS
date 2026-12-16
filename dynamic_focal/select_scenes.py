"""Stage 1: stratified selection of scenes from `scene_stats.csv`.

We want a subset that covers the *task axes* rather than a random sample:

    axis A  dynamic focal length   -> fx_rel_range   (zoom range, includes lens breathing)
    axis B  dynamic focus          -> lto_rel_range  (focus-distance excursion)

For every partition we split scenes into a 2x2 grid (high/low zoom x high/low
focus, split at the per-partition median) and pick the most extreme scenes in
each cell. Partitions are balanced so the subset keeps both indoor and nature
scenes and both annotation levels (`_full` has Depth/DepthSharp).

Output: selected_scenes.csv (partition, scene, cell, fx_rel_range, lto_rel_range)
        plus a plain list for the downloader.

Usage:
    python select_scenes.py --stats scene_stats.csv --per-partition 6 --out selected
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict


def f(r, k, default=float("nan")) -> float:
    try:
        v = float(r[k])
        return v if v == v else default
    except (KeyError, TypeError, ValueError):
        return default


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default="scene_stats.csv")
    ap.add_argument("--per-partition", type=int, default=6)
    ap.add_argument("--out", default="selected")
    args = ap.parse_args()

    rows = [r for r in csv.DictReader(open(args.stats)) if f(r, "n_frames") == 240]
    if not rows:
        raise SystemExit("no usable rows (expected 240 frames per scene)")

    by_part = defaultdict(list)
    for r in rows:
        by_part[r["partition"]].append(r)

    chosen = []
    for part, rs in sorted(by_part.items()):
        fx = sorted(f(r, "fx_rel_range") for r in rs)
        lto = sorted(f(r, "lto_rel_range") for r in rs)
        fx_med = fx[len(fx) // 2]
        lto_med = lto[len(lto) // 2]
        print(f"\n[{part}] n={len(rs)}  fx_rel median={fx_med:.3f}  "
              f"lto_rel median={lto_med:.3f}")

        cells = defaultdict(list)
        for r in rs:
            z = "hi" if f(r, "fx_rel_range") >= fx_med else "lo"
            fo = "hi" if f(r, "lto_rel_range") >= lto_med else "lo"
            cells[(z, fo)].append(r)

        # round-robin over the four cells so every axis combination is present,
        # taking the most extreme (largest fx_rel + lto_rel) first
        for k in range(len(cells)):
            cells[k].sort(key=lambda r: -(f(r, "fx_rel_range") + f(r, "lto_rel_range")))
        order = list(cells.keys())
        ptr = {k: 0 for k in order}
        taken = 0
        while taken < args.per_partition:
            progressed = False
            for k in order:
                if taken >= args.per_partition:
                    break
                if ptr[k] < len(cells[k]):
                    r = cells[k][ptr[k]]
                    ptr[k] += 1
                    chosen.append(
                        dict(partition=part, scene=r["scene"],
                             cell=f"{k[0]}_zoom/{k[1]}_focus",
                             fx_rel_range=f(r, "fx_rel_range"),
                             lto_rel_range=f(r, "lto_rel_range"),
                             fx_min=f(r, "fx_min"), fx_max=f(r, "fx_max"),
                             lto_min=f(r, "lto_min"), lto_max=f(r, "lto_max"))
                    )
                    taken += 1
                    progressed = True
            if not progressed:
                break
        print(f"  selected {taken}: {[c['scene'] for c in chosen[-taken:]]}")

    cols = ["partition", "scene", "cell", "fx_rel_range", "lto_rel_range",
            "fx_min", "fx_max", "lto_min", "lto_max"]
    with open(f"{args.out}_scenes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for c in chosen:
            w.writerow({k: c[k] for k in cols})
    with open(f"{args.out}_scenes.txt", "w") as fh:
        for c in chosen:
            fh.write(f"{c['partition']}/{c['scene']}\n")

    print(f"\ntotal scenes: {len(chosen)}")
    est_gib = len(chosen) * 318 / 1024
    print(f"estimated Image.tar.gz volume: {est_gib:.2f} GiB")
    print(f"wrote {args.out}_scenes.csv / {args.out}_scenes.txt")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Round-2 scene download: ~10 GiB of large-zoom-range InFlux++ Synth scenes.

Selection: rank each partition's not-yet-downloaded scenes by fx_rel_range
(large zoom amplitude) descending, take a stratified batch (default 30 scenes
~ 9.5 GiB). Per scene, atomic flow:
  hf_hub_download Image.tar.gz -> extract -> delete archive
  -> camview.tar.gz from the local stage-1 metadata sweep -> extract
  -> influx_synth_to_dnerf.py (writes transforms_{train,test}.json in place)
  -> marker file .ready.

Resumable: re-running skips scenes whose .ready marker exists.

Usage: python download_batch.py --n 30 [--log download_round2.log]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

HERE = Path(__file__).resolve().parent
SYNTH = HERE / "synth"
META = HERE / "synth_meta"
STATS = HERE / "scene_stats.csv"
REPO = "princeton-vl/InFlux-Synth"
PY = sys.executable

QUOTA = {"indoors": 10, "indoors_full": 8, "nature": 8, "nature_full": 4}


def log(msg, fh):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


def have(scene, part):
    d = SYNTH / part / scene
    return (d / ".ready").is_file()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()
    logf = open(HERE / "download_round2.log", "a")

    rows = []
    with open(STATS) as fh:
        header = fh.readline().rstrip().split(",")
        ix = {k: i for i, k in enumerate(header)}
        for line in fh:
            c = line.rstrip().split(",")
            rows.append((c[ix["partition"]], c[ix["scene"]],
                         float(c[ix["fx_rel_range"]])))
    picked = []
    for part, quota in QUOTA.items():
        cand = sorted((r for r in rows if r[0] == part
                       and not have(r[1], part)),
                      key=lambda r: -r[2])
        picked += [(p, s, v) for p, s, v in cand[:quota]]
    log(f"selected {len(picked)} scenes: "
        + "; ".join(f"{p}/{s}(fxr={v:.2f})" for p, s, v in picked), logf)

    from huggingface_hub import hf_hub_download
    tmp = HERE / "download_tmp"
    tmp.mkdir(exist_ok=True)
    ok = fail = 0
    for i, (part, scene, v) in enumerate(picked):
        dst = SYNTH / part / scene
        dst.mkdir(parents=True, exist_ok=True)
        if (dst / ".ready").is_file():
            ok += 1
            continue
        t0 = time.time()
        try:
            arc = hf_hub_download(
                REPO, f"{part}/{scene}/Image.tar.gz", repo_type="dataset",
                local_dir=str(tmp))
            with tarfile.open(arc, "r:gz") as tf:
                tf.extractall(dst)
            os.remove(arc)
            n_img = len(list((dst / "Image").glob("*.png")))
            cv = META / part / scene / "camview.tar.gz"
            if not cv.is_file():
                raise FileNotFoundError(f"metadata missing: {cv}")
            shutil.copy2(cv, dst / "camview.tar.gz")
            with tarfile.open(dst / "camview.tar.gz", "r:gz") as tf:
                tf.extractall(dst)
            (dst / "camview.tar.gz").unlink()
            subprocess.run([PY, str(HERE / "influx_synth_to_dnerf.py"),
                            "--scene-dir", str(dst), "--test-every", "12"],
                           check=True, capture_output=True)
            if not (dst / "transforms_train.json").is_file():
                raise RuntimeError("converter produced no transforms_train.json")
            (dst / ".ready").write_text("ok")
            dt = time.time() - t0
            log(f"[{i+1}/{len(picked)}] {part}/{scene}: {n_img} frames "
                f"in {dt:.0f}s", logf)
            ok += 1
        except Exception as exc:
            log(f"[{i+1}/{len(picked)}] {part}/{scene}: FAILED {exc!r}",
                logf)
            fail += 1
    log(f"done: {ok} ok, {fail} failed", logf)
    logf.close()


if __name__ == "__main__":
    main()

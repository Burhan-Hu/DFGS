# dynamic_focal — per-frame focal estimation for zoom videos

Estimates a per-frame focal-length curve from a video with optical zoom,
without ground-truth intrinsics (a first-frame focal anchor is enough), and
writes per-frame intrinsics for 7DGS training.

Reference experiments were run on the **InFlux++ Synth** split
(HuggingFace: `idiap/InFlux`, scenes like `indoors_000070`,
`indoors_000523`; 240 frames @ 1280x720, dynamic focal length and dynamic
focus distance). The code only assumes a D-NeRF-format scene directory, so any
video converted to that layout works.

## Layout

```
influx_synth_to_dnerf.py   Stage 0: raw InFlux++ scene -> D-NeRF format scene
                           (writes transforms_{train,test}.json; GT fl_x/fl_y
                           when available, train/test split via --test-every)

vggt_coarse_focal.py       Stage 1a: VGGT window inference -> coarse per-frame
vggt_poses.py              Stage 1b: VGGT window inference -> per-frame poses
                           (window-local, aligned to a global gauge)
experiment_r_vggt_pins.py  Stage 1c: LoFTR matches + VGGT poses -> match cache
experiment_s2_window_ba.py Stage 1d: sliding-window bundle adjustment (S2) ->
                           per-frame log-focal curve (production estimator)
ba_solver.py /             LM solver (pose-soft-anchored) / full-batch BA
experiment_s_ba.py         (imported by S2 for track building, VO init, residuals)

train_pfnet.py             Stage 2a-alt (PFNet): DGGT-inspired feedforward joint
                           pose+focal predictor on a VGGT-1B base. Gauge-free losses
                           (relative rot/trans + FoV abs/anchored + U-critic).
                           STREAMING + RESUMABLE: per-round scene pool scanned from
                           disk, train_state.pt (fp16 delta) rewritten every eval;
                           --resume continues with a fresh scene batch
                           (--train_exclude keeps VAL scenes for monitoring only).
experiment_pf_export.py    export PFNet focal curves + gauge-free pose errors
                           (chordal-rotation fix; median per-frame merge)
experiment_pf_poses.py     PFNet global bundle -> scenes_pfnet/ (window gauge
                           chaining via align_windows; test cams interpolated)
download_batch.py          stratified round download of large-zoom scenes
                           (fx_rel_range ranked; per-scene .ready markers)
train_w.py                 Stage 2a: pretrain Siamese zoom-pair net (Δlogf) on
                           a pool of converted InFlux++ scenes, with
                           counterfactual augmentations (crop-zoom / rotation
                           homography / depth-splat translation / real pairs)
experiment_w_ttt.py        Stage 2b: test-time TTT (reprojection closure) +
                           --gen mode: predict gap-1/gap-2 log-ratios per frame
experiment_w_hard_eval.py  Stage 2c: pair R@10 / logRMSE + chained single-frame
                           metrics for a checkpoint

feature_focal_trend.py     scene IO (load_scene), robust curve integration
                           (integrate_curve), write_intrinsics() -> 7DGS scene
7dgs --joint_cam            joint per-frame camera refinement (train4d.py):
                           ΔΠ=(δξ,δt,δlogf) residuals, trust region ν‖ΔΠ‖²,
                           focal smoothness, warmup/refreeze schedule, anchor
                           frame pinned. Verdict: photometric grads absorbed by
                           Gaussians (negative; see docs/EXPERIMENT_PFNET.md)
eval_influx.py             per-frame PSNR/SSIM/LPIPS on a trained 7DGS model
report_influx.py           aggregate eval CSVs into a table

docs/                      complete experiment log (Experiments A-W),
                           evaluation protocol, method diagnosis
```

## Requirements

- Python 3.10+, PyTorch (tested 2.4.1 + CUDA 11.8), a CUDA GPU
- `diff_gaussian_rasterization` (depth fork from
  [hustvl/4DGaussians](https://github.com/hustvl/4DGaussians) submodules) — for
  7DGS training/eval only
- [`vggt`](https://github.com/facebookresearch/vggt) (VGGT-1B checkpoint)
- `kornia` (LoFTR), `scipy`, `opencv-python`, `lpips`
- LoFTR indoor weights: the official `loftr_indoor.ckpt` in the torch-hub
  cache, or set `LOFTR_WEIGHTS=/path/to/loftr_indoor.ckpt`

## Pipeline (per scene)

All paths below are examples; `SCENE` is a converted D-NeRF-format scene dir.

```bash
PY=python   # your env python
cd dynamic_focal

# Stage 0 — convert one raw InFlux++ scene (needs the raw scene with frames
# and camview GT; skip on real data, prepare transforms JSONs yourself)
$PY influx_synth_to_dnerf.py --scene-dir <raw_scene> --test-every 12

# Stage 1 — per-frame focal curve
$PY vggt_coarse_focal.py --scene_dir SCENE --output run/vggt_focal_XXX.npz
$PY vggt_poses.py        --scene_dir SCENE --output run/vggt_poses_XXX.npz
$PY experiment_r_vggt_pins.py --scene_dir SCENE \
    --vggt_npz run/vggt_focal_XXX.npz --output run
    # writes run/match_CACHE_XXX.npz
$PY experiment_s2_window_ba.py --scene_dir SCENE \
    --match_cache run/match_CACHE_XXX.npz \
    --vggt_npz run/vggt_focal_XXX.npz \
    --poses_npz run/vggt_poses_XXX.npz \
    --output run --window 40 --stride 20
    # writes run/XXX_s2.npz with key 'logf' (absolute log focal per frame)

# Stage 2 (optional, learned component) — pretrain once on a scene pool,
# then predict pair log-ratios and fuse them into S2 as ratio observations
$PY train_w.py --out experiment_w            # pool: ./synth/<subset>/<scene>
$PY experiment_w_ttt.py --gen experiment_w/ckpt_010000.pt
    # writes experiment_w/w_ttt_{070,523}.npz (example scenes; adapt names)
$PY experiment_w_hard_eval.py experiment_w/ckpt_010000.pt
# fuse (weight 1e6 was selected by sweep; 1e5 inert, 1e7 overshoots):
$PY experiment_s2_window_ba.py ... --ratio_npz experiment_w/w_ttt_XXX.npz \
    --w_ratio 1e6

# Stage 3a — write per-frame intrinsics into a 7DGS scene directory
$PY - <<'PY'
import numpy as np
from pathlib import Path
from feature_focal_trend import load_scene, write_intrinsics
scene = load_scene(Path("SCENE"))
logf = np.load("run/XXX_s2.npz")["logf"]
g = logf - logf[0]                      # anchor at first training frame
write_intrinsics(scene, g, Path("SCENE_est"), anchor_focal=scene.gt_focal[0])
# on real data pass your measured/assumed first-frame focal as anchor_focal
PY

# Stage 3b — train 7DGS with per-frame intrinsics
cd ../7dgs
$PY train4d.py -s ../dynamic_focal/SCENE_est -m output/XXX \
    --iterations 20000 --batch_size 4 --downscale 2 --eval_interval 2000 \
    --use_per_frame_intrinsics

# Stage 3c — evaluate
$PY eval4d.py -s ../dynamic_focal/SCENE_est -m output/XXX \
    --checkpoint gaussians_best.pth
# or per-frame CSV (variant A vs B, metrics definition: docs/EVAL_PROTOCOL.md)
$PY ../dynamic_focal/eval_influx.py --scene_dir ../dynamic_focal/SCENE_est \
    --model_path output/XXX --checkpoint gaussians_best.pth \
    --per_frame_intrinsics --out_csv eval_XXX.csv
```

## Recorded results

See the top-level `README.md` for the results tables and
`docs/EXPERIMENT_W_PLAN.md` / `docs/EXPERIMENT_N_EPIPOLAR_RATIO.md` /
`docs/EXPERIMENT_S_BA.md` for the method records of the current pipeline.

Final learned-model state (Exp W): Siamese encoder (~0.4M) + ~6K-parameter
difference head; best checkpoint at 10k steps of 40k (later steps overfit the
synthetic pool — VAL-REAL R@10 declines from 90% to 83%); 3 rounds of TTT
(nu annealed 0.05 -> 0.02 -> 0.008, anchor reset per round) add ~+0.9pp on the
gap-1 R@10 (81.7% on indoors_000070). The gap to the LoFTR ratio-graph
ceiling (~91%, Exp E) is documented in `docs/EXPERIMENT_EF_NEW_OBSERVATION_CHANNELS.md`.

Known failure modes (see `docs/METHOD_DIAGNOSIS.md`): fast zoom transitions
coincident with defocus blur (e.g. frame ~106 of indoors_000070) collapse
feature matching and produce focal spikes; the remaining PSNR gap to the
GT-pose method (Exp N) is due to fast-varying error components, not magnitude.

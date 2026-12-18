# DFGS — Dynamic-Focal Gaussian Splatting

Research codebase for dynamic-scene reconstruction with **unknown, time-varying
camera intrinsics** (zoom / focus videos). It contains two parts:

1. **`7dgs/`** — an **unofficial reproduction** of
   *7DGS: Unified Spatial-Temporal-Angular Gaussian Splatting* (ICCV 2025),
   official project page: <https://gaozhongpai.github.io/7dgs/>
   (paper: [arXiv:2503.07946](https://arxiv.org/abs/2503.07946)).
   Built on top of the official 4DGS implementation
   ([fudan-zvg/4d-gaussian-splatting](https://github.com/fudan-zvg/4d-gaussian-splatting)),
   with the 7DGS-specific components added: directional dimension with
   position-view correlation (Σ_pd), directional opacity modulation f_dir,
   the 7D spatio-temporal split criterion, and AGR.
   See [`7dgs/README.md`](7dgs/README.md) for the D-NeRF reproduction results
   and [`7dgs/NOTES.md`](7dgs/NOTES.md) for the full implementation findings.

2. **`dynamic_focal/`** — the research pipeline that estimates a **per-frame
   focal-length curve from a zooming video without ground-truth intrinsics**
   (only a first-frame focal anchor) and feeds it into 7DGS training.
   Developed and evaluated on the
   [InFlux++](https://huggingface.co/datasets/idiap/InFlux) benchmark
   (synthetic split: 240 frames @ 1280x720 per scene, dynamic focal length
   **and** dynamic focus distance).
   Two generations of estimators:
   - **Geometric + learned-ratio fusion (Exp W/W-CC)**: VGGT priors → LoFTR
     match cache → sliding-window BA (S2), with a pretrained zoom-pair model
     (Siamese Δlogf net + critic/corrector heads, Exp W-CC) fused as
     confidence-weighted ratio observations.
   - **PFNet (DGGT-inspired feedforward)**: VGGT-1B fine-tuned in-domain to
     predict per-frame [rotation, translation, log-focal, uncertainty] in one
     forward pass, with gauge-free losses and a streaming, resumable
     scene-pool trainer (`train_pfnet.py`). Current verdict (see
     `dynamic_focal/docs/EXPERIMENT_PFNET.md`): rotation/focal match or beat
     the geometric pipeline, translation stays weak -> the planned
     architecture is a **division of labor**: PFNet (rotation+focal) +
     bundle adjustment (translation).
   - **Joint-GS camera refinement (方案二)**: `7dgs/train4d.py --joint_cam`
     trains per-frame pose+focal residuals inside 7DGS with a trust region.
     Verdict: negative as configured — Gaussians absorb camera error
     (dolly-zoom ambiguity), photometric gradients for cameras are ~zero.
   See [`dynamic_focal/README.md`](dynamic_focal/README.md) for the pipeline
   and [`dynamic_focal/docs/`](dynamic_focal/docs/) for the complete
   experiment log (Experiments A–W + PFNet).

## The problem this repo attacks

Standard dynamic Gaussian Splatting assumes constant intrinsics. On a video
with optical zoom, training with a single fixed focal length collapses
(PSNR 22–25 dB on InFlux++ scenes where the GT-intrinsics oracle reaches
34–36 dB). This repo provides a full pipeline to recover the focal curve and
train with per-frame intrinsics:

```
zoom video (no GT intrinsics, first-frame focal anchor)
  │
  ├─ Stage 0  convert to D-NeRF format          (dynamic_focal/influx_synth_to_dnerf.py)
  ├─ Stage 1  per-frame focal curve estimation  (VGGT priors → LoFTR match cache
  │                                            → sliding-window bundle adjustment, S2)
  ├─ Stage 2  learned zoom-pair model (Exp W)   (pretrain Siamese Δlogf net on InFlux++
  │                                            Synth, test-time TTT, fuse into S2)
  └─ Stage 3  write per-frame intrinsics → train 7DGS (--use_per_frame_intrinsics)
              → evaluate (PSNR/SSIM/LPIPS + focal-curve error)
```

## Recorded results (InFlux++ Synth)

Focal-curve median error (anchored protocol: first-frame GT focal as anchor;
lower is better). Full protocol: [`dynamic_focal/docs/EVAL_PROTOCOL.md`](dynamic_focal/docs/EVAL_PROTOCOL.md).

| Scene | VGGT raw | Exp N (GT poses, chain) | S2 sliding-window BA | W fused (S2 + learned) |
|---|---|---|---|---|
| indoors_000070 | 15.6% | 10.9% | **9.87%** | **9.11%** |
| indoors_000523 | 6.0%  | 9.5%  | **8.34%** | **6.73%** |

7DGS reconstruction quality (test split, 20 held-out frames @ 640x360; PSNR in dB):

| Variant | 070 | 523 |
|---|---|---|
| A: fixed median intrinsics (baseline) | 22.41 | 25.17 |
| Exp N: per-frame intrinsics from GT poses + epipolar ratio chain | 29.27 | 31.19 |
| S2: per-frame intrinsics from sliding-window BA | 25.25 | 26.29 |
| W: S2 fused with learned zoom-pair model | 25.13 | 25.33 |
| B: per-frame GT intrinsics (oracle, not a fair comparison) | 34.49 | 36.48 |

Key diagnosis (see `dynamic_focal/docs/METHOD_DIAGNOSIS.md`): the PSNR gap
between N and S2/W at similar focal-error magnitude comes from the **temporal
structure** of the error — N's error is ~90% slow-varying offset (absorbable by
the 4D deformation), while S2/W retain ~7% fast-varying components and sharp
jumps that directly damage novel-view rendering.

## Disclaimer

This is **unofficial** reproduction and research code, not affiliated with the
7DGS or InFlux++ authors. The 7DGS reproduction is derived from the 4DGS
codebase; please cite the original papers (bibtex in `7dgs/README.md`).

## Citation

```bibtex
@inproceedings{gao20257dgs,
  title     = {7DGS: Unified Spatial-Temporal-Angular Gaussian Splatting},
  author    = {Gao, Zhongpai and Planche, Benjamin and Zheng, Meng and
               Choudhuri, Anwesa and Chen, Terrence and Wu, Ziyan},
  booktitle = {ICCV},
  year      = {2025}
}
```

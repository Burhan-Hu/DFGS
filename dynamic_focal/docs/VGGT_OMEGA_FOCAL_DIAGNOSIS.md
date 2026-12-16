# VGGT-Ω focal / 7DGS diagnosis

Date: 2026-12-13

## Question

Does the poor 7DGS result come from a bug in the VGGT-Ω integration, or from the predicted focal values themselves?

## Integration audit

The following chain was checked directly:

1. `vggt_omega_focals.py` decodes the official 9D pose encoding with `encoding_to_camera`.
2. The decoder returns intrinsics in the resized image coordinate system.
3. The script converts `fx` and `fy` back to original-resolution pixels with
   `fx_orig = fx_resized * W_orig / W_resized` and the analogous `fy` formula.
4. The scene focal is `(fx_orig + fy_orig) / 2`.
5. Overlapping-window predictions are averaged.
6. `vggt_intrinsics.py` writes the resulting value unchanged to both `fl_x` and `fl_y`.
7. `7dgs/dataset.py` converts each frame's full-resolution `fl_x` to FOV with
   `2 atan((W/2) / fl_x)` and passes it to the rasterizer.

The JSON values were compared numerically with the NPZ values: maximum difference is exactly 0 for both scenes and both splits. No stale file, split-order mismatch, resolution-scaling error, or accidental GT substitution was found.

## Focal-error audit

All numbers below use GT only for evaluation.

| Scene | Split | Median error | Mean error | P90 error | Max error | R@10% | R@20% |
|---|---|---:|---:|---:|---:|---:|---:|
| 070 | train | 16.33% | 19.40% | 33.83% | 76.12% | 26.4% | 61.8% |
| 070 | test | 20.24% | 19.43% | 34.93% | 42.18% | 25.0% | 50.0% |
| 523 | train | 6.63% | 9.99% | 18.29% | 61.54% | 62.3% | 93.6% |
| 523 | test | 7.76% | 9.74% | 13.09% | 60.58% | 70.0% | 95.0% |

The temporal shape is good but not exact:

| Scene | Split | Log-focal correlation | Centered log-shape RMSE | Adjacent log-difference RMSE |
|---|---|---:|---:|---:|
| 070 | train | 0.9312 | 0.2653 | 0.0820 |
| 070 | test | 0.9945 | 0.1082 | 0.1034 |
| 523 | train | 0.9788 | 0.1310 | 0.0267 |
| 523 | test | 0.9842 | 0.1028 | 0.1429 |

The largest failures are localized:

- 070 frames 203-206: predictions about 824-932 px versus GT about 2549-3449 px (64-76% underestimation).
- 070 frames 218-219: predictions about 593-604 px versus GT about 357-371 px (about 63-66% overestimation).
- 523 frames 216-219: predictions about 787-921 px versus GT about 487-625 px (47-62% overestimation).
- 523 test frame 234: prediction 597.5 px versus GT 372.1 px (60.6% overestimation).

These are not a single global scale offset. They are short contiguous intervals where the predicted focal curve has the wrong local amplitude or offset.

## Why smoothing alone is not the answer

Median filtering and local polynomial smoothing were tested as diagnostics. They do not consistently improve the result, especially on the 20-frame test split where focal changes rapidly. Larger smoothing windows blur real zoom motion.

An oracle diagnostic shows how much error is attributable to slowly varying scale:

| Scene | Split | Direct median | Oracle global-scale median | Oracle 10-frame-block-scale median |
|---|---|---:|---:|---:|
| 070 | train | 16.33% | 11.76% | 1.68% |
| 070 | test | 20.24% | 5.54% | 5.25% |
| 523 | train | 6.63% | 5.53% | 1.10% |
| 523 | test | 7.76% | 4.01% | 1.73% |

The block-scale rows are oracle upper-bound diagnostics, not deployable estimates: they use GT to choose each block's scale. They show that VGGT's within-block relative focal shape is often accurate, while the block-to-block absolute scale can drift. A deployable method therefore needs an independent absolute anchor or a cross-window consistency constraint; simple smoothing cannot supply it.

## Relation to 7DGS

The current 7DGS runs freeze these focal values. They do not optimize or correct them during training. Consequently, any local focal error is imposed on every rendered view of that frame.

At the latest inspection:

- 070: 8K PSNR 18.23, versus Feature 8K PSNR 23.88.
- 523: 6K PSNR 11.12, but this is an opacity-reset-affected evaluation and must not be compared directly.

The 070 gap is already too large to dismiss as early training noise. The most likely cause is the combination of absolute-scale drift and localized focal outliers, not a broken integration.

## Recommended next experiment

Do not launch another direct-raw-VGGT run. First construct a temporally consistent VGGT variant:

1. Keep VGGT's relative focal shape within each inference window.
2. Estimate a smooth window-level scale from overlapping-window agreement and/or an independent first-frame focal anchor.
3. Detect localized outliers using only prediction consistency and temporal smoothness, not GT.
4. Re-run the same 20K 7DGS protocol.

This tests whether the useful VGGT signal is its relative temporal shape rather than its raw absolute per-frame focal.

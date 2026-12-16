# Experiment M: LoFTR dense learned matcher for relative focal ratio

Date: 2026-12-15
Status: pre-registered before any M real-scene run

## Purpose and isolation

Test whether a dense learned matcher can repair the frame-graph fragmentation that
limits the production SIFT feature pipeline. This experiment does **not** modify
`feature_focal_trend.py`, does not train 7DGS, and does not use GT focal in matching,
filtering, frame-pair selection, thresholding, or parameter selection. GT is read
only after an estimated curve has been written, for final scoring.

The production model remains `log f_t = log f_0 + g_t`, `g_0 = 0`. The first training
frame is the relative-focal gauge. Deployment still requires an explicit absolute
anchor from SfM metric scale, EXIF, or user input; LoFTR does not estimate that anchor.

## Fixed implementation

- Matcher: Kornia 0.8.2 `LoFTR`, official `indoor` checkpoint.
- Checkpoint: `/home/visjiao/.cache/torch/hub/checkpoints/loftr_indoor.ckpt`
- Checkpoint bytes: 46,336,731
- Checkpoint SHA-256: `d73c54720370ba0690cd477e38404a626e881292cc0be09a6801da0cc6f53198`
- Strict state-dict load: all keys matched; 11,561,456 parameters.
- Configuration: deep copy of Kornia `default_cfg`, with
  `coarse.temp_bug_fix=False` for the official `indoor` checkpoint. This matches
  Kornia's own `LoFTR(pretrained="indoor")` behavior; `temp_bug_fix=True` belongs
  to the separate `indoor_new` checkpoint.
- Input: original-resolution grayscale `uint8`, converted to float32 and divided
  by 255.0; no CLAHE, sharpening, resizing, cropping, or GT-dependent preprocessing.
- Device: CUDA, inference mode, eval mode.
- Output coordinates: LoFTR fine keypoints in original-image pixel coordinates.
- Dense-match handling: use all returned matches. Confidence is clipped to
  `[0.01, 1.0]` and passed to the production robust fitter as its residual weight.
  No spatial thinning and no additional confidence cutoff in M1.
- Pair fitter: production `fit_pair_zoom`, including its RANSAC initialization,
  `soft_l1` loss, scale bounds, inlier/ratio/error/coverage acceptance tests, and
  known-pose rotation compensation.
- Graph integration: production `integrate_curve`, curvature `0.03`, first-frame
  gauge, three robust reweighting passes. Disconnected graphs are reported, not
  silently treated as connected.

## Pair protocols

Two pre-registered protocols avoid sampling bias:

1. **K1 frozen historical pairs:** reuse the exact attempted pair list recorded by
   the corresponding production/K experiment, including failed attempts. This
   measures matcher replacement on identical inputs.
2. **K2 production gap schedule:** adjacent-first gaps
   `(1,2,3,4,6,8,12,16,24,32)`, `max_pairs=1200`; larger gaps are attempted only
   when they connect different current components, exactly as in production.

Both protocols report attempted and accepted adjacent edges separately. K1 is the
primary acceptance protocol because its pair set is fixed independently of M.

## Synthetic controls (must pass before real scenes)

Use fixed random seeds and image-only generated controls. Every positive control
must produce matches and an accepted fit; every negative control must be rejected.

1. Pure zoom: exact centered scale, known ratio.
2. Zoom + translation: exact centered scale plus known translation.
3. Zoom + rotation: exact centered scale plus known image-plane rotation. The
   control supplies the known rotation to the production fitter, exactly as real
   scenes supply known-pose rotation compensation; without that compensation the
   production zoom-only model correctly rejects a rotated pair.
4. Non-3D / repeated texture: a non-rigid or repeated-pattern image pair for which
   a single global zoom is not geometrically valid; require rejection.
5. Unrelated images: independent random textures; require rejection.
6. Shuffled-output negative control: shuffle target coordinates of a valid match
   set; require rejection.
7. Local-outlier negative control: inject a spatially localized false correspondence
   set into a valid match set; require rejection or no material ratio corruption.

Positive-control acceptance requires the production fitter to accept the pair and
the absolute log-ratio error to be at most `0.01` (about 1%). Negative controls must
not yield an accepted production fit. Controls use no real-scene GT.

## Real-scene success criteria (fixed before running 070/523)

For each scene, all of the following must hold in K1:

- accepted adjacent edges: at least **210** for 070 and **219** for 523;
- graph components: at most **5**;
- 070 anchored median focal error: at most **10%**;
- 070 anchored R@10: at least **60%**;
- 523 anchored median focal error: at most **3%**;
- 523 anchored R@10: at least **75%**.

K2 is reported as a secondary production-schedule result. It does not replace a
failed K1 criterion. No threshold, pair set, preprocessing, or model choice may be
changed after seeing real-scene GT to rescue a failed criterion. A failed run may
inspire a separately versioned follow-up, not an unrecorded M1 retry.

## Reporting

Report attempted/accepted pairs, accepted adjacent edges, components, largest
component, isolated frames, cycle rank, match counts, confidence summaries, pair
log-ratio errors, anchored median error, R@10, shape RMSE/correlation, and the
shape/offset decomposition. Also report matches that bridge components of the
original production SIFT graph. Preserve raw per-pair records and estimated curves.

Only if the pre-registered criteria pass, perform the A/B-style GT-pair-ratio and
GT-component-offset oracle decomposition. If M1 fails, diagnose match yield,
acceptance, connectivity, ratio noise, and component offset without tuning on GT.

## Pre-real-scene control correction (2026-12-15)

The first M control run used `coarse.temp_bug_fix=True` with the official `indoor`
checkpoint. That combination is inconsistent with Kornia's own constructor:
`temp_bug_fix` is enabled automatically only for `indoor_new`. Before any real
scene was run, a fixed-seed A/B diagnostic compared both positional-encoding
modes on the unchanged random-texture control:

| Control | `temp_bug_fix=True` | `temp_bug_fix=False` |
|---|---:|---:|
| Identity matches | 2,748 | 3,061 |
| Identity ratio | 1.0000665 | 1.0011306 |
| Zoom 1.12 matches | 1,067 | 2,401 |
| Zoom 1.12 ratio | 1.0103336 | 1.1195235 |
| Zoom 1.12 absolute log error | 0.1030481 | 0.0004255 |
| Zoom 0.91 ratio | 0.9596552 | 0.9124447 |
| Zoom 0.91 absolute log error | 0.0531295 | 0.0026829 |

The same correction also fixed the structured-shape diagnostic (zoom 1.12 log
error `0.0523337 -> 0.0017076`). Exact synthetic correspondences through the
production fitter had already recovered `1.12` to floating-point precision, so
the transform and fitter were not the source of the bias. The control images,
seeds, matcher weights, thresholds, and success criteria are unchanged. The
original failed `synthetic.json` is retained as evidence of the invalid
configuration; the corrected run is written separately.

A second pre-real-scene control audit found that the zoom+rotation case was
initially evaluated without the known rotation compensation that the production
model uses on real scenes. With the exact 4-degree rotation supplied, the
unchanged LoFTR matches yield ratio `1.0700351` (absolute log error `0.0000327`),
2,491/2,501 inliers, and median weighted error `0.9248 px`. The control now
exercises the same known-pose compensation path as real scenes; no matcher
threshold or success criterion changed.

## K documentation correction

K used raw SIFT descriptors, not RootSIFT. Its numerical results are raw-descriptor
diagnostics and are not valid evidence for or against LightGlue with its expected
RootSIFT input. Existing K records are retained with an erratum; they are not
silently reinterpreted as a valid learned-matcher test.

## Post-run control-integrity erratum (2026-12-15)

The recovered `synthetic_final.json` reports `all_passed: true`, but that claim is
invalid. Its `local_outlier_negative` case was accepted by the production fitter
(2,480 matches, 118 corrupted, absolute log-ratio error `0.0003423735`). The
original code incorrectly treated an accepted fit with error at most `0.01` as a
passed negative control. This contradicts the pre-registered requirement that
negative controls be rejected. The original JSON is preserved unchanged as
historical evidence; it must not be cited as proof that all controls passed.

The restored experiment code now applies the strict rule: a negative control
passes only when the production fitter rejects it. No matcher threshold, image
preprocessing, pair selection, or real-scene success criterion is changed. The
strict control rerun is written to `synthetic_strict.json`.

Because the original 070 run proceeded under the invalid all-controls-passed
claim, `070.json` is retained as **preliminary evidence**, not a valid M1
acceptance run. Its disconnected K1/K2 graphs already fail the pre-registered
connectivity and adjacent-edge criteria, so this erratum does not rescue or
change the negative 070 outcome. A new real-scene run is permitted only after the
strict synthetic controls pass; 523 was not run in the original session.

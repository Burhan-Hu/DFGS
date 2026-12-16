# Fair SIFT vs LightGlue epipolar focal audit (2026-12-13)

## Decision

**Reject the current implicit epipolar pipeline as a focal estimator.** LightGlue does
not provide a clear improvement over a fair SIFT baseline. Neither method passes the
pre-training recoverability gate, so no 7DGS training should use these estimates.

This is a method-level result, not a request for more matcher, spline, PF, or
reanchoring tuning.

## Protocol

Script: `data_influx/implicit_focal_experiments.py`

- Training frames and known camera poses only.
- Identical deterministic frame pairs for both matchers: train-index gaps
  1/4/12/24, corresponding to original-frame gaps 12/48/144/288.
- GT focal is used only to score the fitted pair focal
  `sqrt(f_gt[i] * f_gt[j])`; it does not filter matches or enter the optimizer.
- Robust confidence-weighted pseudo-Huber optimization of the Sampson bound over
  log focal, with a 200--6000 px search interval.
- SIFT: 2048 keypoints, BFMatcher ratio test 0.8, ratio-based confidence.
- LightGlue: SIFT input resized to 1024, mutual matches with score >= 0.5,
  `depth_confidence=0.95`, `width_confidence=0.99`, `filter_threshold=0.1`.
- No GT-based epipolar inlier selection in either fair run.

The earlier pilot's approximately 50% diagnostic inlier ratio was produced by
retaining half of the matches using the median GT residual. It is not a measurement
of static matching accuracy and is not comparable to these no-GT-filtering runs.

## Overall results

| Scene | Matcher | Valid pairs | Median pair focal error | R@10% | Lower-bound collapses | Median GT epipolar residual |
|---|---|---:|---:|---:|---:|---:|
| `070` | fair SIFT | 43 | 77.97% | 9.30% | 21/43 | 103.53 px |
| `070` | LightGlue | 39 | 80.67% | 5.13% | 24/39 | 76.56 px |
| `523` | fair SIFT | 47 | 86.63% | 2.13% | 27/47 | 119.63 px |
| `523` | LightGlue | 38 | 83.15% | 2.63% | 20/38 | 106.41 px |

LightGlue slightly reduces the GT epipolar residual, but that does not translate
into reliable focal recovery. On `070` it is worse than fair SIFT in both median
error and R@10%. On `523` the median error improves modestly while R@10% remains
essentially unchanged and very low.

## Results by train-index gap

### `070`

| Gap | SIFT n | SIFT median error | SIFT R@10% | LightGlue n | LightGlue median error | LightGlue R@10% |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 78.71% | 0.00% | 10 | 83.56% | 0.00% |
| 4 | 12 | 88.17% | 0.00% | 11 | 88.02% | 9.09% |
| 12 | 11 | 73.88% | 27.27% | 10 | 73.89% | 0.00% |
| 24 | 10 | 79.77% | 10.00% | 8 | 79.81% | 12.50% |

### `523`

| Gap | SIFT n | SIFT median error | SIFT R@10% | LightGlue n | LightGlue median error | LightGlue R@10% |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 80.73% | 0.00% | 9 | 62.77% | 11.11% |
| 4 | 13 | 87.34% | 0.00% | 12 | 85.64% | 0.00% |
| 12 | 13 | 85.47% | 0.00% | 11 | 78.28% | 0.00% |
| 24 | 11 | 89.37% | 9.09% | 6 | 88.62% | 0.00% |

## Failure diagnosis

1. **The objective is not reliably selecting the correct focal.** More than half
   of the valid fits hit the lower search bound in every configuration.
2. **Match quality is insufficient for the available parallax.** Large GT
   epipolar residuals show that the retained correspondences are dominated by
   dynamic content, repeated structure, occlusion, or weak-texture mismatches.
3. **Estimates are unstable across frame gaps.** There is no consistent improvement
   with larger baseline, and the small-gap `523` LightGlue improvement does not
   generalize to the other gaps.
4. **A learned matcher is not the missing ingredient.** It changes the residual
   distribution but does not create enough independent static geometric signal.

## Acceptance gate

A candidate implicit estimator must satisfy all of the following before it is
allowed to initialize or freeze focal for 7DGS:

- no GT use in matching, filtering, or fitting;
- clear improvement over fair SIFT on both scenes;
- pair R@10% materially above the current 2--9%;
- no systematic lower-bound collapse;
- stable focal estimates across frame gaps;
- a recoverable temporal shape, not just a plausible per-pair scalar;
- an independent absolute-scale cue or a controlled static-scene validation.

The current pipeline satisfies none of the recovery criteria. The next experiment
must change the information available to the estimator: use a static-scene subset
or add an independent absolute cue. Do not train 7DGS from these estimates.

## Artifacts

- `data_influx/lightglue_070.json`
- `data_influx/lightglue_523.json`
- `data_influx/sift_fair_070.json`
- `data_influx/sift_fair_523.json`
- `/tmp/lightglue_070_run.log`, `/tmp/lightglue_523_run.log`
- `/tmp/sift_fair_070_run.log`, `/tmp/sift_fair_523_run.log`
- `/tmp/focal_audit_summary.txt`

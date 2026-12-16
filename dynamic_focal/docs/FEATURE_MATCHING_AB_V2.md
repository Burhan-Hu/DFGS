# Feature matching enhancement A/B (corrected v2)

Date: 2026-12-14

## Scope

This report compares the original Feature matcher with the corrected matching enhancements on the two real InFlux++ Synth scenes. Ground-truth focal length is used only for evaluation, never for matching, acceptance, graph construction, or curve fitting.

The active model remains

\[
f_t=f_0e^{g(t)},\qquad g(0)=0,
\]

with pairwise observations \(\log r_{ij}=g(t_j)-g(t_i)\). All real-scene runs use `allow_disconnected=True`; therefore the disconnected components are filled by the explicit minimum-curvature temporal prior, not by additional image evidence.

## Regression found and fixed

The first enhanced implementation concatenated full- and half-resolution matches whenever both existed. On real scenes this severely fragmented the graph: scene 070 fell to 133 components with 118 isolated frames, and scene 523 to 158 components with 148 isolated frames. Pairwise ratios could still look accurate while the global curve became unusable. This established that adding weak half-resolution matches was the main regression, rather than a general lack of image information.

The corrected matcher:

1. Uses full-resolution matches whenever at least 24 are available.
2. Uses half-resolution matching only as a fallback.
3. Concatenates the two scales only when full resolution has fewer than 24 matches and both scales return matches.
4. Skips one-element KNN lists before Lowe ratio testing.
5. Converts accepted KNN pairs to `DMatch` objects before mutual checking.
6. Checks the KNN pair length before unpacking.

The corrected 80-frame synthetic pure-zoom control is connected, with 79 accepted adjacent pairs. The latest current-code rerun gives shape RMSE 0.009579, shape correlation 0.999903, anchored median error 0.000156, and pair-ratio R@10% 1.0. An earlier run reported shape RMSE 0.0068409; that older number is superseded by the current-code rerun.

## Corrected real-scene results

### Scene 070

| Configuration | Components | Isolated | Pairs | Pair median error | Pair R@10% | Shape RMSE | Shape corr. | Anchored median error | R@10% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 35 | 30 | 185 | 0.01383 | 0.9892 | 0.30563 | 0.8968 | 0.18124 | 0.3409 |
| Multiscale | 35 | 30 | 185 | 0.01383 | 0.9892 | 0.30563 | 0.8968 | 0.18124 | 0.3409 |
| Multiscale + blur | 35 | 30 | 185 | 0.01383 | 0.9892 | 0.30522 | 0.8972 | 0.18179 | 0.3455 |
| Multiscale + blur + CLAHE | 37 | 32 | 183 | 0.01426 | 0.9836 | 0.29520 | 0.9028 | 0.18370 | 0.3182 |
| Multiscale + blur + unsharp | 37 | 30 | 183 | 0.01376 | 0.9836 | 0.30293 | 0.8990 | 0.20640 | 0.2955 |
| Multiscale + blur + CLAHE + mutual | 37 | 32 | 183 | 0.01424 | 0.9891 | 0.34991 | 0.8575 | 0.24971 | 0.2682 |

### Scene 523

| Configuration | Components | Isolated | Pairs | Pair median error | Pair R@10% | Shape RMSE | Shape corr. | Anchored median error | R@10% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 32 | 21 | 188 | 0.007434 | 0.9947 | 0.24500 | 0.9071 | 0.09185 | 0.5409 |
| Multiscale | 32 | 21 | 188 | 0.007434 | 0.9947 | 0.24500 | 0.9071 | 0.09185 | 0.5409 |
| Multiscale + blur | 32 | 21 | 188 | 0.007434 | 0.9947 | 0.24483 | 0.9073 | 0.09192 | 0.5455 |
| Multiscale + blur + CLAHE | 28 | 16 | 192 | 0.008026 | 0.9948 | 0.24157 | 0.9093 | 0.10108 | 0.4955 |

Scene 523 unsharp did not complete: its accepted graph did not contain frame zero, so `integrate_curve` correctly refused to produce an unanchored curve. The mutual-check variant was not reached after that failure. The isolated-anchor error has since been clarified to distinguish an isolated frame zero from a non-anchored component label; it still refuses to fabricate a gauge.

## Interpretation

- Corrected multiscale matching is neutral on both scenes, confirming that the severe regression is fixed.
- Blur confidence weighting is effectively neutral. It changes graph weights but does not create new accepted edges.
- CLAHE slightly improves scene 523 graph connectivity and shape RMSE, but worsens its anchored median error and R@10%. On scene 070 it increases fragmentation and worsens anchored error. It is not a consistent improvement.
- Unsharp worsens scene 070 anchored error and fails to produce an anchored curve on scene 523.
- Mutual matching worsens scene 070 global focal metrics despite similar pairwise reliability.
- More matches or a lower shape RMSE alone are insufficient: the selected method must preserve pair reliability and improve anchored focal estimates on both scenes.

## Pairwise accuracy is not global focal accuracy

The earlier statement that “Feature focal error is already small” referred to accepted pair ratios, not to the final anchored focal curve. Direct comparison with raw `camview/*.npz` GT confirms exact conversion and time alignment, but the global training-set median focal errors remain 18.18% (070) and 9.19% (523). The dominant issue is disconnected graph components whose offsets are filled by the minimum-curvature prior. See `GT_FOCAL_TREND_AUDIT.md` for the raw-GT verification, derivative/lag analysis, and component-offset evidence.

## Selected training configuration

The corrected training run uses **multiscale fallback + blur confidence weighting**. This is the conservative configuration that preserves the baseline graph and pair reliability on both scenes while exercising the repaired matching path. It is not claimed to improve focal accuracy; the A/B shows only a negligible change.

Fresh intrinsics were generated from the corrected v2 curves into:

- `data_influx/synth/indoors/indoors_000070_feature_msblur_v2/`
- `data_influx/synth/indoors_full/indoors_000523_feature_msblur_v2/`

The first-frame anchors are 1987.462890625 and 3543.19677734375 respectively. Original images are reused through symlinks; reconstruction images are not enhanced.

Fresh 20K-iteration 7DGS runs were launched with `--use_per_frame_intrinsics` into:

- `7dgs/output/influx_indoors_000070_feature_msblur_v2/`
- `7dgs/output/influx_indoors_000523_feature_msblur_v2/`

At 4K iterations, scene 070 reached PSNR 22.65 / SSIM 0.8087 / LPIPS 0.4940, and scene 523 reached PSNR 24.49 / SSIM 0.8588 / LPIPS 0.3598. These are intermediate checkpoints, not final evidence of improvement. The previous Feature runs reached 22.90 / 22.62 (070, two runs) and 24.81 / 24.31 (523, two runs) at 4K, so the corrected configuration is not currently ahead at this iteration.

The two stopped, mislabeled `_feature_enhanced` output directories contained old-intrinsics partial training and were removed before the corrected runs. The invalid `_feature_enhanced` intrinsics are not used.

## Artifacts

- `data_influx/matching_ab_070_v2/`
- `data_influx/matching_ab_523_v2/`
- `/tmp/train_070_feature_msblur_v2.log`
- `/tmp/train_523_feature_msblur_v2.log`

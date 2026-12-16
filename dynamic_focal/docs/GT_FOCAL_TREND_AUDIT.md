# GT focal trend vs Feature fitted trend audit

Date: 2026-12-14

## Conclusion

The earlier statement that “Feature focal error is already small” was imprecise and is corrected here:

- **Small:** relative error of accepted pairwise zoom ratios.
- **Not small:** error of the final first-frame-anchored, per-frame focal curve.

GT focal length follows the broad smooth zoom trend recovered by Feature, but the fitted curve has substantial component-wise offsets and local shape errors. There is no evidence of a converter or train/test time-alignment bug.

## Raw GT verification

For both scenes, all 240 `camview/*.npz` files were read directly and `K[0,0]` was compared with `fl_x` in the converted D-NeRF JSON files.

| Check | Scene 070 | Scene 523 |
|---|---:|---:|
| Raw NPZ `K[0,0]` vs reconstructed 240-frame JSON sequence | max abs diff `0.0` | max abs diff `0.0` |
| Train frame `i` vs source frame `i+1` | max abs diff `0.0` | max abs diff `0.0` |
| Test frame `k` vs source frame `12*k` | max abs diff `0.0` | max abs diff `0.0` |

Thus the GT focal values used in the comparison are the original synthetic-scene values, not a conversion artifact.

## Trend agreement on training frames

| Metric | Scene 070 | Scene 523 |
|---|---:|---:|
| Log-focal correlation | `0.8972` | `0.9073` |
| First-difference log-focal correlation | `0.7958` | `0.9683` |
| First-difference RMSE | `0.05918` | `0.01983` |
| GT first-difference std | `0.09772` | `0.07903` |
| Estimated first-difference std | `0.07810` | `0.07494` |
| Best lag | `0` | `0` |

Zero lag gives the highest correlation in both scenes. GT therefore broadly follows the fitted temporal variation, but correlation alone does not imply accurate absolute focal values.

## Global focal error

| Metric | Scene 070 | Scene 523 |
|---|---:|---:|
| Median absolute relative error | `18.18%` | `9.19%` |
| R@10% | `34.55%` | `54.55%` |
| Graph components | `35` | `32` |
| Largest component | `66` | `71` |
| Isolated frames | `30` | `21` |

The graph is disconnected. `integrate_curve(..., allow_disconnected=True)` fills missing component offsets with a minimum-curvature temporal prior; those filled values are not supported by accepted image matches.

Examples of component-wise bias:

- Scene 070, component 0–54: median log offset `-0.286` (estimates about 33% high).
- Scene 070, component 113–117: median log offset `+0.469` (estimates about 37% low).
- Scene 523, component 156–159: median log offset `-0.588` (estimates about 80% high).
- Scene 523, component 175–203: median log offset `+0.358` (estimates about 30% low).

Even after removing per-component offsets, some large components retain shape RMSE `0.18–0.26`, so within-component shape error also remains.

## Pairwise ratios are accurate but insufficient

Accepted adjacent-pair ratio errors:

| Scene | Median | P90 | R@10% |
|---|---:|---:|---:|
| 070 | `1.38%` | `2.74%` | `100%` |
| 523 | `0.74%` | `2.06%` | `100%` |

Adjacent-pair accuracy holds across all frame ranges. However, accurate local ratios cannot determine the offset of a disconnected graph component. Long-gap edges are sparse and sometimes inaccurate.

## Why the modified matching did not improve PSNR

The selected `multiscale + blur` configuration preserves the baseline accepted graph:

- Scene 070: `185` accepted pairs before and after; median focal error changes only `18.12% -> 18.18%`.
- Scene 523: `188` accepted pairs before and after; median focal error changes only `9.18% -> 9.19%`.

Multi-scale is fallback-only and blur confidence only reweights existing edges. Therefore the new intrinsics are nearly identical to the old Feature intrinsics, and no clear PSNR improvement is expected. Last confirmed training comparison at 8K for scene 070 was `23.82` vs previous `23.88/23.62`, within normal run-to-run variation. Scene 523 was last confirmed at the 6K opacity-reset point, which is not a fair quality comparison.

## Next requirement

The next focal-method improvement must connect graph components with reliable long-gap/static correspondences or explicitly estimate component offsets from image evidence. Tuning 7DGS training or further reweighting the same disconnected graph does not address the dominant failure.

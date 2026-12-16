# Experiment A: GT pair-ratio oracle on the frozen Feature graph

Date: 2026-12-14

## Purpose

Measure how much of the final focal-curve error is caused by noisy estimated
pairwise zoom ratios, rather than by graph integration or disconnected-component
offsets.

This is a diagnostic oracle, not a deployable method. GT focal values are used
only after the accepted Feature graph has been frozen.

## Isolation controls

- Production `feature_focal_trend.py` was not edited.
- Production SHA-256 before and after: `4874420beccad43fcc5ba44e3fba9d165c5db23e096a4429ca41b8bcdcf27ef4`.
- The exact historical prior accepted pairs and all edge diagnostics were reused.
- Only `log_ratio` and its equivalent `ratio` were replaced with GT values.
- Graph topology, edge weights, `curvature=.03`, `allow_disconnected=True`, and
  the production robust integration routine were unchanged.
- A no-substitution control reproduced both historical baseline curves exactly:
  `max_g_diff=0.0` for both scenes.
- No 7DGS training or intrinsics generation was performed.

Code: `experiment_a_gt_pair_ratio_oracle.py`

Outputs: `experiment_a_gt_pair_ratio_oracle/{070,523}.json`

## Results

| Metric | 070 baseline | 070 GT-pair oracle | 523 baseline | 523 GT-pair oracle |
|---|---:|---:|---:|---:|
| Anchored median relative error | 18.12% | **14.32%** | 9.18% | **0.88%** |
| R@10% | 34.09% | **49.55%** | 54.09% | **75.00%** |
| Shape RMSE | 0.30563 | **0.23707** | 0.24500 | **0.13127** |
| Shape correlation | 0.89681 | **0.93833** | 0.90713 | **0.97940** |
| Mean absolute log error | 0.24028 | **0.16013** | 0.17526 | **0.08225** |
| P90 absolute log error | 0.53172 | **0.26100** | 0.45825 | **0.31906** |
| Max absolute log error | 0.80168 | 1.47895 | 0.59396 | **0.37377** |

The oracle improves typical errors but does not eliminate them. In particular,
070 retains a 14.32% median error and its worst-frame error becomes larger,
because exact pair ratios expose the unresolved offsets between disconnected
components more clearly.

## Error decomposition

The decomposition centers the error independently inside each connected
component. Therefore shape and offset squared errors sum exactly to total
squared error (the cross term is numerical zero).

| Squared-error fraction | 070 baseline | 070 oracle | 523 baseline | 523 oracle |
|---|---:|---:|---:|---:|
| Within-component shape | 43.39% | **0.00015%** | 8.99% | **0.0678%** |
| Component offset | 56.61% | **99.99985%** | 91.01% | **99.932%** |

After replacing pair ratios with GT, within-component shape RMSE drops to:

- 070: `0.20579 -> 0.000349`
- 523: `0.07385 -> 0.004009`

This is the key result: **estimated pair-ratio noise explains almost all
within-component shape error.** Once pair ratios are exact, the production
integrator reconstructs the relative shape inside every connected component
almost perfectly.

The remaining error is almost entirely the offset between disconnected
components. Those offsets are supplied by the minimum-curvature temporal prior,
not by accepted image matches. Exact pair ratios cannot determine them because
there are no accepted edges connecting the components.

## Interpretation

1. Pair-ratio estimation is a real bottleneck for local shape, especially 070.
2. Graph integration itself is not the main problem: with exact observations it
   is nearly exact inside each component.
3. Disconnected-component offsets remain the dominant global bottleneck.
4. Improving only pair-ratio precision has a limited ceiling: 070 median error
   improves from 18.12% to 14.32%, not to zero.
5. A useful next method must either connect components with reliable image
   evidence or estimate their offsets from an independent observation channel.
6. Further tuning the same integrator, EKF, or factor-graph weights cannot
   resolve offsets that have no connecting observation.

## Relation to the earlier bridge decomposition

The earlier bridge experiment reported a different shape/offset split because
it used a different graph with additional accepted bridge edges. That does not
contradict this result. Experiment A intentionally freezes the restored
production baseline graph, so its decomposition applies specifically to the
current 35-component and 32-component baselines.

## Stop/go conclusion

- Do not spend more effort on integrator-only changes: the oracle shows they
  have little headroom once pair observations are exact.
- Pair-ratio denoising remains useful for within-component shape, but cannot be
  the main solution for global focal accuracy.
- The next decisive diagnostic is Experiment B: replace component offsets with
  GT offsets while retaining the baseline within-component curves. This will
  quantify the maximum possible gain from solving the offset problem alone.

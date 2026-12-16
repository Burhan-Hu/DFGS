# Direct similarity alignment for focal-change estimation

## Method

For each frame pair we fit a principal-point-centred similarity transform:

$$I_j(c+sR(\theta)(p-c)+t)\approx I_i(p),\qquad s=f_j/f_i.$$

Translation and rotation are nuisance parameters.  The implementation uses
multi-scale ECC only for coarse initialization, projects the affine proposal
back to a similarity, and refines four parameters with robust photometric
least squares.  A 6x8 grid then checks local photometric correlation, residual,
and independently fitted local zoom.  Only mutually consistent static cells
support acceptance.  No GT focal is used for fitting or acceptance.

This is deliberately not a point-matching method.  SIFT points are not needed
for the direct estimator.

## Positive control

On the synthetic pure-zoom scene, 8/8 selected pairs were accepted.  The median
absolute log-ratio error was `5.50e-6`, with `R@10 = 1.0`.

## Negative controls

`direct_alignment_results/negative_controls.json` records seven controls:

| Control | Accepted | Log-zoom error |
|---|---:|---:|
| Pure zoom | yes | `0.00000` |
| Small moving patch | yes | `0.00000` |
| Small parallax patch | yes | `-0.00000` |
| Blur | yes | `0.00001` |
| Low overlap | no | `-0.66918` |
| Large moving region | no | `-0.07499` |
| Large parallax region | no | `-0.00920` |

Small dynamic/parallax patches are tolerated when the static majority still
identifies the same global zoom.  Large violations and low overlap are rejected.
The strict control check passes.

## Representative real-frame pairs

Across the selected 070/523 diagnostic pairs, 22/26 were accepted.  GT was
used only after acceptance:

- 070: 8/12 accepted, pair-ratio median error `1.21%`, `R@10 = 1.0`.
- 523: 14/14 accepted, pair-ratio median error `0.83%`, `R@10 = 1.0`.

These sparse pairs do **not** include an image-evidence path to frame zero, so
they cannot identify an absolute anchored global curve.  The earlier sparse
curve extrapolations were invalid and are not reported as method performance.

Direct alignment recovers several pairs that the SIFT graph missed, including
070 `108-109`, `110-113`, `112-113`, `117-118`, `131-132`, `209-210`, and 523
`71-72`, `98-99`, `101-102`, `104-105`, `131-132`, `160-161`, `164-165`,
`166-167`, `173-174`, `204-205`, `209-210`.

It still rejects 070 `108-111`, `197-198`, `197-200`, and `200-203`.

## Visual diagnosis

Representative overlays are saved under `direct_alignment_results/070/` and
`direct_alignment_results/523/`.  Cyan marks accepted static cells; red marks
rejected cells.

- `070/108_109.png`: strong wall/ceiling alignment; rejected cells are mainly
  the bright window and foreground/left-side regions.  The global zoom is
  supported by a large static majority.
- `070/110_113.png`: similarly strong static alignment despite the old SIFT
  failure.  This is direct evidence that the old point matcher, not a lack of
  image information, caused that disconnection.
- `070/108_111.png`: almost no static support and near-zero global correlation.
  A single similarity does not explain this pair; rejection is appropriate.
- `070/197_198.png`: global correlation is moderately high, but only 38% of
  valid cells pass the static test.  The overlay shows large foreground and
  wall regions with inconsistent local geometry.  This is not safe to rescue
  merely by lowering the static-fraction threshold.
- `070/197_200.png`: no static support and negative global correlation.  The
  pair is outside the current model's observable regime.
- `523/071_072.png`: high correlation and broad static support; the old SIFT
  disconnection is recoverable by direct alignment.

## Interpretation

The experiment supports the user's proposed direction: adjacent frames can
often be aligned by translation plus scale without relying on individual point
matches.  It also shows why acceptance must remain region-based: a high global
correlation can coexist with insufficient static support, and a single global
scale is not valid when large dynamic/parallax regions dominate.

The next required test is the complete 219-edge adjacent graph for each scene,
followed by image-only graph integration.  Pairwise accuracy alone must not be
reported as global focal-curve accuracy.

## Complete adjacent graph

All 219 adjacent training-frame pairs were processed for each scene:

| Scene | Direct accepted | SIFT accepted | Direct-only rescue | Both rejected |
|---|---:|---:|---:|---:|
| 070 | 206/219 | 182/219 | 26 | 11 |
| 523 | 194/219 | 179/219 | 38 | 2 |

Direct alignment substantially improves connectivity, but connectivity is not
the same as focal accuracy.  The complete graph comparison is saved in
`direct_alignment_results/comparison.json`.

## Fusion refit

The refit compared the original SIFT graph, direct-only graph, simple unions,
SIFT-priority fusion, component-only direct bridging, and source-specific
confidence fusion.  All fitting and edge selection used image-only statistics;
GT was loaded only for the final evaluation.

| Scene | Variant | Components | Median focal error | R@10 | Shape RMSE |
|---|---|---:|---:|---:|---:|
| 070 | SIFT only | 34 | 18.33% | 33.64% | 0.30227 |
| 070 | Direct only | 14 | 20.33% | 31.82% | 0.31680 |
| 070 | Union | 12 | 24.46% | 30.91% | 0.33279 |
| 070 | SIFT priority | 12 | 23.16% | 29.09% | 0.33837 |
| 070 | Component bridge only | 12 | 20.92% | 30.45% | 0.32827 |
| 070 | Confidence union | 12 | 23.26% | 31.36% | 0.32212 |
| 523 | SIFT only | 25 | 7.32% | 61.82% | 0.16891 |
| 523 | Direct only | 26 | 34.06% | 24.09% | 0.35674 |
| 523 | Union | 2 | 8.24% | 55.91% | 0.21385 |
| 523 | SIFT priority | 2 | 7.42% | 60.00% | 0.20627 |
| 523 | Component bridge only | 2 | 8.01% | 62.27% | 0.17965 |
| 523 | Confidence union | 2 | 8.71% | 55.00% | 0.20771 |

The result is negative for the current fusion objective: **none of the tested
fusions lowers the full-curve median focal error relative to SIFT-only in both
scenes**.  Component-only bridging is less destructive than a full union, but
070 still worsens from 18.33% to 20.92%, and 523 worsens from 7.32% to 8.01%.
The 523 component-bridge R@10 increases slightly, but median error and shape
RMSE worsen, so this is not a consistent improvement.

On common accepted edges, direct alignment has slightly lower pair error
(070: 1.25% vs 1.39%; 523: 0.66% vs 0.77%), but it also has a positive median
bias in 070.  More importantly, adding direct edges changes component offsets
and the global least-squares balance.  The direct-only anchored subset looks
accurate, but that subset is much smaller than the SIFT anchored component and
is not a like-for-like comparison.

The source-specific confidence weights also have very different units:
median SIFT weights are 30.91 (070) and 11.23 (523), while median direct weights
are 568.60 and 822.75.  Treating them as calibrated probabilities would let
direct edges dominate.  The current explicit-weight fusion is therefore an
experimental weighting choice, not a calibrated confidence model.

## Conclusion

Direct similarity alignment is useful as a **component bridge candidate
generator** and confirms that many old SIFT failures were matcher/filter
failures rather than missing image information.  However, the present
single-scale photometric model plus graph fusion does **not** yet improve the
global focal curve.  The next step is not another threshold tweak: it is to
model or reject source bias and component-offset uncertainty explicitly, or to
move to local/multi-plane geometry when a single similarity is insufficient.


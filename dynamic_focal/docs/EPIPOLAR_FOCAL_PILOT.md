# Epipolar implicit-focal pilot (2026-12-13)

## Scope

This is a pre-training identifiability audit, not a 7DGS training run. It uses
only training frames and known camera poses. GT focal is used to measure
recoverability and to select diagnostic inliers; it is not an input to the
focal optimizer.

Script: `data_influx/epipolar_focal_audit.py`

Method: SIFT ratio-test matches, known-pose essential/fundamental geometry,
robust Sampson-bound focal optimization over 200--6000 px. The initial
fixed-pose implementation exposed an OpenCV API misuse (`findEssentialMat`
without point arguments); this was corrected by constructing `E = [t]_x R`
directly. Diagnostic inlier selection uses the median GT epipolar residual,
so the reported inlier ratio is not an independent static-mask accuracy.

## Results

| Scene | Valid pairs | Median diagnostic inlier ratio | Median pair focal error | Pair R@10% |
|---|---:|---:|---:|---:|
| `indoors_000070` | 23 | 49.7% | 19.1% | 34.8% |
| `indoors_000523` | 15 | 49.5% | 70.4% | 13.3% |

The pilot does not meet the acceptance gate. Scene 523 is especially weak:
most pair estimates collapse toward the lower search bound or otherwise miss
the GT pair focal. Scene 070 is better but still far from reliable.

## Interpretation

- Static correspondences exist, but the current matching/selection pipeline is
  not reliable enough to infer focal.
- The diagnostic inlier ratio is artificially near 50% because half of the
  matches are retained by construction; it must not be reported as static
  matching accuracy.
- Known-pose epipolar fitting alone is not a validated solution here. Dynamic
  content, repeated indoor structures, large focal changes, and weak parallax
  can all corrupt pair estimates.
- No 7DGS training was started and no focal trajectory was frozen from these
  estimates.

## Follow-up and superseding result

The learned-matcher experiment has now been completed. See
`data_influx/IMPLICIT_FOCAL_MATCHER_AUDIT.md` for the fair SIFT versus LightGlue
comparison. Both methods fail the recoverability gate, so the current implicit
epipolar pipeline is rejected. The next route must add an independent absolute
cue or use a static-scene subset; do not train 7DGS from these estimates.

## Original next discriminating step

Before any implicit-focal training, improve and independently validate static
correspondences (learned matcher plus forward/backward and temporal-consistency
checks), then rerun this same audit. Proceed only if both scenes show a clear
improvement in pair R@10% and stable estimates across frame gaps. If learned
matching still fails, the next route should add an independent absolute cue or
use a static-scene subset, not tune spline/PF/reanchor parameters.

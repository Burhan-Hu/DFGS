# Experiment M: LoFTR dense matcher — audit and stopped-run report

Date: 2026-12-15
Status: **stopped at pre-registered synthetic gate; no valid real-scene acceptance run**

## Isolation

- Production `data_influx/feature_focal_trend.py` was not modified.
- Verified SHA-256: `4874420beccad43fcc5ba44e3fba9d165c5db23e096a4429ca41b8bcdcf27ef4`.
- No 7DGS training was started.
- GT is loaded by the experiment only after pair fitting and graph integration, for final evaluation.
- The missing M script and pre-registration were recovered from session history and restored. The only code correction enforces the already-written negative-control rule; it does not change matcher thresholds, preprocessing, pair selection, or real-scene criteria.

## Checkpoint and implementation

- Kornia 0.8.2 LoFTR, official `indoor` checkpoint.
- Weights: 46,336,731 bytes.
- SHA-256: `d73c54720370ba0690cd477e38404a626e881292cc0be09a6801da0cc6f53198`.
- Strict state-dict load succeeded; 11,561,456 parameters.
- `coarse.temp_bug_fix=False`, matching the official `indoor` constructor behavior.
- Original-resolution grayscale `uint8 -> float32 / 255`; no resize or enhancement.
- All returned matches used; confidence clipped to `[0.01, 1.0]` as production robust-fit weights.
- Production `fit_pair_zoom` and `integrate_curve` reused unchanged.

## Controls

### Production integration control

`production_control.json` passed:

- 80 frames, 79 accepted adjacent pairs, one connected component.
- Maximum difference between M's integration wrapper and production curve: `0.0`.
- Production synthetic shape RMSE: `0.0095793804`.
- Shape correlation: `0.9999032086`.
- Anchored median error: `0.0001562367`.
- R@10: `1.0`.

### Strict synthetic rerun

Output: `experiment_m_loftr_ratio/synthetic_strict.json`.

| Control | Result | Absolute log-ratio error |
|---|---|---:|
| Pure zoom | passed; accepted | `0.0004255212` |
| Zoom + translation | passed; accepted | `0.0032141362` |
| Zoom + rotation with known compensation | passed; accepted | `0.0000327567` |
| Nonrigid negative | passed; rejected | — |
| Unrelated negative | passed; rejected | — |
| Shuffled-output negative | passed; rejected | — |
| Local-outlier negative | **failed; accepted** | `0.0003423735` |

The local-outlier case used 2,480 matches with 118 corrupted correspondences. The production robust fitter rejected the corrupted region as outliers and recovered the global ratio accurately, but still returned an accepted pair. Under the pre-registered rule that every negative control must be rejected, this is a failed gate.

The historical `synthetic_final.json` is preserved unchanged. Its `all_passed: true` is invalid because the original code incorrectly allowed an accepted negative control when its ratio error was small. `synthetic_strict.json` records the corrected judgment.

## Preserved 070 run: preliminary, not valid acceptance evidence

The original session ran 070 after the invalid all-controls-passed claim. The result is retained as `070.json` and annotated as preliminary.

| Protocol | Attempted | Accepted | Components | Largest | Isolated | Cycle rank | Accepted adjacent |
|---|---:|---:|---:|---:|---:|---:|---:|
| K1 | 185 | 141 | 79 | 40 | 67 | 0 | 140 |
| K2 | 1200 | 156 | 64 | 41 | 53 | 0 | 143 |

Both graphs are disconnected, so `g` and final GT metrics are `null`. K1 fails all pre-registered checks:

- accepted adjacent: `140 < 210`;
- components: `79 > 5`;
- anchored median and R@10 cannot pass because no connected curve exists.

This preliminary outcome is negative, but it must not be presented as a valid M1 acceptance run because the synthetic gate was not actually passed.

## 523

523 was **not run**. No `523.json` exists in the M result directory. It remains blocked until a separately versioned control design passes; the current pre-registration does not permit proceeding by merely relabeling the accepted local-outlier case as a pass.

## K erratum

K's documentation incorrectly claimed RootSIFT was implemented. Actual K used raw SIFT descriptors. Existing K JSON and logs are retained as raw-descriptor diagnostics and are not valid evidence for or against LightGlue with its expected RootSIFT input. Both K Markdown documents now carry explicit validity corrections.

## Decision

M1 is stopped at the synthetic gate. Do not run 523, tune thresholds, weaken the negative-control rule, or modify production Feature to rescue this run. Any follow-up must be separately versioned and pre-registered before new real-scene execution.

# Focal QKV-TTT preliminary validation

## Scope

This is an engineering and scientific preliminary check, not a claim that the
method is solved. Training and model selection used the deterministic
scene-disjoint manifest in `focal_ttt_scene_manifest.json`: 15 training scenes,
5 validation scenes, and 5 reserved final-test scenes. Scenes `070` and `523`
were not used for training or model selection. No final-test metric is reported
here and no 7DGS training was run with these predictions.

The image encoder cache is
`focal_ttt_features_alexnet_random`. Its name records the random-initialization
fallback; these results must not be described as pretrained-semantic features.
The current value head is learned from image features. Geometric pair values
and a learned confidence loss are not yet implemented.

## Blockers fixed

1. Padded focal targets contain zero placeholders. Multiplying a NaN Huber
   term by a zero mask does not make it valid (`0 * NaN = NaN`). The loss now
   selects valid frames before taking logarithms.
2. Real QKV-TTT initially exploded around step 40: inner loss reached 2402,
   fast-weight delta reached 2233, and predicted log focal reached about
   740,000. Per-sequence inner-gradient norm clipping at 5.0 prevents this.
   The engineering tests still pass, including sequence independence and
   outer gradients through the inner update.

## Real-scene 300-step results

Metrics below use the best validation checkpoint by median anchored focal
error. All models are finite and exactly first-frame anchored. Validation uses
5 scenes, 75 windows, and 1,200 real frames.

| Model | Median error | R@10% | Shape RMSE | Shape corr | Delta RMSE | Delta corr | Shuffled median |
|---|---:|---:|---:|---:|---:|---:|---:|
| Constant | 10.006% | 49.92% | 0.3239 | 0.7888 | 0.1131 | 0.0000 | 10.006% |
| GRU | 11.587% | 45.33% | 0.3337 | 0.7844 | 0.1348 | 0.0846 | 12.459% |
| Plain QKV | **9.276%** | **51.92%** | **0.3044** | **0.8198** | 0.1258 | 0.1482 | 11.315% |
| TTT-QKV, learned LR | 10.030% | 49.92% | 0.3346 | 0.7798 | 0.1349 | -0.0196 | 11.339% |
| TTT-QKV, fixed LR | 9.918% | 50.08% | 0.3630 | 0.7619 | 0.1356 | 0.1240 | 12.305% |
| TTT-QKV, confidence gate | 9.860% | 50.42% | 0.3343 | 0.7789 | 0.1336 | -0.0300 | 11.185% |

The constant baseline is computed with the supplied first-frame focal and a
constant log-focal state. Its nonzero shape correlation is therefore a
property of the GT curves and window construction, not learned temporal
modeling.

## Synthetic 300-step positive control

The corrected shared-basis synthetic task uses 128 training sequences, 32 test
sequences, sequence length 16, and noise 0.12.

| Model | Median error | R@10% | Shape RMSE | Shape corr | Shuffled median |
|---|---:|---:|---:|---:|---:|
| GRU | **9.158%** | **54.04%** | **0.1059** | **0.9620** | 30.100% |
| Plain QKV | 9.801% | 50.78% | 0.1324 | 0.9383 | 43.111% |
| TTT-QKV | 10.878% | 46.35% | 0.1359 | 0.9346 | 40.041% |

TTT is stable and learns, but it does not beat GRU or plain QKV on this
positive control. The earlier 1,500-step experiment also showed only a modest,
non-uniform TTT advantage. These 300-step runs are engineering smoke tests:
they are insufficient to decide whether the route works at pretraining scale.
The subsequent 3,000/30,000-step validation is reported separately in
`FOCAL_TTT_LONG_VALIDATION.md`.

## Interpretation and next gate

- The NaN blocker is fixed and all six real-scene runs complete with finite,
  exactly anchored predictions.
- The 300-step results do not justify a feasibility conclusion or 7DGS
  integration. They only establish that the pipeline is finite, anchored, and
  trainable.
- Plain QKV is currently the strongest model on both the real validation split
  and most normal-order synthetic metrics. GRU is strongest on the synthetic
  normal-order metrics.
- Shuffling hurts temporal models, but the degradation is not yet a decisive
  TTT-specific advantage.
- The learned inner learning rate and confidence gate do not improve the
  current real-scene result.
- Long-run validation compared learning curves and best validation checkpoints
  at identical 3,000- and 30,000-step budgets. The 30,000-step results are
  reported in `FOCAL_TTT_LONG_VALIDATION.md`: longer training causes
  overfitting, and TTT-QKV does not consistently beat plain QKV or GRU.
- Before any scale-up beyond the local pilot: use a verified pretrained
  encoder, add geometric pair values where matching is reliable, implement
  confidence supervision, evaluate difficult-frame subgroups, verify exact
  optimizer/scheduler/RNG resume equivalence, and add a memory-efficient
  inference path.
- Continue only if a revised TTT model beats both GRU and plain QKV on
  held-out validation scenes and shows stable, meaningful inner updates.
  Keep all five final-test scenes reserved until that gate passes.

Raw metrics: `focal_ttt_pilot_300_summary.json`. Per-run logs and checkpoints
use the `focal_ttt_real_*_300` and `focal_ttt_synthetic_*_stable_300` stems.

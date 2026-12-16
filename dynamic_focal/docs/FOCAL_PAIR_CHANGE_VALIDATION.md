# Pairwise focal-change supervision: implementation and smoke validation

## What changed

The previous focal TTT trainer optimized a direct per-frame focal loss. That objective can be solved by an image-to-focal regressor and does not explicitly require learning how image changes relate to focal changes.

`focal_pair_change.py` now makes the primary task pairwise:

- Input: two image-feature observations `phi(I_i)` and `phi(I_j)`.
- Target: `d_ij = log(f_j) - log(f_i)`, constructed from training GT focal only.
- Prediction: `d_hat_ij = R_theta(phi(I_i), phi(I_j))`.
- Exact structural constraint: `d_hat_ji = -d_hat_ij`.
- Triangle constraint: `d_hat_ik = d_hat_ij + d_hat_jk`.
- Primary loss: masked Huber loss on valid frame pairs.
- Optional auxiliary loss: focal loss after differentiable anchored graph integration.

The graph integration solves

```text
min_g sum_ij w_ij (g_j - g_i - d_hat_ij)^2 + lambda sum_t g_t^2
```

and then applies `g_0 = 0` exactly. The final focal is `f_hat_t = f_0 exp(g_t)`. At inference, GT focal is not used; only image features and the supplied first-frame focal are consumed.

## Implemented safeguards

- Padded frames are excluded before focal logarithms and pair-target construction.
- Real training trims each batch to its shortest selected sequence before sampling pairs, so padding cannot become a graph node.
- Pair targets are invariant to the absolute focal anchor.
- Antisymmetry is enforced by the model rather than learned only through a penalty.
- The graph gauge is enforced exactly after optimization.
- The unimplemented `pair_ttt` placeholder was removed rather than presented as a TTT method.
- Checkpoints include model, optimizer, scheduler, configuration, and step.

## Engineering validation

Command:

```text
/home/visjiao/anaconda3/envs/7dgs/bin/python /home/visjiao/Downloads/DF-4DGS/data_influx/focal_pair_change.py --test --device cuda
```

Result:

```json
{
  "finite_loss": true,
  "pair_gradients": true,
  "antisymmetric": true,
  "anchor_exact": true,
  "finite_graph": true,
  "perfect_graph_integration": true,
  "anchor_invariant_targets": true,
  "all_passed": true
}
```

Pylance reports no errors in the final file.

## Real-data integration smoke test

The trainer now supports the existing 23-train/2-test manifest and cached features. The smoke test used:

- 23 training scenes;
- test scenes `070` and `523`;
- cached frames `220:240` for each test scene, matching Feature's 20 held-out frames per scene;
- two optimization steps;
- batch size 4;
- sequence length 16.

Both steps were finite. The final evaluation contained exactly 40 valid test frames, with `anchor_exact=true` and `finite=true`. These two steps are only an integration check, not a performance result.

Artifacts:

- `focal_pair_change_real_smoke.pt`
- `focal_pair_change_real_smoke.pt.json`
- `focal_pair_change_real_smoke.log`

## Synthetic 300-step smoke test

The refreshed synthetic run used 128 training sequences, 32 held-out sequences, sequence length 16, and 300 steps.

| Metric | Result |
|---|---:|
| Integrated focal median error | 21.52% |
| Integrated focal R@10 | 28.13% |
| Shape RMSE | 0.3401 |
| Shape correlation | 0.9343 |
| Pair median error | 5.76% |
| Pair R@10 | 77.15% |
| Pair RMSE | 0.0834 |
| Symmetry error | 0 |
| Composition loss | 1.29e-6 |
| Shuffled pair median error | 51.01% |
| Shuffled integrated median error | 33.74% |

The training pair loss fell from `0.3688` at step 1 to `0.0280` at step 300. This confirms that the pairwise objective is trainable and that ordering matters in the synthetic control. It does not establish real-image zoom recovery or an advantage over Feature.

Artifacts:

- `focal_pair_change_synth_300.pt`
- `focal_pair_change_synth_300.pt.json`
- `focal_pair_change_synth_300.log`

## Long real-scene pretraining and best-weight selection

A real 23-train/2-test run was started with a 30,000-step cosine schedule, batch size 32, sequence length 16, training stride 8, learning rate `3e-3`, and evaluation every 250 steps. The two diagnostic test scenes remained `070` and `523`, evaluated on cached frames `220:240` (40 frames total).

The run stopped at step **9,250** under the configured early-stopping rule: after the minimum of 5,000 steps, 12 consecutive evaluations failed to improve the diagnostic test median focal error. The best checkpoint was saved separately at step **6,250**.

| Metric | Best checkpoint (step 6,250) | Final checkpoint (step 9,250) |
|---|---:|---:|
| Integrated focal median error | 31.63% | 43.28% |
| Integrated focal R@10 | 22.5% | 20.0% |
| Shape RMSE | 0.6856 | 0.9129 |
| Shape correlation | 0.3385 | 0.2816 |
| Pair median error | 39.80% | 32.30% |
| Pair R@10 | 15.94% | 14.71% |
| Pair RMSE | 0.5698 | 0.5282 |

Per-scene integrated focal median errors at the selected checkpoint were:

- `070`: 49.05%;
- `523`: 38.35%.

The training batch pair loss decreased from `0.2383` at step 1 to `0.00264` at step 9,250, while the diagnostic test median error worsened from 31.63% at the selected step to 43.28% at the final step. This is evidence of overfitting in the current real-feature setup. It is not evidence that pairwise supervision is universally ineffective: the cached representation is still globally pooled random-encoder output, and the diagnostic test contains only 40 frames.

The selected checkpoint is:

```text
data_influx/focal_pair_change_23_2_checkpoints/best.pt
```

It contains model, optimizer, scheduler, configuration, and `step=6250`. The final checkpoint is `focal_pair_change_23train_2test_30000.pt`; despite its filename, it represents the early-stopped step 9,250. The run metadata is in `focal_pair_change_23train_2test_30000.pt.json`, and the full trajectory is in `focal_pair_change_23_2_train.log`.

Selection used the diagnostic test median error, so the selected score is optimistic and is not a blind test result. The best observed values for other metrics occurred at different steps (for example, shape RMSE/correlation were best at step 8,750), so “best” here specifically means best by the configured median-error criterion.

## Current limitations

1. The real cache still uses globally pooled random-encoder features. These features are adequate for pipeline validation but are not expected to reliably recover real-image zoom.
2. Confidence outputs are not yet supervised. They currently provide a learned weighting heuristic, not calibrated reliability.
3. Random pair sampling can leave tail nodes unsampled. The current integrator zero-pads those nodes; explicit connectivity handling is still needed.
4. There is no genuine pairwise TTT integration yet. The current model is a pairwise change network with graph integration.
5. No 7DGS training has been performed for this new objective.
6. The two diagnostic test scenes are not a blind final test.

## Next validation gate

Before drawing performance conclusions, run:

1. Longer synthetic controls, including pair-only, pair-plus-composition, and pair-plus-graph-focal ablations.
2. Real 23/2 training with local or multi-scale image features, not only globally pooled random features.
3. Per-scene and aggregate pair metrics on the same 40-frame diagnostic scope.
4. Blind validation or training-scene cross-validation before treating the selected checkpoint as a final model.
4. Shuffled-order and direct-focal-regression controls.
5. Only after focal validation: generate intrinsics and run matched-iteration 7DGS training.

# Focal QKV-TTT long-run validation

This report uses only the five validation scenes. The five final-test scenes, including `070` and `523`, remain reserved.

## Best validation checkpoint

| Model | Steps | Median | R@10% | Shape RMSE | Shape corr | Delta RMSE | Delta corr |
|---|---:|---:|---:|---:|---:|---:|---:|
| gru | 3000 | 12.81% | 43.00% | 0.3715 | 0.7541 | 0.1390 | 0.0840 |
| qkv | 3000 | 10.44% | 49.17% | 0.3650 | 0.7633 | 0.1384 | 0.1318 |
| ttt | 3000 | 12.14% | 45.42% | 0.3630 | 0.7657 | 0.1458 | 0.1214 |
| gru | 30000 | 12.00% | 43.92% | 0.3358 | 0.7956 | 0.1423 | 0.0805 |
| qkv | 30000 | 11.23% | 47.33% | 0.3304 | 0.8004 | 0.1472 | 0.1399 |
| ttt | 30000 | 11.06% | 48.33% | 0.3387 | 0.7968 | 0.1410 | 0.2250 |

## Interpretation

The 30,000-step runs are fresh runs with a 30,000-step cosine schedule; they
are not continuations of the 3,000-step checkpoints. All three models remain
finite and exactly first-frame anchored. The final-test scenes were not read.

**Longer training does not produce a TTT advantage on this pilot.** Plain QKV
has the best best-checkpoint median error (11.23%), R@10% (47.33%), shape RMSE
(0.3304), and shape correlation (0.8004). TTT-QKV is close on median error
(11.06%) and R@10% (48.33%), but its shape RMSE is worse (0.3387 versus
0.3304). TTT has the best delta correlation at its selected checkpoint
(0.2250 versus 0.1399), but also a worse shuffled-order median error
(13.04% versus 12.35%). This is not a consistent win across metrics.

The learning curves show overfitting rather than useful late convergence:

| Model | Best step | Best median | Final median | Final R@10% | Final shape RMSE |
|---|---:|---:|---:|---:|---:|
| GRU | 4,500 | 12.00% | 14.12% | 38.17% | 0.3641 |
| Plain QKV | 500 | 11.23% | 17.88% | 36.42% | 0.4343 |
| TTT-QKV | 500 | 11.06% | 16.67% | 37.92% | 0.4069 |

Training loss continues to fall while validation error rises. The best
checkpoint for every 30,000-step model occurs by step 4,500. Therefore the
negative result is not explained by an excessively short cosine schedule.

TTT's inner objective is also not well behaved. Its logged inner loss grows
from 15.87 at step 500 to 69,394.08 at step 30,000, while the fast-weight
delta grows from 0.000344 to 0.002597. The learned inner learning rate remains
positive (0.0749 at step 30,000). Gradient clipping prevents numerical
explosion, but it does not make the inner regression objective useful. The
outer focal loss can decrease even while the inner objective deteriorates.

### Feasibility conclusion

The current implementation is **trainable but not validated as beneficial**.
It does not beat plain QKV or GRU consistently, and its inner-update objective
shows instability. This rules out immediate scale-up or 7DGS integration of
this exact configuration; it does not rule out the broader RoboTTT-inspired
idea. The conclusion is limited to the current random-initialization encoder,
learned value head, 16-frame windows, and absence of geometric pair values,
confidence supervision, and TBPTT.

The next gate is a revised model, not more steps on the same configuration:
use a verified pretrained encoder, geometric pair values where matching is
reliable, confidence supervision, and a stable inner objective. A revised TTT
model must beat both GRU and plain QKV on held-out validation scenes before the
final-test scenes are opened or predictions are passed to 7DGS.

## Selected learning-curve points

### gru, 3,000 steps

| Step | Loss | LR | Median | R@10% | Shape RMSE | Shape corr | Delta RMSE | Delta corr |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.003562 | 0.00280909 | 15.47% | 35.58% | 0.3523 | 0.7754 | 0.1361 | 0.1099 |
| 1,000 | 0.002655 | 0.0022875 | 12.97% | 40.50% | 0.3625 | 0.7612 | 0.1396 | 0.0986 |
| 3,000 | 0.000392 | 0.00015 | 14.85% | 36.75% | 0.3639 | 0.7591 | 0.1441 | 0.0620 |

### qkv, 3,000 steps

| Step | Loss | LR | Median | R@10% | Shape RMSE | Shape corr | Delta RMSE | Delta corr |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.008014 | 0.00280909 | 11.12% | 46.50% | 0.3875 | 0.7453 | 0.1518 | 0.1279 |
| 1,000 | 0.004677 | 0.0022875 | 13.88% | 42.67% | 0.3762 | 0.7639 | 0.1669 | 0.1735 |
| 3,000 | 0.000997 | 0.00015 | 15.38% | 39.00% | 0.3584 | 0.7860 | 0.1633 | 0.2169 |

### ttt, 3,000 steps

| Step | Loss | LR | Median | R@10% | Shape RMSE | Shape corr | Delta RMSE | Delta corr |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.004155 | 0.00280909 | 12.14% | 45.42% | 0.3630 | 0.7657 | 0.1458 | 0.1214 |
| 1,000 | 0.004106 | 0.0022875 | 13.61% | 41.25% | 0.4258 | 0.7105 | 0.1694 | 0.0964 |
| 3,000 | 0.001091 | 0.00015 | 14.46% | 37.50% | 0.4516 | 0.6998 | 0.1818 | 0.0818 |

### gru, 30,000 steps

| Step | Loss | LR | Median | R@10% | Shape RMSE | Shape corr | Delta RMSE | Delta corr |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.003619 | 0.00299805 | 13.56% | 40.00% | 0.3421 | 0.7921 | 0.1368 | 0.1482 |
| 1,000 | 0.004505 | 0.00299219 | 13.18% | 41.42% | 0.3510 | 0.7755 | 0.1365 | 0.1351 |
| 3,000 | 0.001602 | 0.00293026 | 13.00% | 42.58% | 0.3297 | 0.8008 | 0.1375 | 0.0986 |
| 5,000 | 0.001479 | 0.00280909 | 13.08% | 42.33% | 0.3311 | 0.7978 | 0.1438 | 0.0653 |
| 10,000 | 0.000535 | 0.0022875 | 13.76% | 39.58% | 0.3491 | 0.7768 | 0.1440 | 0.0501 |
| 15,000 | 0.000526 | 0.001575 | 13.64% | 39.67% | 0.3489 | 0.7789 | 0.1440 | 0.0634 |
| 20,000 | 0.000139 | 0.0008625 | 13.91% | 37.42% | 0.3577 | 0.7660 | 0.1470 | 0.0347 |
| 25,000 | 0.000087 | 0.000340914 | 14.00% | 37.50% | 0.3614 | 0.7625 | 0.1484 | 0.0330 |
| 30,000 | 0.000089 | 0.00015 | 14.12% | 38.17% | 0.3641 | 0.7606 | 0.1486 | 0.0368 |

### qkv, 30,000 steps

| Step | Loss | LR | Median | R@10% | Shape RMSE | Shape corr | Delta RMSE | Delta corr |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.008292 | 0.00299805 | 11.23% | 47.33% | 0.3304 | 0.8004 | 0.1472 | 0.1399 |
| 1,000 | 0.006272 | 0.00299219 | 12.62% | 43.92% | 0.3902 | 0.7514 | 0.1702 | 0.1722 |
| 3,000 | 0.002583 | 0.00293026 | 13.70% | 40.83% | 0.3714 | 0.7673 | 0.1716 | 0.1374 |
| 5,000 | 0.002591 | 0.00280909 | 13.73% | 41.50% | 0.3820 | 0.7599 | 0.1830 | 0.1772 |
| 10,000 | 0.001216 | 0.0022875 | 14.09% | 41.83% | 0.3528 | 0.7809 | 0.1750 | 0.1839 |
| 15,000 | 0.001417 | 0.001575 | 15.40% | 38.58% | 0.3755 | 0.7655 | 0.1869 | 0.1887 |
| 20,000 | 0.000460 | 0.0008625 | 17.02% | 36.92% | 0.4062 | 0.7340 | 0.1980 | 0.1603 |
| 25,000 | 0.000201 | 0.000340914 | 17.46% | 36.58% | 0.4226 | 0.7172 | 0.1989 | 0.1470 |
| 30,000 | 0.000127 | 0.00015 | 17.88% | 36.42% | 0.4343 | 0.7057 | 0.2026 | 0.1346 |

### ttt, 30,000 steps

| Step | Loss | LR | Median | R@10% | Shape RMSE | Shape corr | Delta RMSE | Delta corr |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 0.006573 | 0.00299805 | 11.06% | 48.33% | 0.3387 | 0.7968 | 0.1410 | 0.2250 |
| 1,000 | 0.005046 | 0.00299219 | 12.99% | 42.67% | 0.3695 | 0.7632 | 0.1598 | 0.1215 |
| 3,000 | 0.003283 | 0.00293026 | 13.15% | 41.58% | 0.3900 | 0.7656 | 0.1704 | 0.1575 |
| 5,000 | 0.003676 | 0.00280909 | 13.47% | 41.50% | 0.3528 | 0.7768 | 0.1693 | 0.1250 |
| 10,000 | 0.002098 | 0.0022875 | 14.91% | 39.25% | 0.4302 | 0.7162 | 0.1960 | 0.0835 |
| 15,000 | 0.001205 | 0.001575 | 14.37% | 39.17% | 0.3937 | 0.7405 | 0.1803 | 0.1023 |
| 20,000 | 0.000529 | 0.0008625 | 15.13% | 40.08% | 0.3945 | 0.7335 | 0.1862 | 0.0768 |
| 25,000 | 0.000190 | 0.000340914 | 15.95% | 38.08% | 0.4007 | 0.7299 | 0.1937 | 0.0691 |
| 30,000 | 0.000146 | 0.00015 | 16.67% | 37.92% | 0.4069 | 0.7233 | 0.1949 | 0.0621 |

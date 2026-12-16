# 实验 B/C/D：offset oracle、spline oracle 与 PSF 元数据审计

日期：2026-12-14

## 0. 隔离与诊断性质

- 生产 `data_influx/feature_focal_trend.py` 未修改，SHA-256 仍为 `4874420beccad43fcc5ba44e3fba9d165c5db23e096a4429ca41b8bcdcf27ef4`。
- B/C/D 均为独立诊断脚本，不进入可部署 Feature 流程。
- B 和 C 使用 GT，因此是 oracle 上界/近似下界，不是可部署方法。
- D 只做元数据与描述性频谱统计，不把相关性当作焦距观测。

## 1. 实验 B：只修复 component offset

### 实施策略

- 冻结历史 Feature prior 的完整图拓扑、pair 和 baseline `g`。
- 对每个非锚定分量，把其 baseline 均值 log 误差作为 offset，并用 GT 均值 offset 替换。
- 锚定分量保持 `g_0=0`，不把它的均值误差当作可自由移动的 offset。
- 保持每个非锚定分量内部的 centered shape 不变。
- control：所有非锚定分量的 centered shape 最大变化为 `8.88e-16`（070）和 `2.66e-15`（523）。

### 结果

| 指标 | 070 baseline | 070 B oracle | 523 baseline | 523 B oracle |
|---|---:|---:|---:|---:|
| shape RMSE | 0.305630 | 0.204814 | 0.245004 | 0.073783 |
| shape corr | 0.896815 | 0.953390 | 0.907126 | 0.991807 |
| anchored median | 18.1242% | 13.9944% | 9.1846% | 3.3382% |
| R@10 | 34.09% | 42.27% | 54.09% | 82.73% |
| mean abs log | 0.240275 | 0.158851 | 0.175262 | 0.051130 |
| P90 abs log | 0.531719 | 0.335223 | 0.458254 | 0.128742 |
| max abs log | 0.801684 | 0.433610 | 0.593956 | 0.280042 |

B oracle 后，offset 平方误差占比降至：

- 070：`0.0172%`
- 523：`0.00244%`

剩余误差几乎全部是分量内 shape。

### 解释

- 523 的主要问题确实是 component offset：只修复 offset 就把 anchored median 从 `9.18%` 降到 `3.34%`，R@10 从 `54.09%` 提到 `82.73%`。
- 070 的 offset 修复收益有限：anchored median 仅从 `18.12%` 降到 `13.99%`，因为其 baseline 平方误差中 shape 占 `43.39%`，offset 占 `56.61%`，且锚定分量内部仍有较大 shape 误差。
- B 是“只解决 offset”的最大收益上界；它没有证明现有图像中存在可恢复这些 offset 的独立证据。
- 结果文件：`experiment_b_gt_component_offset_oracle/{070,523}.json`。

## 2. 实验 C：GT 轨迹的低维样条近似下界

### 实施策略

- 直接对 GT anchored log-focal 曲线拟合均匀节点自然三次样条。
- 控制值取节点处的 GT 值，因此这是“给定节点布局”的 oracle，不是最优节点布局。
- 节点数：`3,4,5,6,8,10,12,16,20,24,30`。
- 报告 log-RMSE、max error、anchored median、R@10。

### 关键结果

| knots | 070 log-RMSE | 070 R@10 | 523 log-RMSE | 523 R@10 |
|---:|---:|---:|---:|---:|
| 3 | 0.9090 | 9.09% | 0.7022 | 16.36% |
| 5 | 0.5277 | 21.82% | 0.6123 | 20.45% |
| 8 | 0.5150 | 22.27% | 0.5320 | 24.09% |
| 12 | 0.3677 | 41.36% | 0.3249 | 48.18% |
| 16 | 0.3087 | 51.82% | 0.1931 | 63.18% |
| 20 | 0.1681 | 64.55% | 0.1355 | 74.55% |
| 24 | 0.1706 | 73.64% | 0.0947 | 85.00% |
| 30 | 0.1181 | 83.64% | 0.0714 | 88.18% |

### 解释

- 固定 3–5 个全局样条控制点严重不足以表达真实轨迹。
- 即使控制值直接来自 GT，12 个节点时 070/523 的 log-RMSE 仍为 `0.3677/0.3249`。
- 20 个节点才达到 `0.1681/0.1355`，30 个节点为 `0.1181/0.0714`。
- GT 相邻差分标准差为 `0.0977/0.0790`，二阶差分标准差为 `0.0514/0.0365`，轨迹包含快速变焦和拐点。
- 因此“固定低维全局样条 + EKF/PLL”不能作为当前数据上的根本解法；若使用样条，需要自适应/分段节点或更高维参数化。
- 结果文件：`experiment_c_gt_spline_oracle/{070,523}.json`。

## 3. 实验 D：PSF/频谱通道审计

### 3.1 元数据

两个场景的 `camview/*.npz` 都只有：

`K, T, HW, focus_distance, focal_length, LFL, CFL`

明确没有：

- aperture / f-number / f-stop
- depth / per-pixel depth
- motion blur / exposure / shutter

焦距与元数据关系：

- 070：`corr(fx, focus_distance)=0.0272`，`corr(fx, CFL)=1.0000`，`CFL/LFL` 范围 `1.0021–3.4939`。
- 523：`corr(fx, focus_distance)=0.3650`，`corr(fx, CFL)=1.0000`，`CFL/LFL` 范围 `1.0031–1.1700`。

### 3.2 频谱/梯度相关性

| 统计量 | 070 corr(log f) | 070 diff corr | 523 corr(log f) | 523 diff corr |
|---|---:|---:|---:|---:|
| Laplacian variance | -0.5365 | +0.2360 | -0.7526 | -0.6451 |
| mean gradient | -0.6653 | +0.1951 | -0.7943 | -0.6414 |
| high-gradient mean | -0.7628 | -0.1223 | -0.7901 | -0.6422 |
| HF energy ratio | -0.6509 | -0.0077 | -0.2766 | -0.4256 |
| image mean | +0.4357 | +0.3600 | -0.2178 | -0.0538 |
| image std | -0.5387 | -0.2812 | -0.6558 | -0.4458 |

### 3.3 结论

- 原始频谱统计与 log-focal 有中强负相关，但一阶差分相关性在两个场景不一致，说明慢速内容/场景漂移可能贡献了原始相关。
- 当前元数据不足以计算 defocus circle of confusion：缺少光圈和深度，只有 focus distance 不够。
- 也没有运动模糊元数据，无法分离 motion blur 与 defocus。
- 频谱统计同时受纹理、内容、曝光、压缩、分辨率、后处理、对焦和运动模糊影响。
- 因此 D 路线目前不能作为独立焦距观测接入因子图；只能作为待验证的辅助特征。
- 结果文件：`experiment_d_metadata_spectral_audit/{070,523}.json`。

## 4. B/C/D 联合结论

1. **523 的 offset 问题有明确上界收益**：B oracle 把 median 降到 `3.34%`、R@10 提到 `82.73%`。下一步应聚焦跨分量 offset 的独立证据，而不是继续微调 pair matcher。
2. **070 不是单纯 offset 问题**：B oracle 后 median 仍为 `13.99%`，shape 误差占 `99.98%`。需要同时改善分量内 pair-ratio/shape。
3. **固定低维样条不成立**：C 证明即使使用 GT 控制值，3–5 个节点也不足以表达轨迹；需要自适应/分段样条或更高维参数化。
4. **PSF 路线尚不可验证**：D 缺少 aperture、depth、motion blur 元数据，频谱相关性不能识别焦距。
5. 推荐顺序：先寻找 523 跨分量 offset 的独立观测；对 070 同时改善 pair-ratio 精度；样条只作为自适应时间参数化；PSF 在补齐元数据或设计受控合成实验前暂不接入。

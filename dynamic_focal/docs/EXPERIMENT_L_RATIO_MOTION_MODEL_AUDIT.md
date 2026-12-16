# 实验 L：ratio motion model 审计

日期：2026-12-15  
状态：已完成。生产 Feature 代码未修改。

## 1. 问题与隔离方式

本实验只替换“同一批 SIFT correspondences 如何变成 pair log-ratio”的运动模型，不改变：

- SIFT 特征与 Lowe/BFMatcher 对应点；
- 历史 accepted pair 集合；
- 图积分器、曲率先验、首帧锚定和断开图处理；
- 所有验收阈值。

比较模型：

- M0：production scale + translation，已知旋转由 pose 补偿；
- M1：similarity，额外估计小旋转；
- M2：full affine，尺度定义为 `sqrt(det A)`；
- M3：homography，尺度仅定义为 `h22=1` 归一化后的 `sqrt(h00*h11)`。

GT focal 只用于拟合后的误差评估，不参与匹配、拟合、筛选或参数选择。

## 2. 控制实验

### 2.1 Production control

070 与 523 均通过四层 control：

| 检查 | 070 | 523 |
|---|---:|---:|
| accepted pair 集合 | 相同 | 相同 |
| graph components/largest/isolated | 相同 | 相同 |
| pair log-ratio 最大差 | 0 | 0 |
| diagnostic 最大差 | `4.44e-16` | `8.88e-16` |
| 最终 `g` 最大差 | `6.24e-10` | `2.19e-11` |

因此后续模型差异不是由 M0 实现偏差造成的。

### 2.2 合成正控制

使用 600 个已知对应点，主点故意偏离图像中心，测试 ratio 为 `0.55/1.0/1.35/2.4`：

- pure zoom；
- zoom + translation；
- zoom + rotation；
- 非平面 3D：已知深度 `2.5–5.5`，相机沿 x 平移 `0.22`，同时改变焦距。

结果：

1. M0/M1/M2 在 pure zoom、zoom+translation、zoom+rotation 的 12 个精确几何 case 中，log-ratio 误差均 `<1e-5`。
2. M0 在全部 12 个 case 中均被接受。
3. M1 在全部 12 个 case 中均被接受。
4. M2 的 ratio 正确，但在 4 个 zoom+rotation case 中因 coverage 验收未被接受。这是验收规则与精确几何正确性的区别，不能把“ratio 正确”写成“边被接受”。
5. M3 的精确几何接受不稳定：12 个 case 中仅 5 个被接受。homography 对纯变焦存在尺度/射影项冗余，`sqrt(h00*h11)` 不是可辨识的物理焦距比；当前未归一化初始化也不稳定。因此 M3 只能作为诊断，不应作为 production 替换方案。
6. 非平面 3D 的 M0/M1/M2 log-ratio 绝对误差约 `0.061–0.063`，且全部被拒绝。这说明当前模型不会把明显非单应运动当成可靠焦距边。
7. 打乱对应点和空间聚类局部离群两个负控制中，M0–M3 全部被拒绝。

### 2.3 旋转补偿敏感性

固定 zoom+rotation，ratio=`1.35`，仅给已知旋转补偿加入 `-0.04/0/+0.04 rad` 误差：

- M0 log-ratio 误差：`0.000690 / ~0 / 0.002795`；
- M1/M2 误差约 `1e-12` 或更小；
- M3 误差：`0.000800 / ~0 / 0.000800`。

M1/M2 对旋转补偿误差更稳健，但这没有转化为真实数据上的最终曲线收益。

## 3. 真实数据结果

### 3.1 Pair ratio

| 场景 | 模型 | accepted | median abs log-ratio | p90 abs | RMSE | R@10 |
|---|---|---:|---:|---:|---:|---:|
| 070 | M0 | 185 | 0.013927 | 0.027719 | 0.027349 | 100% |
| 070 | M1 | 184 | 0.014116 | — | 0.027368 | — |
| 070 | M2 | 153 | 0.012092 | — | 0.016093 | — |
| 070 | M3 | 35 | 0.020947 | — | 0.021812 | — |
| 523 | M0 | 188 | 0.007434 | 0.021462 | 0.018298 | 100% |
| 523 | M1 | 183 | 0.007402 | — | 0.018647 | — |
| 523 | M2 | 118 | 0.005251 | — | 0.011244 | — |
| 523 | M3 | 4 | 0.007979 | — | 0.010750 | — |

M2 在各自 accepted pair 子集上降低了 pair ratio error，但 accepted pair 数大幅下降。M3 的 accepted 子集过小，不能代表全序列。

### 3.2 图与最终曲线

| 场景 | 模型 | components | largest | isolated | anchored median | R@10 | shape RMSE | shape corr |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 070 | M0 | 35 | 66 | 30 | 0.181242 | 0.340909 | 0.305630 | 0.896815 |
| 070 | M1 | 36 | 66 | 31 | 0.231589 | 0.268182 | 0.388398 | 0.821319 |
| 070 | M2 | 67 | 41 | 58 | 0.788929 | 0.154545 | 1.111907 | 0.029410 |
| 070 | M3 | 185 | 22 | 176 | 0.945407 | 0.063636 | 2.119028 | -0.150139 |
| 523 | M0 | 32 | 71 | 21 | 0.091846 | 0.540909 | 0.245004 | 0.907126 |
| 523 | M1 | 37 | 56 | 26 | 0.093347 | 0.536364 | 0.250010 | 0.902797 |
| 523 | M2 | 102 | 19 | 89 | 0.274213 | 0.295455 | 3.285998 | 0.441477 |
| 523 | M3 | 216 | 3 | 214 | 无效 | 无效 | 无效 | 无效 |

523 的 M3 使首帧孤立，脚本明确记录 `frame_zero_isolated_no_absolute_gauge`，没有伪造绝对焦距曲线。

## 4. 结论

1. **不支持直接替换 production motion model。** M2/M3 在 accepted pair 子集上的 ratio 更准，但同时打碎图；最终 anchored curve 明显恶化。
2. **M1 没有收益。** 它略微改变 pair 和连通性，但 070/523 最终曲线均未超过 M0。
3. **M3 不是当前可行的焦距比模型。** homography 没有唯一物理焦距比标量，精确控制也暴露初始化和验收不稳定。
4. **当前瓶颈不只是 motion model 表达力。** 更灵活模型会接受更少边，说明对应点/几何一致性仍是关键；继续放宽模型或阈值可能进一步破坏图。
5. **下一步应优先升级产生 ratio 的 matcher，而不是改图积分。** 这正好进入实验 K：LightGlue learned matcher。

## 5. 产物

- `experiment_l_ratio_motion_model_audit.py`
- `experiment_l_synthetic_controls.py`
- `experiment_l_ratio_motion_model_audit/070.json`
- `experiment_l_ratio_motion_model_audit/523.json`
- `experiment_l_ratio_motion_model_audit/synthetic_controls.json`

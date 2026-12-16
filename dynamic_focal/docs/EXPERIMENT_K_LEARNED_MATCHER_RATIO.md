# 实验 K：LightGlue learned matcher 相对焦距比

日期：2026-12-15  
状态：**结果无效（实现与声明不一致）**。生产 `feature_focal_trend.py` 未修改。

> **有效性更正（2026-12-15）**：本报告原文声称使用了 RootSIFT，但实际 K 实现
> 使用的是原始 SIFT descriptor，未执行 RootSIFT 变换。LightGlue 的 SIFT 预训练
> 期望 RootSIFT，因此下文所有 LightGlue + SIFT 数值都只是 raw-descriptor
> 诊断，**不能作为支持或否定 LightGlue + SIFT 的证据**。原始 JSON 和日志保留，
> 不修改数值、不重新解释为有效实验。SIFT control 的数值复现仍然有效。

## 1. 问题与隔离方式

本实验只替换产生点对应的 matcher，不改变：

- SIFT keypoint 提取；
- `fit_pair_zoom` 的 scale + translation 模型、RANSAC 初始化、鲁棒损失和接受条件；
- 图积分器、边权、曲率先验、首帧锚定和断开图处理；
- GT 评估协议。

比较两个 backend：

1. `sift_control`：production BFMatcher + Lowe ratio；
2. `lightglue_sift`：同一批 production SIFT keypoint，LightGlue 重新匹配。

LightGlue 使用本地 Kornia 0.8.2 和官方
`/home/visjiao/.cache/torch/hub/checkpoints/sift_lightglue_v0-1_arxiv.pth`。
为匹配官方 SIFT 预训练输入，对 production descriptor 的副本做 RootSIFT；
`scales = kp.size`，`oris = deg2rad(kp.angle)`，使用原图全分辨率坐标，不 resize。
LightGlue confidence 只作为 `fit_pair_zoom` 的逐点权重，不直接替代几何 inlier
判定。第一轮没有调阈值，也没有使用 GT 筛选 matches、选择帧对或参数。

两套协议：

- **K1**：冻结历史 accepted pairs，只重新匹配，评估同一批 pair 上的匹配和 ratio 差异。
- **K2**：复现 production adjacent-first gap schedule，评估图连通性和最终曲线。

## 2. 控制实验

### 2.1 SIFT production control

070 和 523 的 SIFT K1/K2 均通过 control：

| 检查 | 070 | 523 |
|---|---:|---:|
| accepted pair 集合 | 相同 | 相同 |
| graph components/largest/isolated | 相同 | 相同 |
| pair log-ratio 最大差 | 0 | 0 |
| 最终 `g` 最大差 | 0 | 0 |

因此后续差异来自 matcher，而不是控制组实现偏差。

### 2.2 Synthetic pure-zoom 正控制

80 帧、79 条 adjacent pairs：

| 指标 | SIFT control | LightGlue + SIFT |
|---|---:|---:|
| accepted | 79/79 | 79/79 |
| components / largest / isolated | 1 / 80 / 0 | 1 / 80 / 0 |
| median matches | 3456 | 73 |
| median inliers | 3441 | 72 |
| median inlier ratio | 0.985755 | 0.976471 |
| median reprojection error | 0.047903 | 0.068232 |
| median coverage | 0.078259 | 0.078067 |
| pair log-ratio median abs | 0.000021614 | 0.000179598 |
| pair log-ratio RMSE | 0.000606474 | 0.000668671 |
| shape RMSE | 0.009579 | 0.007359 |
| shape correlation | 0.999903 | 0.999947 |
| anchored median error | 0.000156 | 0.002780 |
| R@10 | 100% | 100% |

LightGlue 的 matches 少约 47 倍，但仍保持全部 adjacent pairs 被接受和图连通。
它的 shape RMSE 略好，anchored median 略差；两者都保持正控制有效。这个结果
只能证明 LightGlue 在简单纯缩放上可用，不能外推到真实场景。

## 3. 真实数据：匹配、接受与图

### 3.1 K1：冻结历史 accepted pairs

| 场景 | backend | attempted | accepted | median matches | median inliers | median inlier ratio | median error | median coverage |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 070 | SIFT | 185 | 185 | 983 | 547 | 0.608794 | 1.298280 | 0.042140 |
| 070 | LightGlue | 185 | 141 | 39 | 20 | 0.533333 | 1.291671 | 0.038501 |
| 523 | SIFT | 188 | 188 | 538 | 305 | 0.554596 | 1.540096 | 0.047132 |
| 523 | LightGlue | 188 | 54 | 26.5 | 15 | 0.637037 | 1.394259 | 0.034566 |

LightGlue 在 070 丢失 44 条历史边，在 523 丢失 134 条。523 的失败更严重：
188 条历史边中只有 54 条仍能通过完全相同的几何验收。

### 3.2 K2：production gap schedule

| 场景 | backend | attempted | accepted | components | largest | isolated | cycle rank |
|---|---|---:|---:|---:|---:|---:|---:|
| 070 | SIFT | 950 | 185 | 35 | 66 | 30 | 0 |
| 070 | LightGlue | 1200 | 143 | 77 | 30 | 60 | 0 |
| 523 | SIFT | 1019 | 188 | 32 | 71 | 21 | 0 |
| 523 | LightGlue | 1200 | 58 | 162 | 11 | 138 | 0 |

LightGlue 没有解决原 Feature 图的断开问题，反而显著打碎图：

- 070：35 → 77 components，largest 66 → 30，isolated 30 → 60；
- 523：32 → 162 components，largest 71 → 11，isolated 21 → 138。

两个场景的 LightGlue accepted graph 都是森林，cycle rank 仍为 0。

### 3.3 跨原 Feature 分量连接

| 场景 | 协议 | accepted cross-baseline edges | new cross-baseline edges | newly connected baseline frame pairs |
|---|---|---:|---:|---:|
| 070 | K1 | 0 | 0 | 0 |
| 070 | K2 | 0 | 0 | 0 |
| 523 | K1 | 0 | 0 | 0 |
| 523 | K2 | 0 | 0 | 0 |

LightGlue 没有提供任何连接原 Feature 分量的新边。它新增的少量 pair 也在原分量
内部，不能解决 component offset。

## 4. Pair ratio：全 accepted 子集与共同 accepted pairs

### 4.1 全 accepted 子集

| 场景 | 协议 | backend | accepted | median abs log-ratio | p90 abs | RMSE | R@10 |
|---|---|---|---:|---:|---:|---:|---:|
| 070 | K1 | SIFT | 185 | 0.013927 | 0.027719 | 0.027349 | 100% |
| 070 | K1 | LightGlue | 141 | 0.012449 | 0.027526 | 0.016314 | 100% |
| 070 | K2 | SIFT | 185 | 0.013927 | 0.027719 | 0.027349 | 100% |
| 070 | K2 | LightGlue | 143 | 0.012449 | 0.027745 | 0.016896 | 100% |
| 523 | K1 | SIFT | 188 | 0.007434 | 0.021462 | 0.018298 | 100% |
| 523 | K1 | LightGlue | 54 | 0.008656 | 0.021405 | 0.012858 | 100% |
| 523 | K2 | SIFT | 188 | 0.007434 | 0.021462 | 0.018298 | 100% |
| 523 | K2 | LightGlue | 58 | 0.006538 | 0.019793 | 0.012441 | 100% |

表面上看，LightGlue 在 070 和 523 K2 上降低了 accepted pair 的中位数或 RMSE。
但 accepted pair 集合已经改变，不能把这种子集统计直接解释为 matcher 更准。

### 4.2 同一批共同 accepted pairs 的配对比较

| 场景 | 协议 | common | lost | gained | SIFT median abs | LightGlue median abs | SIFT RMSE | LightGlue RMSE | LightGlue 更准比例 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 070 | K1 | 141 | 44 | 0 | 0.000002666 | 0.002867247 | 0.000610099 | 0.004887815 | 0.709% |
| 070 | K2 | 141 | 44 | 2 | 0.000002666 | 0.002867247 | 0.000610099 | 0.004887815 | 0.709% |
| 523 | K1 | 54 | 134 | 0 | 0.000005574 | 0.001791194 | 0.000163299 | 0.004002404 | 1.852% |
| 523 | K2 | 54 | 134 | 4 | 0.000005574 | 0.001791194 | 0.000163299 | 0.004002404 | 1.852% |

在共同 accepted pairs 上，LightGlue 的 ratio 明显更差，而且只有极少数 pair 更准。
070 的 K2 新增 `(17,19)`、`(18,20)`；523 的 K2 新增 `(13,14)`、`(45,49)`、
`(48,51)`、`(197,199)`。这些新增边都没有跨原 Feature 分量。

共同 pairs 上，LightGlue 的 matches 和 inliers 也大幅减少：

| 场景 | median matches SIFT → LightGlue | median inliers SIFT → LightGlue | median inlier ratio SIFT → LightGlue | median coverage SIFT → LightGlue |
|---|---:|---:|---:|---:|
| 070 | 1011 → 39 | 641 → 20 | 0.651801 → 0.533333 | 0.042942 → 0.038501 |
| 523 | 607 → 26.5 | 387 → 15 | 0.648436 → 0.637037 | 0.039967 → 0.034566 |

## 5. 最终曲线与误差分解

### 5.1 070

| 协议 | backend | anchored median | R@10 | shape RMSE | shape corr | shape RMSE（分量内） | offset RMSE | offset 平方误差占比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| K1 | SIFT | 0.181242 | 34.09% | 0.305630 | 0.896815 | 0.205786 | 0.235032 | 56.61% |
| K1 | LightGlue | 0.462782 | 4.09% | 0.425943 | 0.803557 | 0.054312 | 0.795298 | 99.54% |
| K2 | SIFT | 0.181242 | 34.09% | 0.305630 | 0.896815 | 0.205786 | 0.235032 | 56.61% |
| K2 | LightGlue | 0.483702 | 4.09% | 0.429101 | 0.801993 | 0.057199 | 0.828330 | 99.53% |

LightGlue 的分量内 shape 反而更平滑，但这是图碎裂后的结果：更多帧成为孤立帧，
分量内误差被摊薄。全局 anchored 误差和 offset 误差急剧恶化，不能把分量内
shape 改善当作焦距学习成功。

### 5.2 523

| 协议 | backend | anchored median | R@10 | shape RMSE | shape corr |
|---|---|---:|---:|---:|---:|
| K1 | SIFT | 0.091846 | 54.09% | 0.245004 | 0.907126 |
| K1 | LightGlue | 无效 | 无效 | 无效 | 无效 |
| K2 | SIFT | 0.091846 | 54.09% | 0.245004 | 0.907126 |
| K2 | LightGlue | 无效 | 无效 | 无效 | 无效 |

523 的 LightGlue K1/K2 都使首帧孤立，脚本明确记录
`frame_zero_isolated_no_absolute_gauge`，没有伪造绝对焦距曲线。

## 6. 失败诊断

1. **对应点数量骤减是直接原因。** LightGlue 在真实场景只返回约 26–39 个 matches，
   远少于 SIFT 的数百至上千个。大量 pair 因 `<12 matches` 或几何验收失败而被拒绝。
2. **不是单纯阈值太严。** 第一轮完全复用 production 阈值；共同 accepted pairs 上
   LightGlue 的 ratio 也更差，说明问题在对应点/匹配分布，而不只是接受规则。
3. **没有新增跨分量证据。** 两个场景、两套协议的 cross-baseline component edges
   都是 0，因此不可能改善 offset。
4. **全 accepted pair 的统计存在幸存者偏差。** LightGlue 拒绝了大量原本可靠的
   SIFT 边，留下的子集看似中位数或 RMSE 更好；共同 pairs 的配对比较揭示真实退化。
5. **图碎裂会制造虚假的 shape 改善。** 070 的分量内 shape RMSE 从 0.205786 降到
   0.054312，但 offset RMSE 从 0.235032 升到 0.795298，最终 anchored 指标严重恶化。
6. **synthetic 正控制不能覆盖真实场景的失败模式。** 纯缩放中 LightGlue 保持连通，
   但真实场景的模糊、重复内容、动态内容和较大帧间变化导致 matches 大量丢失。

## 7. 结论与建议

**本轮 raw-descriptor LightGlue 诊断不接入生产 Feature 流程；由于输入适配错误，
本轮结果也不能用于否定正确 RootSIFT 版本的 LightGlue + SIFT。**

- synthetic：正控制通过，但没有显示相对 SIFT 的全面优势；
- 070：最终 anchored median `0.181242 → 0.483702`，R@10 `34.09% → 4.09%`；
- 523：首帧孤立，无法形成有效绝对焦距曲线；
- 两个场景都没有新增跨原 Feature 分量的边；
- 共同 accepted pairs 上 LightGlue 更准的比例仅约 `0.7%–1.9%`。

因此，“升级产生 ratio 的 matcher”这一方向不能被本轮结果支持。更具体地说，
失败不是 motion model 或图积分器造成的，而是 LightGlue 在当前真实数据上没有
提供足够多、足够可靠且能跨分量的对应点。

后续若继续 learned matcher 路线，应优先解决对应点数量与跨分量覆盖，而不是继续
调低验收阈值。可考虑的独立后续实验是 LightGlue + SuperPoint、RoMa/MASt3R 稠密
匹配，或对 LightGlue 输出做图像侧几何诊断；这些都必须重新跑 K1/K2 和 production
control，不能把本轮结果外推为所有 learned matcher 都无效。

## 8. 产物

- `experiment_k_learned_matcher_ratio.py`
- `experiment_k_learned_matcher_ratio/synthetic.json`
- `experiment_k_learned_matcher_ratio/070.json`
- `experiment_k_learned_matcher_ratio/523.json`
- 日志：`/tmp/k_synthetic4.log`、`/tmp/k_070_2.log`、`/tmp/k_523_2.log`

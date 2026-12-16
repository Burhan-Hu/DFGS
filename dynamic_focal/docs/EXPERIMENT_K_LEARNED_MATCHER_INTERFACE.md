# Learned Matcher 隔离实验接口设计

日期：2026-12-15

状态：**K 实现结果无效（raw SIFT / RootSIFT 不一致）**。生产
`feature_focal_trend.py` 保持不变。

> **有效性更正（2026-12-15）**：原文“已核实并实施 RootSIFT”的说明与实际代码
> 不符。K 实际把原始 SIFT descriptor 直接交给 LightGlue，没有执行 RootSIFT。
> 因此 `EXPERIMENT_K_LEARNED_MATCHER_RATIO.md` 和 K JSON 中的 LightGlue 数值
> 仅是 raw-descriptor 诊断，不能作为 LightGlue + SIFT 的有效证据。下文保留原
> 接口设计与历史实施记录，但其中声称已实施 RootSIFT 的部分以本更正为准。

## 1. 目标与边界

只替换“产生点对应”的部件，不改变焦距模型、帧图积分、首帧锚定和评估协议：

```text
图像 -> 特征/匹配 -> (p0, p1, score) -> fit_pair_zoom -> integrate_curve -> evaluate
```

本实验回答：在相同帧对和相同 ratio 拟合器下，LightGlue 等 learned matcher
能否提供更多可靠对应，改善分量内 shape，或连接原本断开的 Feature 分量。

本实验不回答：learned matcher 能否单独解决所有 component offset。A/B 已表明
offset 是独立的全局瓶颈；只有新增边真正连接原分量时，才可能改善 offset。

## 2. 必须保持不变的接口

生产代码中可直接复用的只读接口：

- `load_scene(scene_dir, with_gt=True)`：GT 仅进入最终 `evaluate`。
- `fit_pair_zoom(p0, p1, scores, center, rotation, ...)`：最终 scale+translation
  模型、RANSAC 初始化、鲁棒损失和接受条件全部不变。
- `integrate_curve(n, rows, curvature=.03, allow_disconnected=True,
  frame_confidence=None)`：边权公式、曲率先验、anchor 和 robust reweighting
  全部不变。
- `evaluate(scene, g, rows)`：最终 GT 指标。
- `_graph_components(n, rows)`：图诊断。

建议新增独立脚本 `experiment_k_learned_matcher_ratio.py`，不向生产文件添加
backend 参数。脚本内部定义：

```python
@dataclass
class Correspondence:
    p0: np.ndarray       # float64/float32, shape (N, 2), full-resolution pixels
    p1: np.ndarray       # shape (N, 2), full-resolution pixels
    scores: np.ndarray   # shape (N,), finite and in [0, 1]
    backend: str
    diagnostics: dict


def extract_features(scene, backend: str) -> FeatureCache:
    ...


def match_pair(cache: FeatureCache, i: int, j: int) -> Correspondence | None:
    ...
```

`match_pair` 是唯一替换点。返回坐标必须换回原图全分辨率，不能把 LightGlue
内部 resize 后的坐标直接交给 `fit_pair_zoom`。

## 3. Backend 与依赖隔离

### 3.1 SIFT 控制组

直接调用生产 `extract_sift`、`match_pair`，确保控制组逐数值复现历史 prior。
必须报告与 `feature_trend_{070,523}_prior.json` 的：

- accepted pair 集合是否完全一致；
- 每条边的 `log_ratio` 最大差异；
- 最终 `g` 的最大差异。

任何非零差异都先作为控制失败处理，不解释为算法收益。

### 3.2 LightGlue + SIFT 输入

先做这一组，避免同时更换特征提取器和匹配器：

1. 使用与 SIFT 控制组相同的 SIFT keypoint 和 descriptor；
2. 仅在 LightGlue 要求的坐标归一化、resize 和 descriptor dtype 上做适配；
3. 使用 LightGlue 输出 matches；
4. 将坐标逆变换回原图；
5. 使用 LightGlue match confidence 作为 `scores`。

这一组隔离的是 matcher 本身。若有效，再讨论 SuperPoint 输入。

### 3.3 LightGlue + SuperPoint 输入

只有 3.2 显示收益或明确诊断价值时才运行。该组同时改变特征和匹配，不能把收益
单独归因于 LightGlue。SuperPoint 权重、预处理、NMS、keypoint 上限和坐标逆变换
必须记录。

### 3.4 RoMa / MASt3R

不作为第一轮必跑项。两者通常输出稠密匹配，需要额外的空间双射/互近邻过滤和
采样策略；这些策略本身可能改变接受边集合。若后续运行，必须与 LightGlue
分开报告，不能只给一个“learned matcher”汇总值。

## 4. 帧对与图构建协议

为了区分“匹配器效果”和“帧对采样效果”，第一轮采用两套协议。

### 协议 K1：冻结历史帧对

- 使用历史 prior JSON 中实际 attempted/accepted 的帧对集合；
- 对每个历史 accepted pair 重新匹配；
- 使用完全相同的 `fit_pair_zoom` 接受条件；
- 不新增 pair，不改变 gap schedule。

优点：可直接比较同一批 pair 的 ratio 误差、inlier 和覆盖。
局限：无法发现能连接原分量的新边，因此不能评估 offset 的改善空间。

### 协议 K2：生产 gap schedule

- gaps 固定为 `(1,2,3,4,6,8,12,16,24,32)`；
- `max_pairs=1200`；
- 仍采用 adjacent-first、跨分量优先和全分辨率优先；
- 只替换 `match_pair`；
- 积分参数固定 `curvature=.03`、`allow_disconnected=True`。

优点：可评估连通性、分量数和最终曲线。
局限：帧对集合会随接受结果变化，因此必须同时报告 K1，避免把采样差异误认为
匹配质量差异。

## 5. 匹配分数与接受条件

第一轮不重新调阈值：

- `min_inliers=12`；
- `min_inlier_ratio=.25`；
- `max_median_error=3.0`；
- `min_coverage=.01`；
- `max_scale=8.0`；
- `loss="soft_l1"`、`f_scale=1.5`、`max_nfev=150`。

LightGlue 的原始 score 只作为 robust fit 的逐点权重，不直接替代几何 inlier
判定。不得使用 GT focal、GT epipolar residual 或 GT ratio 筛选 matches。

若需要 score 校准，必须作为后续独立消融，并证明校准只使用图像侧几何残差，
不得使用 GT。

## 6. 必报指标

### 6.1 匹配与图

- backend、输入特征类型、权重版本、预处理和 resize；
- attempted/accepted pairs；
- matches/inliers 的中位数和 P10/P90；
- inlier ratio、median error、coverage 的中位数；
- components、largest component、isolated frames；
- 原 Feature 分量之间的连接数；
- cycle rank = `E - V + C`。

### 6.2 Pair ratio

- pair log-ratio median absolute error；
- pair ratio R@10%；
- 按 gap、GT zoom 幅度、模糊代理和覆盖分箱；
- 与 SIFT 在相同 pair 上的配对差，而不是只比较两个独立均值。

### 6.3 曲线

- anchored median relative error；
- R@10%；
- shape RMSE / correlation；
- mean/P90/max absolute log error；
- component offset 与 within-component shape 平方误差分解。

### 6.4 对照与失败诊断

- SIFT 控制组数值复现；
- synthetic pure-zoom 正控制；
- 070 和 523 分别报告；
- 匹配增加但曲线变差时，检查离群 pair、错误跨分量桥接和权重主导；
- 不得只报告 accepted matches 或 PSNR。

## 7. 判定标准

Learned matcher 只有在以下条件下才值得接入生产：

1. SIFT 控制组通过数值复现；
2. 070 和 523 的 pair-ratio 或最终曲线至少一个主要指标稳定改善，且另一场景
   不出现严重退化；
3. 若声称解决 offset，必须提供原本断开的分量之间的新 accepted edges，
   并用最终 anchored 指标验证，而不是只展示匹配数增加；
4. 改善不能依赖 GT 过滤、GT 阈值或场景特定人工选边；
5. synthetic 正控制没有退化。

## 8. 本地资源与实施结果

本地已确认可用：

- Conda `7dgs` 环境中的 Kornia 0.8.2，提供 `LightGlue`；
- 官方 SIFT LightGlue 权重：
  `/home/visjiao/.cache/torch/hub/checkpoints/sift_lightglue_v0-1_arxiv.pth`；
- 同目录另有 `sift_lightglue.pth`。

Kornia 自动下载期望的文件名与本地缓存文件名不一致，且自动下载曾超时，因此实现
使用 `LightGlue(features=None, weights=None, ...)`，再手动加载本地 checkpoint，
并重映射 `self_attn./cross_attn.` 键名到 Kornia 的 `transformers.{layer}.*`。

原记录声称已核实并实施以下官方 SIFT 适配；**实际未实施 RootSIFT**：

- descriptor 的 RootSIFT 应为 L1 normalize → clip `1e-6` → sqrt → L2 normalize；
- `scales = kp.size`，不除 16；
- `oris = np.deg2rad(kp.angle)`；
- 使用原图全分辨率坐标和 `image_size=(W,H)`，不 resize；
- LightGlue scores 作为 robust fit 权重，不直接替代几何 inlier 判定。

历史实施结果（均受 raw-descriptor 输入问题影响，不能作为有效 LightGlue 结论）：

- synthetic：LightGlue 保持 79/79 accepted 和连通图；
- 070：K1/K2 分别接受 141/143 条边，图裂为 79/77 components，最终曲线严重退化；
- 523：K1/K2 分别接受 54/58 条边，图裂为 166/162 components，首帧孤立；
- 两个真实场景都没有新增跨原 Feature 分量的边；
- 共同 accepted pairs 上 LightGlue 更准比例仅约 0.7%–1.9%。

结论：本轮 raw-descriptor LightGlue 诊断不接入生产，且不能用于判断正确
RootSIFT 输入的 LightGlue + SIFT 是否有效。旧 `lightglue_070.json` 来自 epipolar
绝对焦距任务，不是本接口的 ratio 实验，也未作为本轮结果使用。

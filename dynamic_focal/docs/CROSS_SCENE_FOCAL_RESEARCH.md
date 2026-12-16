# 跨场景动态焦距估计与测试时适应：文献调研与实验方案

> 日期：2026-12-12。本文总结 RoboTTT、TTT3R、InFlux++ 的机制，以及它们对
> 当前 7DGS 动态焦距问题的适用边界。
>
> **当前状态：轻量 QKV-TTT pilot 已实施，30,000-step 验证完成；当前配置未通过
> 可行性门槛。** 结论与数据见 `FOCAL_TTT_LONG_VALIDATION.md`。当前不应扩大训练
> 规模或接入 7DGS，应先修正编码器、内层目标和置信度监督。
>
> **2026-12-12 监督方式更新：** 已实现 pairwise focal-change supervision，
> 见 `FOCAL_PAIR_CHANGE_VALIDATION.md`。主目标从逐帧焦距回归改为
> `log(f_j/f_i)`，并加入严格反对称、三角形一致性与 anchored graph integration。
> 工程测试、真实数据两步 smoke test 和 300-step synthetic smoke test 已通过。
> 23 训练场景 / 2 诊断测试场景的真实长训练已完成：在第 9,250 步触发早停，
> 按诊断测试焦距中位误差选择并单独保存第 6,250 步权重。训练 loss 持续下降，
> 但测试误差从 31.63% 恶化到 43.28%，出现过拟合；当前随机全局池化特征下
> 仍未达到 Feature 基线，尚无 7DGS 性能结论。

## 0. 当前资源与数据边界

1. 本地现有 **25 个原始场景 / 6,000 帧**，不是 24 个场景；排除 6 个
   `_feature*` 衍生目录；
2. 两张 RTX 3090 足以运行轻量 pilot，但完整 InFlux++ Synth 约 573 GiB，
   不能在本机全量物化，需要 streaming / sharded pipeline；
3. 已建立确定性的 **15 train / 5 validation / 5 final test** scene-disjoint
   manifest：`focal_ttt_scene_manifest.json`；`070` 和 `523` 始终保留在 final test；
4. 已缓存全部 25 场景的 frozen-encoder 特征：
   `focal_ttt_features_alexnet_random`，每场景 `(240, 256, 6, 6)`；
   当前是随机初始化回退，**不能称为预训练语义特征**；
5. 训练器支持周期性 checkpoint 与 optimizer/scheduler/RNG resume；30,000-step
   实验均为全新的 30,000-step cosine schedule，不是 3,000-step 的续训。

## 1. 结论先行

**“先在 InFlux++ Synth 上训练跨场景动态焦距估计器，再在目标场景做 TTT”是值得尝试的
新方向，但它不是现有单场景样条优化的简单加强，而是把焦距知识从逐场景图像梯度转移到
 amortized 模型权重中。**

同时必须明确：

1. **RoboTTT 不是普通的测试时全模型微调**。它元学习的是 fast weights 的初始化与更新规则；
2. **TTT3R 不是监督焦距估计器**。它把 CUT3R 的递归状态更新解释为 test-time regression，
   核心是 confidence-gated associative memory；
3. **两者都不能直接解决单目绝对焦距的可辨识性**。它们依赖强预训练、长上下文和有效的
   内层目标；
4. **InFlux++ Synth 是合适的训练数据，本地 pilot 使用 25 个场景，现有 220/20
   时序划分与 15/5/5 scene-disjoint 划分只支持小规模可行性判断**；
5. **先建立有效先验，再验证 TTT 是否带来额外收益**。当前 30,000-step 结果中
   TTT-QKV 没有稳定超过 plain QKV / GRU，且内层目标持续恶化。

## 2. RoboTTT：真正可借鉴的是什么

论文：*RoboTTT: Context Scaling for Robot Policies*，arXiv:2607.15275。

### 2.1 机制

RoboTTT 的递归状态由 fast weights 构成：

- slow weights 在推理时冻结；
- fast weights 在训练和推理时都通过梯度下降更新；
- TTT 层位于 attention 层之后，每层包含一个两层 MLP fast model；
- 共 16 个 TTT 层，总参数约 690M；
- 训练使用 sequence action forcing 与 truncated BPTT；
- 跨 segment 传递 fast weights，但梯度 detach；
- 预训练 30K steps / 16×GB200，后训练 20K steps / 8 GPUs，上下文扩展到 8K timesteps。

### 2.2 对焦距问题的迁移

可迁移的不是“复制一个 TTT 层”，而是以下原则：

- **学习更新规则，而不是只学习输出**：模型应学会“看到新帧时，焦距状态应该相信多少、
  更新多少”；
- **慢权重 + 快状态**：跨场景慢权重学习通用视觉线索，场景内快状态吸收该视频的尺度与
  时序轨迹；
- **长上下文有用，但需要防遗忘**：RoboTTT 的收益来自上下文扩展，不是来自无约束微调；
- **one-shot 视频可以更新状态**：人类视频只用于更新 fast weights，动作 loss 仍在机器人
  轨迹上计算。这说明“无标签视频更新状态 + 有标签目标定义任务”是一种可行组合。

不可直接迁移的部分：

- 机器人动作是低维、有明确物理反馈的信号；焦距的绝对尺度没有同等强度的反馈；
- RoboTTT 有大规模动作数据和 GPU 预算，当前项目不具备；
- 将 TTT 层直接接到 7DGS 渲染 loss 上，不会自动产生可辨识的焦距梯度。

## 3. TTT3R：真正可借鉴的是什么

论文：*TTT3R: 3D Reconstruction as Test-Time Training*，arXiv:2509.26645v4，ICLR 2026。

### 3.1 机制

TTT3R 将 CUT3R 的 state update 重新解释为在线 associative recall / test-time regression。
state 被视为 fast weights，更新使用 confidence-derived per-token learning rate：

$$
\beta_t = \sigma\!\left(\operatorname{mean}_m Q S_{t-1} K X_t^\top\right).
$$

高置信度的 state/observation 对齐获得更大更新，低质量更新被抑制。方法 training-free、
plug-and-play，不增加 CUT3R 的参数和推理成本。

### 3.2 对焦距问题的迁移

最值得借鉴的是 **confidence-aware adaptation**：

- 不是每帧都强制更新焦距；
- 模糊、运动、低纹理、遮挡帧应降低更新权重；
- 状态更新应基于跨帧一致性，而不是单帧 photometric loss；
- 可以维护一个场景级 log-focal state，用递归残差更新替代 220 个独立变量。

不可直接迁移的部分：

- TTT3R 的 state 是 3D 几何记忆，不是标量焦距；
- 它没有解决绝对尺度，只改善相对姿态与重建；
- 论文报告 fine-tuning TTT3R 对 pose 提升有限，且可能损害 video depth；
- 长序列需要 reset / chunk alignment，不能假设无限记忆。

## 4. InFlux++ Synth：数据是否支持这种范式

### 4.1 数据生成机制

InFlux++ Synth 基于 Infinigen/Blender，每视频 240 帧、1280×720。逐帧内参由薄透镜模型生成：

$$
\frac{1}{\mathrm{LFL}}=\frac{1}{\mathrm{CFL}}+\frac{1}{\mathrm{LTO}},
\qquad
\mathrm{CFL}=\frac{\mathrm{LFL}\cdot\mathrm{LTO}}{\mathrm{LTO}-\mathrm{LFL}}.
$$

- LFL 在 8–400 mm 内做 bounded random walk，并用 Bézier 插值；
- LTO 不做原始距离随机游走，而是在每帧可见深度区间
  $[d_{near},d_{far}]$ 内以归一化位置 $\alpha$ 做随机游走；
- 因此 CFL 同时受 zoom 与 focus breathing 影响；
- RGB 保留 defocus blur；官方 loader 可再施加 Brown–Conrady distortion；
- 所有 Synth 场景主点固定为 $(W/2,H/2)$，主点指标无区分度。

### 4.2 这意味着什么

有利因素：

- 焦距变化是渲染时真实发生的，不是后处理 crop；
- 有逐帧精确 GT，适合监督学习；
- 场景、材质、光照、运动多样；
- 官方论文已经证明：用 Synth 微调 AnyCalib 能改善 Real 上的 $f_x/f_y$ recall。

风险因素：

- **程序化捷径**：模型可能学习场景类型、渲染风格、模糊程度、深度区间与焦距的相关性，
  而不是学习可迁移的视觉几何线索；
- **绝对尺度弱可辨识**：单帧 RGB 不能唯一确定焦距，必须依赖时序、跨场景先验或额外锚点；
- **合成到真实域差**：Synth 的纹理、噪声、畸变、运动分布与 Real 不同；
- **本地数据不足**：25 个场景只能做可行性验证，不能支撑“跨场景泛化”的强结论。

### 4.3 官方结果的边界

InFlux++ 论文中，AnyCalib 在 Synth 上微调后：

- $f_x/f_y$ recall 在所有阈值上提升；
- 但 $c_x/c_y$ 与 EPE 多数变差；
- 作者将其归因于 ray loss 与 EPE 指标不一致，以及畸变区域权重不足。

这支持“合成监督有用”，但不支持“合成监督已经解决动态内参”。

## 5. 建议的实验路线

### 阶段 0：数据审计与防捷径

在训练任何模型前完成：

1. 建立 **scene-disjoint** manifest，按官方 80/10/10 思路划分；
2. 每个样本保留 `video_id + frame_idx`，使用连续时间窗口或整段序列；
3. 统计每个场景的：
   - $\log f_x$ 均值、标准差、范围；
   - LFL、LTO、CFL 的相关性；
   - 焦距变化与相机平移、场景类型、模糊度的相关性；
4. 做 shortcut probes：
   - 只给场景 ID / 首帧 / 单帧，能预测多少；
   - 打乱帧顺序后性能是否保持；
   - 只使用灰度或去模糊图像后性能是否保持；
5. 固定测试场景，禁止用其任何帧做归一化统计或模型选择。

### 阶段 1：先做最简单的跨场景基线

不要一开始就上 TTT。按顺序比较：

1. 训练集中位焦距；
2. PF 单帧估计；
3. 单帧 CNN/MLP 回归 $\log f_x$；
4. 简单时序模型（GRU / 1D CNN / small Transformer）；
5. 显式尺度 + 时序形状分解：
   $$
   \log f_t = a_v + s_t,\qquad \operatorname{mean}_t s_t=0.
   $$

第 5 项与当前项目最契合：$a_v$ 是场景尺度，$s_t$ 是跨场景可迁移的时序形状。

### 阶段 2：首帧 GT 锚点

如果允许使用首帧 GT，则问题从“绝对尺度回归”变成“时序形状回归”：

$$
\log f_t = \log f_{x,0}^{\rm GT} + s_t - s_0.
$$

这能消除场景尺度自由度，且与当前 7DGS 的首帧锚点实验一致。需要同时报告：

- 无锚点绝对误差；
- 有锚点绝对误差；
- 去均值后的 shape RMS / 相关度；
- R@1/10/20%。

### 阶段 3：接入 7DGS

将估计器输出作为：

- 初始焦距轨迹；
- 或弱先验；
- 或冻结焦距直接训练 B 型模型。

必须做相同几何约束下的 A/B 比较：

- A：固定中位焦距；
- B：GT 焦距；
- C：跨场景估计器焦距；
- D：估计器 + 受约束几何；
- E：估计器 + TTT。

如果 C 的焦距误差低但 PSNR 仍接近 A，说明瓶颈仍在几何吸收，而不是估计器。

### 阶段 4：TTT / 快状态

只有阶段 1–3 证明有效后才做。推荐形式：

- 慢权重：跨场景编码器与更新规则；
- 快状态：场景级 $\log f$ 或 spline 参数；
- 内层目标：多帧重投影 / 光度一致性 / 深度一致性；
- 更新门控：借鉴 TTT3R，按置信度降低不可靠帧的更新；
- 防遗忘：状态衰减、锚点正则、有限窗口；
- 保留几何约束，避免动态高斯继续吸收焦距误差。

## 6. 已实施的最小可行实验

1. 从现有 25 场景中划分 15/5/5 train/validation/final test，保证 scene-disjoint；
2. 使用 16 帧时间窗口，预测首帧锚定的归一化 $\log f$；
3. 比较 constant、GRU、plain QKV 与真正的 QKV-TTT；TTT 使用可学习 fast-weight
   初始化、Q/K/V projection、内层梯度更新和外层 meta-learning；
4. 完成 300、3,000、30,000-step real-scene 验证，以及 synthetic positive control；
5. 30,000-step 最佳验证中位误差：GRU 12.00%、plain QKV 11.23%、TTT-QKV 11.06%；
   TTT 的 R@10% 为 48.33%，plain QKV 为 47.33%，但 plain QKV 的 shape RMSE
   更好（0.3304 对 0.3387），且 TTT 打乱顺序后更差；
6. 三个模型都在早期 checkpoint 后过拟合；TTT inner loss 从 15.87 增至
   69,394，说明当前内层回归目标没有稳定发挥作用。

当前验收结论：**工程可行，但当前 TTT 配置未通过科学有效性门槛。** 不打开 final
test，不接入 7DGS，不直接扩大数据或训练规模。下一轮必须先使用已验证的预训练
编码器、可靠匹配处的几何 pair value、置信度监督与稳定内层目标；修订后的 TTT 必须
同时超过 GRU 和 plain QKV，才能进入最终测试和 7DGS A/B。

## 7. 最终判断

这个方向的价值在于：

> **把“每个场景从图像损失里重新发现焦距”改为“从大量场景中学习焦距的视觉先验，
> 再用目标场景的时序一致性进行适应”。**

当前 30,000-step pilot 说明：真正的 fast-weight 更新可以稳定运行，但**机制存在
不等于任务有效**。随机编码器、学习式 value 与当前内层目标不足以让 TTT 超过简单
时序基线。后续应保持以下边界：

- 先用可靠视觉先验和几何证据建立有效 feed-forward 基线；
- 再用首帧锚点或时序几何约束确定场景尺度；
- 只有修订后的 TTT 在 held-out validation 上稳定超过 GRU 和 plain QKV，才进入
  final test 与 7DGS A/B；
- 同时限制 7DGS 几何补偿，否则任何焦距先验都可能被吸收。

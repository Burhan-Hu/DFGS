# PLAN-PF：DGGT 启发的联合位姿+焦距前馈预测 与 GS 内嵌 BA 精化

> 状态：方案定稿，待实施。
> 上游证据：`EXPERIMENT_WCC_PLAN.md`（W-CC 全弧）、METHOD_DIAGNOSIS.md、
> DGGT（arXiv:2512.03004，清华 AIR + 小米车）。
> 核心动机：自洽管线（估计位姿+估计焦距）的 PSNR 天花板 ~25–26 dB，
> 距 Exp N（GT 位姿口径）29.3/31.2 差 4–6 dB，差距已定位为**位姿质量**，
> 继续在稀疏匹配/焦距通道内优化收益递减。

---

## 1. 问题定义（我们的设定，无 GT 可用）

输入：一段变焦视频（240 帧 @1280×720），无 GT 位姿、无 GT 焦距，
仅首帧 GT 焦距作为锚（真实场景 = 首帧标定值）。
输出：逐帧位姿 Π_t=(R_t,t_t) + 逐帧焦距 f_t，喂给 7DGS 自洽训练。

三个已证事实：
1. W-CC 40k 模型单独无法产出可用曲线（自由积分中位误差 187%/323%，
   随机游走漂移）——相对量预测器必须有绝对锚定层；
2. VGGT 位姿在"变焦+离焦模糊"帧失效（帧 106 归因：LapVar 20× 退化 →
   匹配崩塌 9000→2800），且其错误会**连坐**焦距估计
   （oracle 实验：523 上 GT 位姿锚定使 S2 曲线 8.34%→6.70%，070 无收益）；
3. PSNR 对 ±1.5pp 的曲线误差改善已不敏感（S2 9.87 vs 融合 9.11 只差 0.1 dB），
   瓶颈在位姿不在焦距拟合精度。

## 2. DGGT 带来的启发

DGGT 3.1（Pose-Free Feedforward Reconstruction）验证了三件事：
- **DINO 预训练 ViT + alternating attention** 的共享 token 可以一前向
  直接预测逐帧相机参数（外参**和内参**——驾驶场景内参恒定，该信号被浪费，
  对我们是空位）；
- **Frame-1 参考系**（世界原点=首帧相机）与我们的锚定协议同构；
- 冻结 extractor + 预训练 camera 头的训练策略可行，跨数据集 zero-shot。

我们的 W-CC 与它的同构映射：Siamese CNN(0.42M,20场景,过拟合) →
DINOv2 冻结 + attention（表征不再从头学）；逐对 Δlogf → 逐帧绝对量
（免积分）；U 评论家 → 置信度头（DGGT 没有，是我们的增量）。

## 3. 方案一：PFNet（联合位姿+焦距前馈预测器）

### 3.1 架构
```
N 帧图像 (窗口 12–21)
  → DINOv2 patch tokens（冻结）
  → 4–8 层 alternating attention（帧内 self ↔ 帧间 cross）
  → camera token（每帧 1 个可学习查询 token，参与 attention）
  → camera 头（逐帧输出）:
       旋转 6D → R_t        （frame-1 gauge 累积姿态，避免链式漂移）
       平移 t_t ∈ R³
       log(f_t/f_0) 标量
       U_t 置信度标量        （我们的增量，供下游加权）
```
关键设计（相对"池化 token → MLP 输出头"的升级）：
- **camera token 化（L1）**：相机量由主动参与 cross-attention 的查询
  token 输出，糊帧的 camera token 可跨帧收集清晰段的证据——把
  "全局观察"架构化，直接针对帧 106 式"局部信息被模糊摧毁"的病灶；
- **f₀ 锚结构化注入（L2）**：首帧 GT 焦距编码为固定嵌入，广播拼到所有
  camera token——绝对尺度由结构保证，网络只预测相对量（锚定协议
  从训练技巧升级为架构内置）；
- **迭代 ray 重编码（L3，消融项）**：首轮 f⁰ → 计算 ray map 拼回
  patch token → 二轮精化 f¹。成本 ×2，验证内参几何接地对模糊
  鲁棒的增益后再定是否采用。
不需要 appearance 头（不做 feedforward 重建），比 DGGT 更轻。

### 3.2 训练
- **初始化**：VGGT-1B 权重热启动 attention 层 + camera 头（DINO 部分同源，
  本地 `external/vggt_repo`）——等价于"把 VGGT 教会在变焦+模糊下估位姿"；
- **数据**：InFlux++ synth 全量（~500 场景 × 240 帧；本地 24，其余下载）。
  划分沿用：070/523 为 test，indoors_000000 / nature_000001 为 VAL；
- **增广**（W-CC 资产全部保留）：T1 crop-zoom（已知 Δlogf，变焦监督）、
  T2 旋转单应（运动≠变焦反事实）、T3 深度 splat 平移、T4 真实对；
  另加 blur 增广——糊帧鲁棒性从"手工设计"变成"数据里学"；
- **损失**：L_rot(geodesic) + λ_t·L_trans(归一化) + λ_f·L_logf(Huber)
  + λ_c·L_closure(ĥ_ik≈ĥ_ij+ĥ_jk，W-CC 的 closure 从唯一目标降级为正则项
  ——密集特征下信息上限远高于 pair 输入)；
- **监控**：W-CC 基建直接搬（VAL-REAL 每 2k 步、早停）。

### 3.3 推理
滑窗（复用 `vggt_poses.py` 的 `align_windows` 相似对齐）扫过 240 帧
→ 全序列 (Π_t, f_t, U_t)。输出格式与现有 `vggt_poses_*.npz` 完全兼容，
**S2/7DGS 管线零改动，只换 `--poses_npz` 来源**。

## 4. 方案二：GS 内嵌 BA 精化（真正联合 GS）

### 4.1 训练目标（A 档：光度残差精化）
前馈（VGGT 或 PFNet）给 Π₀，7DGS 训练循环内每帧相机变为残差参数：
```
Π_t = Π₀,t ⊕ ΔΠ_t,   ΔΠ = (δξ∈se(3), δlogf)
L = L_photo(渲染(G_θ, t, Π_t))        ← 密集光度（主信号）
  + ν·‖ΔΠ‖²                            ← 信任域：残差量级受限
  + λ_s·smoothness(δlogf)              ← 焦距二阶差分平滑
硬约束: ΔΠ_0 = 0（gauge），log f_0 = 首帧 GT 焦距锚
```
**B 档（升级）**：加 λ_m·L_reproj(LoFTR tracks, Π_t)——S2 的目标函数
原样搬进训练内，稀疏几何与密集光度互补（弱纹理区更稳）。
多一个 tracks 3D 点状态，A 档验证有效后再加。

### 4.2 防合谋设计（相机-高斯相互吸收误差）
- 信任域 ν 把 ΔΠ 压在先验邻域，合谋无自由度；
- warmup：前 3k 步冻结 ΔΠ（高斯先在 Π₀ 下成形）→ 中段联合
  → 末 2k 步冻结相机精修高斯；
- δlogf 单独设更紧上限（|δlogf| ≤ log 1.1）；
- 监控：eval 行里的 sig_t / vel 统计异常膨胀 = 形变在偷吃相机误差
  → 加大 ν、延后解冻。

### 4.3 与方案一的关系（接力，非竞争）
```
现在:  VGGT init → A档精化 → 7DGS        （1–2 天可跑，不等 PFNet）
之后:  PFNet init → 同一精化管线          （只换 init 来源，精化层不动）
```
A 档本身就是判决实验：VGGT init + 训练内精化若涨 ≥2 dB，
说明瓶颈是初值+可在训练内解；若不动，PFNet 立项依据更硬。

## 5. 实验矩阵与判决门

| # | 实验 | 目的 | 成本 |
|---|---|---|---|
| E0 | self-uw 跑完（训练中） | 自洽基线 | 进行中 |
| E1 | A档 ν=0 vs ν>0 | 合谋是否真实发生 | 2×21min |
| E2 | A档 with/without warmup | 调度消融 | 2×21min |
| E3 | A档 best vs self-uw | **主判决** | 2×21min |
| E4 | B档 vs A档 | 匹配项价值 | 2×21min |
| E5 | PFNet init vs VGGT init | 前馈质量贡献 | 等 PFNet |

**判决门**：
- G1（位姿门）：PFNet 在 070/523 的位姿误差显著优于 VGGT raw
  （Sim(3) 对齐 + 重投影自检，修正此前 161° 对齐错误）；
- G2（曲线门）：S2(PFNet 先验) 曲线 < 8.64% (070) / < 6.73% (523)；
- G3（重建门）：E3 较 self-uw 涨 ≥2 dB（070≥27 或 523≥28）。

## 6. 风险与对策

| 风险 | 对策 |
|---|---|
| 500 场景仍不够，PFNet 过拟合 | 只训头 + 重度增广 + VAL-REAL 早停 |
| 动态场景干扰 camera 头 | attention 处理动态已被 DGGT 验证；相机量是观测属性，与场景运动解耦 |
| A 档训练不稳/慢 | 信任域 + warmup + 随时可回退纯 Π₀（ΔΠ≡0 即现状） |
| 前馈闭环比 VGGT 慢 | 滑窗+BA 仍比 per-scene 2h 快一个量级，不冲突 |

## 7. 工作量估计

- 方案二 A 档：train4d.py 补丁（每帧相机参数 + 投影矩阵更新）≈150 行，
  1–2 天实现 + 一晚消融；
- 方案一：改 VGGT repo 的 dataset + camera 头输出 + 损失，2–3 天，
  训练 2 卡 1–2 天（DINO 冻结后轻量）；
- 复用资产：S2/7DGS/scenes_self 管线、W-CC 增广与监控、U 加权融合。

## 8. 一句话

DGGT 证明"DINO + attention + camera 头"前馈预测无位姿问题可行；
PFNet 把它从"驾驶域、恒定内参"改造为"InFlux 域、变焦+置信度"，
GS 内嵌 BA 精化把前馈从"终值"变"初值"——两条线合起来就是
**变焦动态视频重建的完全体：前馈粗、光度+几何细、信任域兜底**。

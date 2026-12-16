# Feature 版本恢复与全部尝试记录

日期：2026-12-14

## 1. 当前结论

- 已恢复 `data_influx/feature_focal_trend.py` 到 component bridges 引入前的生产 Feature 基线。
- 恢复文件 SHA-256：`4874420beccad43fcc5ba44e3fba9d165c5db23e096a4429ca41b8bcdcf27ef4`。
- 恢复前 post-bridge 文件保留为 `data_influx/feature_focal_trend.pre_restore_20261214.py`，SHA-256：`5b45b91d65db963f6207ce65447f6bee7fbefb140b34c07a0e1311137abe8271`。
- `run_feature_matching_ab.py` 已移除恢复版不再支持的 component bridge 配置；baseline、multiscale、blur、CLAHE、unsharp、mutual 配置保留。
- 未恢复 VGGT-Ω，未重启 TTT 或 direct alignment，未启动新的 7DGS 训练。
- 所有实验代码、日志、JSON 和报告均保留，便于审计。

## 2. 恢复依据与回归验证

恢复目标不是第一次创建脚本，而是生成历史 prior 结果、且 7DGS 效果最好的 pre-bridge Feature 版本。通过 transcript 编辑链重建并验证了该快照。

### 2.1 合成纯缩放控制

80 帧、79 条 accepted adjacent pairs：

- connected：1 component，largest=80，isolated=0
- shape RMSE：`0.0095793804`
- shape correlation：`0.9999032086`
- anchored median error：`0.0001562367`
- anchored R@10：`1.0`
- pair ratio median error：`2.1614e-05`

### 2.2 070 真实场景

| 指标 | 历史 prior | 恢复回归 |
|---|---:|---:|
| components | 35 | 35 |
| largest | 66 | 66 |
| isolated | 30 | 30 |
| pair count | 185 | 185 |
| shape RMSE | 0.3056298533 | 0.3056298533 |
| shape corr | 0.8968147962 | 0.8968147962 |
| anchored median | 0.1812422778 | 0.1812422778 |
| anchored R@10 | 0.3409090909 | 0.3409090909 |

### 2.3 523 真实场景

| 指标 | 历史 prior | 恢复回归 |
|---|---:|---:|
| components | 32 | 32 |
| largest | 71 | 71 |
| isolated | 21 | 21 |
| pair count | 188 | 188 |
| shape RMSE | 0.2450041688 | 0.2450041688 |
| shape corr | 0.9071264393 | 0.9071264393 |
| anchored median | 0.0918460675 | 0.0918460675 |
| anchored R@10 | 0.5409090909 | 0.5409090909 |

070 和 523 的 `metrics`、`graph`、完整 `g` 数组、完整 `pairs` 列表均与历史 prior **完全相等**，`max_g_diff=0.0`。这证明恢复版行为与历史最佳 Feature 基线一致，而不是仅指标接近。

## 3. 焦距模型与评估原则

采用：

$$\log f_t=\log f_0+g_t,\qquad g_0=0.$$

以第一个训练帧为绝对焦距锚点。对于纯缩放帧对：

$$p_j-c=r_{ij}(p_i-c),\qquad r_{ij}=f_j/f_i,$$

因此：

$$\log r_{ij}=g_j-g_i.$$

Feature 方法从图像匹配估计 pairwise log-ratio，再通过时间图积分得到逐帧相对焦距：

$$\min_g \sum_{ij}w_{ij}(g_j-g_i-\log r_{ij})^2+\lambda\sum_t(g_{t+1}-2g_t+g_{t-1})^2.$$

关键原则：

1. PSNR 提高不等于焦距学习成功。
2. pairwise ratio 准确不等于全局 focal curve 准确。
3. 不得使用 GT 过滤匹配或拟合可部署 Feature 曲线。
4. 断开图的跨分量偏移是最小曲率时间先验，不是图像证据，必须显式报告。
5. 动态 7DGS 几何可吸收焦距误差，RGB loss 单独不能可靠辨识焦距。
6. 测试帧内参由训练 log-focal 曲线插值得到；部署时必须显式传入第一个训练帧的 `fl_x` 作为 `anchor_focal`。

## 4. 全部尝试路线、实施策略与诊断

### 4.1 固定内参 / GT 内参 / Feature 内参评估协议

**实施策略**

- 固定内参：所有帧使用同一组内参。
- GT-intrinsics：使用数据真实逐帧内参，作为上界。
- Feature-intrinsics：使用 Feature 方法估计的逐帧内参。
- 在相同迭代数、相同训练/测试划分下训练真实 7DGS。

**观察**

- Feature-intrinsics 的 PSNR 高于固定内参，但低于 GT-intrinsics。
- 该结果说明 Feature 内参有利用价值，但不能证明其焦距数值正确。

**诊断**

- 动态几何可近似吸收焦距误差：`z'≈(f'/f)z`，协方差按 `(f'/f)²` 缩放。
- 当前 7DGS 没有显式 defocus-blur 或 motion-blur 模型。
- 因此 PSNR 是重建质量指标，不是焦距估计准确性的充分证据。

### 4.2 RGB 焦距优化、spline、PF 与 GT 上界

**实施策略**

- 直接通过 RGB loss 优化逐帧或 spline 参数化焦距。
- 尝试 PF（perspective-field）相关焦距约束。
- 使用 GT 焦距验证可达到的重建上界。

**观察**

- 显式焦距 spline 从 RGB 优化不可靠。
- PF 在合成场景绝对焦距估计不稳定。
- 真实场景 SIFT/LightGlue epipolar focal fitting 失败。

**诊断**

- 焦距与动态几何、尺度、协方差存在耦合。
- RGB 像素重投影误差对焦距变化不敏感，尤其当几何可以吸收尺度变化时。
- PF 是单图先验，不是可靠的几何约束；合成绝对焦距误差约 50–60%。
- 该路线不能作为可部署焦距学习的主方法。

### 4.3 原始 Feature SIFT 图匹配

**实施策略**

- 每帧提取 SIFT，默认 `nfeatures=5000`、`contrastThreshold=0.004`。
- BFMatcher + Lowe ratio，默认 `ratio=0.8`。
- `estimateAffinePartial2D` RANSAC 初始化，`least_squares` robust fit。
- pair model：`q=(p_i-c)R_ijᵀr_ij+c+t_ij`。
- 旋转补偿：`R=pose_j[:3,:3].T @ pose_i[:3,:3]`，取左上 2×2 并按行列式归一化。
- 接受条件：≥12 inliers、inlier ratio ≥25%、median inlier error ≤3 px、足够空间覆盖。
- adjacent-first gap schedule：`(1,2,3,4,6,8,12,16,24,32)`，`max_pairs=1200`。
- 全分辨率优先，仅当全分辨率匹配 <24 时使用半分辨率回退。
- 默认边权：`inliers * inlier_ratio / (1 + median_error²) * min(coverage/.15,1) * sqrt(frame_conf_i*frame_conf_j)`。
- 加 `curvature=.03` 的 D2 正则，固定 `g_0=0`，三次 robust reweighting。

**观察**

- 合成 pure-zoom 控制几乎完美。
- 真实场景仍有大量 disconnected components。
- 070：35 components、largest 66、isolated 30。
- 523：32 components、largest 71、isolated 21。

**诊断**

- 真实场景的 pairwise matches 大量存在，但全局图不连通。
- 断开不能证明图像低纹理，只能说明当前 matcher/filter 没有接受可靠边。
- 更多 accepted matches 不一定更好；错误边会污染 component offsets。
- 该版本是当前 7DGS 效果最好的 Feature 基线，因此最终恢复到此版本。

### 4.4 adjacent-first、多尺度、模糊置信度、CLAHE/unsharp

**实施策略**

- 优先匹配相邻帧，再逐步增加 gap。
- 大 gap 只用于尝试合并不同 component，避免预算浪费在冗余边。
- 全分辨率失败时回退半分辨率。
- 使用 normalized Laplacian 和 Tenengrad 构造图像模糊置信度。
- CLAHE/unsharp 只用于匹配副本，不修改重建图像。

**观察**

- adjacent-first 修复了部分连接问题，但 070 仍断开。
- `multiscale` 基本保持 baseline accepted graph。
- `multiscale_blur` 只带来极小变化，未稳定改善焦距精度。
- CLAHE/unsharp/mutual 没有产生一致提升。

**诊断**

- 这些改进主要提升匹配鲁棒性，不能创造图像中不存在的几何证据。
- 当 baseline 已接受相同边时，增强匹配副本不会改变结果。
- 模糊置信度是启发式权重，不是 defocus-kernel inversion。

### 4.5 7DGS 动态几何吸收焦距误差

**实施策略**

- 对比固定、GT、Feature 内参的 7DGS 训练结果。
- 分析焦距变化与动态 Gaussian 几何、协方差之间的关系。

**观察**

- Feature PSNR 优于固定内参，但低于 GT。
- 即使焦距曲线不准确，7DGS 仍可能通过几何调整获得较高 PSNR。

**诊断**

- 焦距误差可被动态几何近似吸收。
- 单看 RGB loss 或最终 checkpoint 会误判焦距学习成功。
- 300 steps 只是工程 smoke test，不能作为收敛结论。
- 后续评估必须同时报告焦距指标和重建指标。

### 4.6 matching A/B 与 component bridges

**实施策略**

- 对 baseline、multiscale、blur、CLAHE、unsharp、mutual 做 A/B。
- 引入 component-boundary bridging：在 component 边界尝试更宽残差接受的匹配。
- bridge 需要多个独立 pair 支持、prior consistency 和 cycle closure。
- 拒绝数值尺度退化的 affine 拟合。

**观察**

- baseline A/B 与历史 prior 完全一致。
- 强化 synthetic disconnected bridge：4 components → 1，3 bridges，shape RMSE `0.0094329`，anchored median `0.0001624`，R@10 `1.0`。
- 真实 070 reliable bridges：34 components、largest 109、isolated 30、1 bridge；anchored median `0.1833243`，R@10 `0.3363636`，shape `0.3022737`。
- 真实 523 reliable bridges：25 components、largest 72、isolated 17、7 bridges；anchored median `0.0731994`，R@10 `0.6181818`，shape `0.1689104`。

**诊断**

- synthetic bridge 证明机制可工作，但真实数据没有足够可靠跨分量证据。
- 523 的局部改善不稳定，070 没有改善。
- 单条弱 bridge 可能错误合并大 component。
- prior consistency 不是独立 cycle closure；最小曲率先验不能替代图像证据。
- 该路线未达到用户要求的根本改善，最终从生产代码移除。

### 4.7 RoboTTT / QKV-TTT 与 pairwise-change

**实施策略**

- 实现 RoboTTT-inspired fast-weight 更新，而不是 GRU 直接回归。
- `x_t=Encoder(I_t)`，`q_t=W_Qx_t`，`k_t=W_Kx_t`。
- inner update：`W_t=W_{t−1}-η∇_W||f_{W_{t−1}}(K_t)-V_t||²`。
- 输出：`O_t=f_{W_t}(Q_t)`，readout 得 `ŝ_t`，锚定为 `f̂_t=f_0exp(ŝ_t-ŝ_0)`。
- pairwise-change 监督：目标 `d_ij=log f_j-log f_i`，预测 `d̂_ij=R_θ(φ(I_i),φ(I_j))`。
- 损失包括 Huber pair loss、symmetry、triangle consistency，再通过 anchored graph 积分。

**观察**

- 工程实现可运行。
- 长训练和 23/2 过拟合实验没有证明模型学到了可泛化的焦距变化。
- 直接逐帧监督容易退化为图像到答案求解器。

**诊断**

- GRU/Transformer 直接焦距回归不等于 RoboTTT TTT-KVB。
- pairwise 监督比逐帧回归更符合“变化”目标，但需要可靠 pairwise 标签。
- 当训练集过拟合时，模型可能记忆场景答案，而非学习焦距与图像变化的关系。
- 该路线未达到用户对 Feature 版本关系学习的要求。

### 4.8 23/2 过拟合与“图像到答案求解器”问题

**实施策略**

- 只保留之前 Feature 评估的两个场景作为测试集，其余 23 个场景作为训练集。
- 重训 TTT-QKV 和 Plain QKV，直到过拟合。

**观察**

- 训练集可过拟合，但测试泛化没有改善。
- 模型倾向直接输出场景焦距答案，而不是学习相邻帧变化关系。

**诊断**

- 逐帧绝对焦距监督提供的是答案，不是可验证的变化机制。
- 需要 pairwise-change、symmetry、triangle consistency 和 anchored integration。
- 过拟合训练集不能证明方法有效。

### 4.9 文献调研与 A/B/C 误差分解

**实施策略**

- 调研 GeoCalib、DM-Calib、FocalPose++、ROS-Cam、NeRFtrinsic Four、CamP、fCOP、fundamental-matrix focal self-calibration 等。
- 将 focal curve 误差分解为 shape、component offset、cross-component 三部分。

**观察**

- 070：shape 占平方误差 `57.33%`，offset `33.24%`，cross `9.43%`。
- 523：shape `23.1%`，offset `82.4%`，cross `-5.4%`。
- 070 baseline anchored median `18.33%`；PF offset-only `53.45%`；PF pair weak edge `41.74%`。
- 523 baseline `7.32%`；PF offset-only `43.49%`；PF pair weak edge `10.31%`。

**诊断**

- 070 的主要问题是 component 内 shape 误差；523 的主要问题是 component offset。
- PF 没有稳定改善 offset。
- Perspective Fields 是单图先验，不是几何约束。
- 不同场景需要不同误差来源分析，不能用单一指标概括。

### 4.10 直接相似变换对齐与负控制

**实施策略**

- 整图直接相似变换：`I_j(c+sR(p-c)+t)≈I_i(p)`。
- inverse warp：`target(x)=source(c+exp(-a)R(theta)(x-c)-t)`，`exp(a)=f_j/f_i`。
- 参数 `[log_s, theta, tx, ty]`，主点固定图像中心。
- 多尺度金字塔、ECC affine 粗初始化、投影回相似变换、robust photometric refinement。
- 6×8 grid consistency、local zoom fits、static-cell selection。
- 静态验收、多起点、coarse/init stability、overlap 和最大连续动态区域检测。

**观察**

- 合成正控制：8/8 accepted，median abs log error `5.4969e-06`，R@10 `1.0`。
- 完整相邻图 070：direct accepted `206/219`，SIFT `182/219`，direct rescued 26，both rejected 11。
- 完整相邻图 523：direct accepted `194/219`，SIFT `179/219`，direct rescued 38，both rejected 2。
- 静态负控制最终 `passed=true`：pure zoom 接受且准确；low overlap 拒绝；large dynamic/parallax 拒绝。

**诊断**

- 直接对齐存在局部极小值，出现 `0.666`、`0.277`、`0.920`、`1.13`、`1.25` 等不合理 scale。
- 动态物体、视差/非平面、模糊、大缩放/裁剪会破坏全局相似模型。
- 单全局 scale 在相机平移/视差存在时只是全局平均 zoom，不严格等于焦距比。
- target-valid coverage 不等于 source-footprint coverage；2.2× crop 的 source footprint 约 `0.207`。
- 零独立支持下的零 spread 不是稳定性证据。
- 负控制通过只证明验收机制有效，不证明真实数据融合有效。

### 4.11 calibrated / hierarchical / multi-pair component-offset fusion

**实施策略**

- `_calibrate_direct`：用 direct-minus-SIFT median bias、MAD  dispersion、权重归一化和 bias subtraction 校准 direct 边。
- `_component_internal_curves`：每个 SIFT component 独立积分，局部首帧固定为 0。
- `_component_offset_curve`：用 direct cross-component edges 减去 SIFT internal shape 后估计 offset。
- component edge weight：`median_sift_weight * sqrt(support_count) * exp(-(support_mad/.02)^2)`。
- multi-pair fusion：多个独立跨分量 frame pairs 替代单一 adjacent edge offset；按 SIFT component pair 分组；至少两个独立 pair 在 tolerance 内一致才接受。

**观察**

- 原始 8-variant fusion 没有一致改善两个场景。
- calibrated/hierarchical fusion 也没有同时改善两个场景的 median、R@10、shape RMSE。
- direct common-edge pair error 略低，但 070 有正 bias。
- 增加 direct edges 会改变 component offsets 和全局最小二乘平衡。
- 真实 multi-pair fusion 失败：`no multi-pair direct component offsets accepted`。

**诊断**

- direct 边与 SIFT 边权单位差异很大，不能当作相同置信概率。
- common-edge 误差更低不代表跨分量 offset 更可靠。
- 多对一致性要求真实数据中没有足够支持。
- 该路线未产生可部署改善，最终停止。

## 5. 最终保留与放弃

### 保留

- pre-bridge Feature SIFT 图匹配生产版本。
- 首训练帧锚定。
- adjacent-first gap schedule。
- 全分辨率优先、半分辨率回退。
- robust graph integration。
- 显式断开图先验报告。
- 所有历史实验脚本、JSON、日志和报告。

### 放弃进入生产

- component bridges。
- 直接相似变换对齐。
- calibrated/hierarchical/multi-pair fusion。
- RoboTTT/QKV-TTT 作为当前主路线。
- VGGT-Ω（相关代码、数据、输出、日志和权重已删除，不得恢复）。
### 4.27 新路线预分析（2026-12-14）

**实施策略**

- 用户提出 12 条跨界路线：离焦 PSF/CoC、频谱坡度、电机物理样条、PLL/EKF、全局因子图/FDI、紧耦合、轨迹扩散、对抗判别器、率失真加权、异构预算调度、退火、下一帧预测。
- 先判断每条路线是否增加独立观测、降低真实自由度，还是仅改变优化方式。
- 只读统计两个场景 GT 轨迹的差分、二阶差分和低维样条近似误差。
- 只读计算简单梯度/Laplacian/高频统计与 GT log-focal 的相关性。

**观察**

- 070/523 的 anchored median 分别为 18.12%/9.18%，并非都卡在 20%。
- GT 相邻帧 log-focal 差分标准差为 0.0977/0.0790，存在快速变焦和拐点。
- 5 个全局三次样条控制点的 GT 近似 log-RMSE 为 0.515/0.613，固定 3–5 维全局样条不成立。
- 简单 Laplacian variance 与 log-focal 的相关为 -0.774/-0.791，高频梯度占比相关为 +0.599/+0.435；但这些统计尚未控制场景内容、深度、对焦、运动模糊和压缩，不能视为工具变量。
- EKF、因子图、FDI、退火和紧耦合本身不创造新的可观测信息。
- VGGT-Ω 已明确放弃，异构预算调度路线排除。

**诊断**

- 真正可能破局的是独立模糊/频谱观测，或被数据支持的低维轨迹约束。
- PSF 同时受焦距、深度、光圈、对焦距离和运动模糊影响，必须先做工具变量审计。
- 样条 + EKF 适合去噪和不确定性消融，不能补齐断开分量的 offset。
- 轨迹扩散和对抗判别器属于先验，不能替代图像证据。
- 推荐先做 oracle 分解，再决定是否实现新路线。

### 4.28 实验 A：冻结 Feature 图上的 GT pair-ratio oracle（2026-12-14）

**实施策略**

- 新增独立诊断脚本 `experiment_a_gt_pair_ratio_oracle.py`，不修改生产 Feature 代码。
- 复用历史 prior 的完整 accepted graph、边权、曲率、断开图处理和 robust integration。
- 仅在冻结图之后，将每条边的 `log_ratio` 替换为 GT `log(f_j/f_i)`。
- 用无替换 control 验证基线复现，并比较全局指标与分量内 shape/offset 分解。

**观察**

- 生产 Feature SHA-256 前后均为 `4874420beccad43fcc5ba44e3fba9d165c5db23e096a4429ca41b8bcdcf27ef4`。
- 两个场景的 baseline control 均为 `max_g_diff=0.0`。
- 070 anchored median `18.12% -> 14.32%`，R@10 `34.09% -> 49.55%`。
- 523 anchored median `9.18% -> 0.88%`，R@10 `54.09% -> 75.00%`。
- GT pair oracle 后，070/523 的 shape 误差占比分别降至 `0.00015%` 和 `0.0678%`；剩余误差几乎全部是 component offset。
- 070 的 worst-frame error 反而增大，说明精确 pair ratio 会更清楚地暴露未解决的分量 offset。

**诊断**

- 估计 pair-ratio 噪声解释了几乎全部分量内 shape 误差。
- 当前 integrator 在观测精确时几乎完美，不是主要瓶颈。
- 断开分量的 offset 仍是全局误差主因，且无法由不跨分量的 pair ratio 消除。
- 只改善 pair 精度收益有上限；下一步应做实验 B，直接量化修复 component offset 的最大收益。
- 完整报告见 `EXPERIMENT_A_GT_PAIR_RATIO_ORACLE.md`，结果见 `experiment_a_gt_pair_ratio_oracle/{070,523}.json`。

### 4.29 实验 B：GT component-offset oracle（2026-12-14）

**实施策略**

- 冻结历史 Feature prior 的图拓扑、pair 和 baseline `g`。
- 对每个非锚定分量，用 GT 均值 offset 替换 baseline 均值 offset。
- 锚定分量保持 `g_0=0`；非锚定分量内部 centered shape 保持不变。
- 增加 shape control：070/523 最大 centered-shape 变化分别为 `8.88e-16` 和 `2.66e-15`。

**观察**

- 070 anchored median `18.12% -> 13.99%`，R@10 `34.09% -> 42.27%`，shape RMSE `0.3056 -> 0.2048`。
- 523 anchored median `9.18% -> 3.34%`，R@10 `54.09% -> 82.73%`，shape RMSE `0.2450 -> 0.0738`。
- B oracle 后 offset 平方误差占比：070 `0.0172%`，523 `0.00244%`。

**诊断**

- 523 的主要瓶颈是 component offset；只修复 offset 就有较大上界收益。
- 070 不是单纯 offset 问题；B 后 shape 占剩余平方误差约 `99.98%`，anchored median 仍为 `13.99%`。
- B 是诊断上界，不证明图像中有可部署的 offset 证据。
- 结果见 `experiment_b_gt_component_offset_oracle/{070,523}.json`。

### 4.30 实验 C：GT spline-parameterization oracle（2026-12-14）

**实施策略**

- 对 GT anchored log-focal 曲线拟合均匀节点自然三次样条。
- 控制值直接取节点处 GT，测试不同节点数的近似误差下界。

**观察**

- 5 节点 log-RMSE：070 `0.5277`，523 `0.6123`。
- 12 节点：070 `0.3677`，523 `0.3249`。
- 20 节点：070 `0.1681`，523 `0.1355`。
- 30 节点：070 `0.1181`，523 `0.0714`。
- GT 一阶差分 std `0.0977/0.0790`，二阶差分 std `0.0514/0.0365`。

**诊断**

- 固定 3–5 维全局样条不成立，即使控制值来自 GT 也不够。
- 需要自适应/分段节点或更高维参数化。
- 样条 + EKF/PLL 只能去噪或做不确定性消融，不能补齐断开分量 offset。
- 结果见 `experiment_c_gt_spline_oracle/{070,523}.json`。

### 4.31 实验 D：PSF 元数据与频谱通道审计（2026-12-14）

**实施策略**

- 审计两个场景 `camview/*.npz` 的字段。
- 统计 `fx` 与 `focus_distance`、`focal_length`、`CFL` 的关系。
- 计算 Laplacian、梯度、高频能量与 log-focal 的原始及一阶差分相关性。

**观察**

- NPZ 只有 `K,T,HW,focus_distance,focal_length,LFL,CFL`。
- 没有 aperture、depth、motion blur 元数据。
- 070/523 的 `corr(fx,CFL)` 均为 `1.0000`；`corr(fx,focus_distance)` 为 `0.0272/0.3650`。
- 原始 Laplacian 相关为 `-0.5365/-0.7526`，一阶差分相关为 `+0.2360/-0.6451`。
- 原始高频能量比相关为 `-0.6509/-0.2766`，一阶差分相关为 `-0.0077/-0.4256`。

**诊断**

- 频谱原始相关可能受慢速内容/场景漂移影响，差分相关跨场景不一致。
- 缺少光圈和深度，无法计算 defocus CoC；缺少 motion blur 元数据，无法分离模糊来源。
- 频谱特征还受纹理、曝光、压缩、分辨率、后处理和对焦影响。
- D 路线目前不能作为独立焦距观测接入因子图。
- 结果见 `experiment_d_metadata_spectral_audit/{070,523}.json`，完整报告见 `EXPERIMENT_BCD_ORACLE_AND_METADATA_AUDIT.md`。

### 4.32 实验 E：密集光流变焦分解（2026-12-14）

**实施策略**

- 新增独立脚本 `experiment_e_optical_flow_zoom.py`，不修改生产 Feature 代码。
- 对相邻帧估计 DIS 密集光流，在原图像素单位下联合拟合径向变焦、平移和残余旋转。
- 使用 IRLS 与 inlier 二次拟合；flow inlier ratio ≥ 0.20 才接受 pair。
- 接受边复用生产 `integrate_curve`，曲率 0.03；另报告有效连续前缀的直接累积和。
- GT 只用于图像侧估计完成后的评估；`log1p(a)` 仅作为有限 ratio 近似诊断值。

**观察**

- 070/523 均为 219/219 valid pairs。
- 070 log1p pair corr `0.7855`，median abs log error `0.02536`，R@10 `91.32%`。
- 523 log1p pair corr `0.9360`，median abs log error `0.01561`，R@10 `94.98%`。
- 070 积分后 anchored median `89.07%`、R@10 `15.91%`；直接累积为 `83.91%/16.36%`。
- 523 积分后 anchored median `29.44%`、R@10 `23.64%`；直接累积为 `28.10%/25.91%`。
- 070 GT 相邻 log-ratio 总和 `-1.7166`，光流总和 `-0.3597`；523 为 `-1.9841/-0.2678`。
- 070 pair 202 最大误差 `0.4541`，GT `+0.3818`、光流 `-0.0723`；523 在 pair 147–149 明显低估快速变焦。

**诊断**

- 光流包含较强的局部变化信息，但当前简单仿射/旋转模型不能可靠恢复有限变焦。
- 大幅离群点和积分漂移使全局曲线远差于 Feature baseline。
- 不能把光流直接接入生产；后续需先解决有限变焦模型、运动/景深/遮挡分离和图像侧 pair 置信度。
- 结果见 `experiment_e_optical_flow_zoom/{070,523}.json`，完整报告见 `EXPERIMENT_EF_NEW_OBSERVATION_CHANNELS.md`。

### 4.33 实验 F：单图分量中位数 offset 先验（2026-12-14）

**实施策略**

- 新增独立脚本 `experiment_f_single_image_component_prior.py`，复用已有 ParamNet 缓存。
- 在 Feature 分量内计算单图 log-focal 中位数，默认只分析 size ≥ 5 的分量。
- predicted shift 把 ParamNet 分量中位数对齐到 Feature baseline 当前分量中位数，不使用 GT。
- GT-offset oracle 只平移非锚定分量到 GT 均值，锚定分量保持不动。
- 同时审计分量内 ParamNet MAD、GT std 和原始 offset 误差。

**观察**

- 070/523 各有 5 个 usable components，分别覆盖 190/183 帧。
- 分量级 pred/GT corr 为 `0.4261/0.9100`，raw offset median abs 为 `0.6692/0.6989`。
- pred MAD median 为 `0.2255/0.0958`，GT std median 为 `0.3736/0.2810`。
- 070 predicted-shift anchored median `39.32%`、R@10 `4.09%`；baseline 为 `18.12%/34.09%`。
- 523 predicted-shift anchored median `66.29%`、R@10 `2.27%`；baseline 为 `9.18%/54.09%`。
- GT-offset oracle：070 `19.18%/35.45%`，523 `7.14%/68.18%`。

**诊断**

- 523 分量级相关高不等于绝对 offset 可恢复；原始 offset 误差仍约 0.70 log。
- 070 多个分量内部 ParamNet MAD 很大，常数偏差假设不成立。
- predicted-shift 在两场景都严重劣化，不能作为可部署 offset 修正。
- 单图绝对焦距与 Feature 相对变化是不同通道，当前不能直接融合。
- 结果见 `experiment_f_single_image_component_prior/{070,523}.json`，完整报告见 `EXPERIMENT_EF_NEW_OBSERVATION_CHANNELS.md`。

### 4.34 实验 G：log-polar 相位相关（2026-12-15）

**实施策略**

- 新增独立脚本 `experiment_g_log_polar_zoom.py`，围绕图像中心重采样到 `(rho, theta)`。
- 使用二维相位相关峰值估计 rho/theta 平移，纯变焦换算为 `log_ratio = shift_px * log(r1/r0) / radial`。
- 只在已知困难帧对上运行；GT 在估计完成后用于评估。

**观察**

- 070：12 对，median abs log error `0.485220`，RMSE `0.525101`，R@10 `0.0%`，sign accuracy `25.0%`。
- 523：10 对，median abs log error `0.412689`，RMSE `0.473456`，R@10 `20.0%`，sign accuracy `0.0%`。
- 070 pair 109 预测 `-0.449650`、GT `+0.395586`；523 pair 147 预测 `+0.338060`、GT `-0.361845`。

**诊断**

- 当前实现没有可靠处理旋转、平移、遮挡、主点误差和径向非刚性变化。
- 523 符号准确率为 0%，失败不是轻微幅值偏差。
- 不能仅凭 log-polar 理论性质接入生产。
- 结果见 `experiment_g_log_polar_zoom/{070,523}.json`。

### 4.35 实验 H：光流常数 bias 结构审计（2026-12-15）

**实施策略**

- 新增独立脚本 `experiment_h_flow_bias_audit.py`。
- 比较光流误差的 mean、median、加权 median，并检查幅度、inlier、residual MAD、模糊和帧序相关性。
- GT 仅用于诊断残差和 oracle bias 参考。

**观察**

- 070：219 对，weighted median bias `-0.215980`，mean `+0.006196`，median `+0.004477`，residual std `0.071673`，MAD `0.036660`。
- 523：219 对，weighted median bias `+0.006628`，mean `+0.007837`，median `+0.008140`，residual std `0.048426`，MAD `0.018832`。
- 070 幅度分箱 mean error：`0.009398/-0.003102/-0.004535/0.022463`；523：`0.004032/0.002744/0.009364/0.014844`。

**诊断**

- 常数 bias 只能解释部分误差。
- 070 的 weighted median 与 mean/median 严重不一致，是低误差子集被高权重主导，不能当作全局 bias。
- 523 残差仍随幅度和模糊代理增加，需要结构化模型。
- 结果见 `experiment_h_flow_bias_audit/{070,523}.json`。

### 4.36 实验 I：Feature + 光流联合因子图（2026-12-15）

**实施策略**

- 新增独立脚本 `experiment_i_joint_flow_factor_graph.py`。
- Feature 边为 `x_j-x_i=log_r`，光流边为 `x_j-x_i+b=a_hat`。
- 比较 baseline、bias=0、图像侧公共 bias 和 GT-bias oracle。
- 修正并验证 free-bias rank/gauge 审计。

**观察**

- 070 baseline anchored median/R@10/shape RMSE：`0.181242/34.09%/0.305630`。
- 070 bias=0：`0.645922/10.91%/0.511438`；image-common：`0.492370/10.00%/0.535822`；GT oracle：`0.485037/17.73%/0.614976`。
- 523 baseline：`0.091846/54.09%/0.245004`。
- 523 bias=0：`0.244056/28.18%/0.417395`；image-common：`0.261636/24.55%/0.428165`；GT oracle：`0.338930/14.55%/0.319046`。
- 修正后 unanchored rank `220`、nullity `1`，gauge `delta x_t=c, delta b=0`，gauge residual 约 `2.27e-13`；anchored rank `221`、nullity `0`。

**诊断**

- 此前“自由 b 与 x 的绝对 gauge 不可辨识”的结论不成立，已纠正。
- 对残差 `x_j-x_i+b-a_hat`，normal matrix 交叉项应为 `A[i,b]-=w, A[j,b]+=w, A[b,b]+=w`。
- 首帧 anchor 消除常数 x gauge；公共 Feature/光流边使锚定后的 b 可辨识。
- 即使 GT-bias oracle 也显著劣于 baseline，说明核心问题是光流逐对观测和权重，而不是 bias 是否可辨识。
- 结果见 `experiment_i_joint_flow_factor_graph/{070,523}.json`。

### 4.37 实验 J：交叉验证剔边与边界连续性（2026-12-15）

**实施策略**

- 新增独立脚本 `experiment_j_crossval_boundary.py`。
- 在 Feature/光流公共边上用图像侧 bias 对齐后，按固定阈值 `0.03/0.05/0.08/0.12` 剔除不一致边。
- 在联合光流曲线上扫描 Feature 分量交界零差分弱因子，权重 `0.001–0.1`。
- GT 只用于最终评估。

**观察**

- 070 baseline：anchored median `0.181242`、R@10 `34.09%`、shape RMSE `0.305630`。
- 070 阈值 `0.03/0.05/0.08/0.12` 分别移除 `67/34/9/5` 条边，anchored median 为 `2.340020/3.495889/0.675322/0.493860`。
- 523 baseline：`0.091846/54.09%/0.245004`。
- 523 四个阈值分别移除 `52/24/9/4` 条边，shape RMSE 为 `0.690784/0.834317/0.431385/0.344616`。
- 边界权重 `0.001–0.1` 几乎不改变联合光流结果。

**诊断**

- 交叉验证剔边在两个场景都造成严重退化，主要破坏图连通性和曲线形状。
- 边界连续性弱因子无法挽救已退化的联合光流曲线。
- 不能把“过滤更多边”当作更稳健，也不能用弱先验替代跨分量图像证据。
- 结果见 `experiment_j_crossval_boundary/{070,523}.json`。

G/H/I/J 完整报告见 `EXPERIMENT_GHIJ_FOLLOWUP_ROUTES.md`。

### 4.38 实验 L：ratio motion model 审计（2026-12-15）

**实施策略**

- 新增独立脚本 `experiment_l_ratio_motion_model_audit.py`，冻结 production SIFT
  correspondences，只比较 M0 scale+translation、M1 similarity、M2 full affine、
  M3 homography。
- 增加固定物理约束：scale `[1/8,8]`、affine/homography condition number `<=20`、
  非有限或负尺度拒绝。
- 增加 pair set、逐边 diagnostic、graph 和最终 `g` 四层 production control。
- 新增 `experiment_l_synthetic_controls.py`，覆盖精确 zoom/translation/rotation、
  非平面 3D、旋转补偿误差、打乱对应点和局部离群负控制。
- GT 只用于拟合后评估，不参与匹配、拟合、筛选或参数选择。

**观察**

- 070/523 production control 均通过：pair log-ratio 最大差 `0`，最终 `g` 最大差
  分别 `6.24e-10` 和 `2.19e-11`。
- 合成精确几何中 M0/M1/M2 的 log-ratio 误差均 `<1e-5`；M0 全部被接受。
- M2 在 4 个 zoom+rotation case 中 ratio 正确但 coverage 验收失败；M3 仅 5/12
  个精确 case 被接受。
- 非平面 3D 的 M0/M1/M2 误差约 `0.061–0.063` 且全部拒绝；两个负控制全部拒绝。
- 070 M2 accepted pair 从 185 降至 153，但 graph components 从 35 增至 67，
  anchored median 从 `0.181242` 恶化到 `0.788929`。
- 523 M2 accepted pair 从 188 降至 118，graph components 从 32 增至 102，
  anchored median 从 `0.091846` 恶化到 `0.274213`。
- 523 M3 仅接受 4 条边并使首帧孤立，明确记录无绝对 gauge，不伪造曲线。

**诊断**

- 更灵活运动模型在 accepted pair 子集上可降低 ratio error，但会打碎图并严重
  恶化最终曲线。
- M1 没有真实数据收益；M3 的焦距比标量不可辨识且实现不稳定。
- 当前优先级应是升级 matcher，而不是继续放宽 motion model 或图积分。
- 完整报告见 `EXPERIMENT_L_RATIO_MOTION_MODEL_AUDIT.md`。

### 4.39 实验 K：LightGlue learned matcher（2026-12-15）

**实施策略**

- 新增独立脚本 `experiment_k_learned_matcher_ratio.py`，只替换 matcher，不修改
  production Feature 代码。
- SIFT 控制组直接复用 production 特征、匹配、拟合、图积分和评估。
- LightGlue 使用同一批 production SIFT keypoint，本地 Kornia 0.8.2 和官方
  `sift_lightglue_v0-1_arxiv.pth` 权重。
- 对 descriptor 副本做 RootSIFT，使用 `scales=kp.size`、
  `oris=deg2rad(kp.angle)` 和原图全分辨率坐标。
- LightGlue confidence 只作为 robust fit 权重；第一轮不调阈值、不用 GT 筛选。
- K1 冻结历史 accepted pairs；K2 复现 production adjacent-first gap schedule。

**观察**

- 070/523 SIFT K1/K2 production control 均通过：pair set、graph、pair log-ratio
  和最终 `g` 完全复现，最大差均为 0。
- synthetic：LightGlue 保持 79/79 accepted 和连通图；shape RMSE 略好，但 pair
  ratio 和 anchored median 略差。
- 070：LightGlue K1/K2 accepted 141/143，graph components 79/77，anchored median
  恶化到 `0.462782/0.483702`，R@10 降到 `4.09%`。
- 523：LightGlue K1/K2 accepted 54/58，graph components 166/162，首帧孤立，
  无法形成有效绝对焦距曲线。
- 两个真实场景、两套协议的跨原 Feature 分量新边均为 0。
- 共同 accepted pairs 上，LightGlue 更准比例仅约 `0.7%–1.9%`；全 accepted
  子集的中位数改善来自拒绝大量原 SIFT 边，存在幸存者偏差。

**诊断**

- LightGlue 在真实场景只返回约 26–39 个 matches，大量 pair 因 matches 不足或
  几何验收失败被拒绝，图严重碎裂。
- 没有新增跨分量证据，因此不可能解决 component offset。
- 分量内 shape 的局部改善是图碎裂后的统计假象，全局 anchored 指标严重恶化。
- 本轮结果只针对 LightGlue + production SIFT keypoints + RootSIFT + 固定阈值，
  不能外推为所有 learned matcher 都无效。
- 完整报告见 `EXPERIMENT_K_LEARNED_MATCHER_RATIO.md`。

## 6. 代码清理记录（2026-12-14）

用户要求清理不再使用的代码。清理范围仅为已放弃路线的 Python 实验脚本及其 `__pycache__` 字节码；所有报告、JSON、日志、checkpoint、图像、CSV、NPZ、实验输出目录均保留，`feature_focal_trend.pre_restore_20261214.py` 恢复备份保留，`7dgs/` 未修改。

删除的 27 个脚本：

- Direct alignment / fusion（8）：`direct_zoom_alignment.py`、`run_direct_zoom_adjacent.py`、`evaluate_direct_zoom_alignment.py`、`validate_direct_zoom_negative_controls.py`、`compare_direct_zoom_graph.py`、`calibrated_direct_fusion.py`、`multi_pair_component_fusion.py`、`visualize_component_fusion.py`。
- Component bridges（5）：`diagnose_feature_bridges.py`、`inspect_feature_bridge_failures.py`、`validate_feature_component_bridges.py`、`visualize_feature_bridges.py`、`experiment_c_robust_geometry.py`。
- RoboTTT / QKV-TTT / pairwise-change（7）：`focal_ttt_qkv.py`、`focal_ttt_real_data.py`、`focal_ttt_real_train.py`、`focal_ttt_debug_finite.py`、`focal_pair_change.py`、`summarize_focal_ttt_pilot.py`、`summarize_focal_ttt_long.py`。
- 早期焦距优化 / PF（3）：`learn_focal_cd.py`、`learn_focal_joint.py`、`pf_init_focals.py`。
- Implicit epipolar（2）：`epipolar_focal_audit.py`、`implicit_focal_experiments.py`。
- Bridge 时代 A/B 诊断（2）：`experiment_a_error_decomposition.py`、`experiment_b_learned_relative_prior.py`。

保留的生产/评估脚本：`feature_focal_trend.py`、`run_feature_matching_ab.py`、`eval_influx.py`、`sweep_focal.py`、`report_influx.py`、`influx_synth_to_dnerf.py`、`influx_synth_scan.py`、`select_scenes.py`、`run_stage1.py`、`run_stage2.py`、`smoke_read_influx.py`、`run_experiments.py`。另保留与当前 Feature API 兼容的 `diagnose_blur_matching.py` 和暂未确认废弃的 `select_scenes_v2.py`。

清理验证：

- 当前 `feature_focal_trend.py` SHA-256 仍为 `4874420beccad43fcc5ba44e3fba9d165c5db23e096a4429ca41b8bcdcf27ef4`，未被用户或格式化器改变。
- 保留脚本 `compileall` 通过，退出码 0。
- 清理后 synthetic baseline 回归通过：shape RMSE `0.0095793804`、shape correlation `0.9999032086`、anchored median error `0.0001562367`、R@10 `1.0`，与恢复时完全一致。
- 未启动新的 7DGS 训练。

## 7. 后续约束

- 只有 Feature 指标恢复并验证后，才考虑生成 intrinsics。
- 生成 intrinsics 必须显式传入第一个训练帧 `anchor_focal`。
- 当前没有活跃 7DGS 训练，不自动启动。
- 不把 PSNR 提升作为焦距学习成功的证据。
- 不把断开图插值称为图像证据。
- 不恢复已放弃的 VGGT-Ω。

# Ratio 运动模型审计清单：similarity vs affine vs homography

日期：2026-12-15

状态：审计已完成，070/523 production control 均通过。生产 Feature 代码保持不变。完整结果见 `EXPERIMENT_L_RATIO_MOTION_MODEL_AUDIT.md`；后续 Learned Matcher 实验 K 已完成，见 `EXPERIMENT_K_LEARNED_MATCHER_RATIO.md`。

## 1. 当前被审计的模型

生产 `fit_pair_zoom` 的初始化使用 `cv2.estimateAffinePartial2D`，但最终优化是：

$$q = (p_0-c)R_{ij}^{\mathsf T}r_{ij}+c+t_{ij},\qquad
\log r_{ij}=g_j-g_i.$$

其中 `R_ij` 来自已知 pose 的小旋转近似。因此最终模型是
**已知旋转补偿 + 各向同性 scale + translation**，不是 full affine，也不是
homography。初始化使用 affine-partial 不代表最终拟合了完整 affine。

审计目标不是直接换成“更高级”的模型，而是判断剩余误差来自：

1. 对应点本身错误；
2. 真实运动超出 scale+translation；
3. 已知旋转补偿不准确；
4. 非平面深度/视差；
5. 主点误差或镜头畸变；
6. 鲁棒拟合/接受规则。

## 2. 模型候选

所有候选必须使用同一批对应点、同一主点、同一旋转补偿和同一空间覆盖统计。

### M0：当前 production 模型

- 已知 `R_ij`；
- 参数 `[log r, tx, ty]`；
- 各向同性缩放；
- 作为基准。

### M1：无旋转补偿的 similarity

- 参数 `[log s, theta, tx, ty]`；
- `q = s R(theta)(p0-c) + c + t`；
- 用于量化 pose 旋转补偿是否真的有帮助。

注意：M1 的旋转与已知 `R_ij` 可能重复参数化。若同时固定 `R_ij` 又拟合旋转，
必须明确是“残差旋转”还是“总旋转”，不能把两者混为一项。

### M2：已知旋转补偿 + full affine

$$q=(p_0-c)R_{ij}^{\mathsf T}A+c+t.$$

- `A` 为一般 2x2 矩阵；
- 诊断 shear、各向异性缩放、局部透视和主点误差；
- 焦距比只能从 `A` 的某个标量定义提取，例如 `sqrt(det A)` 或对角均值；
- 必须说明选择依据，不能事后挑选最接近 GT 的标量。

### M3：已知旋转补偿 + homography

$$q=\mathcal H\left((p_0-c)R_{ij}^{\mathsf T}\right)+c.$$

- 参数为 2D homography；
- 需要归一化坐标、固定尺度规范和足够空间覆盖；
- 对平面/局部区域可能更合适，对非平面 3D 场景可能过拟合；
- 不能把全图 homography 的某个标量直接当作物理焦距比而不说明假设。

### M4：分块/局部模型

- 将图像划分为固定网格或空间簇；
- 每个区域独立拟合 scale+translation 或局部 affine；
- 检查不同区域的 ratio 是否一致；
- 用于诊断动态物体、视差、重复结构和主点误差，不直接作为最终焦距曲线。

## 3. 合成正控制

在真实数据前，必须先证明模型和实现正确。

### 3.1 纯缩放

- 固定纹理、固定主点、无旋转和平移；
- 已知 `r` 覆盖大、中、小倍率；
- M0/M1/M2/M3 都应恢复正确 ratio；
- 检查 M2/M3 是否因参数冗余产生不稳定分解。

### 3.2 缩放 + 平移

- 验证 translation 不会污染 principal-point-centred scale；
- 特别检查主点偏离图像中心的情况。

### 3.3 缩放 + 旋转

- 分别测试已知旋转补偿正确、近似正确和错误三种情况；
- 量化 M0 对旋转补偿误差的敏感性。

### 3.4 非平面 3D 正控制

- 使用已知 3D 点、相机 pose 和逐帧 focal 生成对应点；
- 比较各模型的 ratio 偏差；
- 若 M3 明显更好，仍需检查它是否只在特定深度/区域有效。

### 3.5 负控制

- 打乱对应点、重复纹理错误匹配、局部遮挡；
- 证明更灵活的 M2/M3 不会仅凭更低 reprojection error 就产生正确 ratio。

## 4. 真实数据审计协议

### 4.1 数据与 pair

- 场景：070、523；
- 使用历史 Feature prior 的 accepted pairs，保证与 A 的分解一致；
- 另外单独审计 baseline 拒绝但 raw matches 存在的困难 pair，避免只分析幸存边；
- GT focal 只用于最终评分和明确标注的 oracle 分解。

### 4.2 每个 pair 必报

- matches、inliers、inlier ratio；
- median/P90 reprojection error；
- source 和 target 两侧空间覆盖；
- 估计 `log_ratio` 与 GT `log_ratio` 的差；
- M0/M1/M2/M3 的估计差和接受/拒绝结果；
- 参数条件数、homography 归一化残差和边界外推风险。

### 4.3 分层统计

至少按以下维度分箱：

- gap；
- GT zoom 幅度；
- 图像模糊代理；
- 匹配覆盖；
- 相机旋转量；
- 动态/重复内容的人工或独立诊断标签；
- 原 Feature 图的分量边界。

不能只给全场景中位数，必须检查改善是否集中在少数容易 pair。

## 5. 关键判别问题

1. **M2/M3 的 reprojection error 更低，是否伴随 ratio 更准？**
   - 若否，说明更低拟合误差不等于更好的焦距观测。
2. **M1 是否显著优于 M0？**
   - 若是，当前 pose 旋转补偿或模型约束有问题；若否，不要增加自由旋转。
3. **M2 的 shear/各向异性是否与 GT ratio 改善相关？**
   - 若只降低残差但引入尺度歧义，不能接入。
4. **M3 的收益是否集中在平面区域？**
   - 若是，需要局部模型或平面分割，而不是全图 homography。
5. **失败是否集中在少数 pair？**
   - 若是，优先诊断对应点和动态内容，而不是全局更换模型。
6. **更灵活模型是否连接了原本断开的帧？**
   - 只有新增可靠跨分量边才可能改善 offset；必须单独报告。

## 6. 与 Learned Matcher 实验的关系

先运行 M0–M3 审计，再运行 LightGlue 替换。若当前运动模型在真实数据上系统性
偏差，learned matcher 提供更多点也可能放大偏差；若 M0 已足够，只有对应点质量
是瓶颈，learned matcher 的优先级更高。

两项实验都不得修改生产 `feature_focal_trend.py`，且必须复用同一套最终评估。

# Feature 相对焦距趋势方法：相关工作调研

调研日期：2026-12-13

## 结论

**没有检索到与我们的 Feature 方法完全相同的已发表流程。** 更准确地说，目前找到的是若干相邻工作，而不是该方法的直接复现。

我们的方法可以概括为：

1. 在图像特征匹配点上拟合相邻或跨帧的相似变换/局部仿射变换；
2. 将匹配点对关于主点的缩放解释为焦距比：
   $$r_{ij}=f_j/f_i;$$
3. 用已知相机旋转补偿图像旋转；
4. 取对数后得到
   $$\log r_{ij}=g(t_j)-g(t_i);$$
5. 在帧图上做鲁棒积分，并加入时间二阶差分先验；
6. 用第一帧焦距固定绝对尺度：
   $$f_t=f_0e^{g(t)},\qquad g(0)=0.$$

其中，**成对缩放估计、PTZ 在线标定、多视图自标定、图优化和第一帧尺度锚定都是已有思想**。我们没有理由把这些基础组件本身称为创新。

我们可能形成差异化的地方是这一整套组合：

> 不依赖学习式单图焦距预测，也不依赖完整三维 BA；从图像特征匹配直接恢复相对焦距比，在旋转补偿后做鲁棒帧图积分，用第一帧标定绝对尺度，并将该曲线作为动态 7DGS 的逐帧内参。

不过，这只能称为“具有潜在新颖性的组合”，**不能仅凭本轮检索就宣称首创**。还需要补充 Google Scholar、CVF/ICRA/IROS 全文和引用网络检查，尤其是 PTZ 标定与视频自标定工作的正文。

## 最接近的相关工作

| 工作 | 与我们的相同点 | 关键差异 | 判断 |
|---|---|---|---|
| **Continuous Localization and Mapping of a Pan Tilt Zoom Camera for Wide Area Tracking**，Lisanti et al.，[arXiv:1401.6606](https://arxiv.org/abs/1401.6606) | 从视觉内容连续估计 PTZ 相机的 scale/position；处理快速运动、大幅缩放、背景变化；不依赖与视频同步的云台读数 | 面向平面世界中的目标跟踪和连续 PTZ 标定，建立目标 3D 平面位置与图像尺度/位置的关系；不是从特征点对恢复整段视频的 `log f_t` 曲线 | **最接近的“连续 zoom 标定”思想**，应重点引用和继续核对正文 |
| **PTZ-Calib: Robust Pan-Tilt-Zoom Camera Calibration**，Guo et al.，ICRA 2025，[arXiv:2502.09075](https://arxiv.org/abs/2502.09075) | 自动估计 PTZ 相机参数；离线用增量 BA，在线把新视角标定作为重定位问题 | 依赖多参考图像、三维 BA/重定位和可选地理参考；不是仅由特征匹配估计焦距比曲线 | 证明 PTZ 自标定是成熟问题，但技术路线不同 |
| **Self-Supervised Camera Self-Calibration from Video**，Fang et al.，[arXiv:2112.03325](https://arxiv.org/abs/2112.03325) | 从原始视频自监督估计相机内参，避免人工标定 | 学习式回归**每段序列**的相机模型参数，通过视图合成优化；不是特征尺度图积分，也不是显式连续焦距曲线 | 属于学习式视频自标定，不是本方法 |
| **A Minimal Solution for Two-view Focal-length Estimation using Two Affine Correspondences**，Barath et al.，[arXiv:1706.01649](https://arxiv.org/abs/1706.01649) | 使用局部仿射/点对应关系估计焦距 | 两视图、共同焦距、半标定相机；求解基本矩阵和共同焦距，不估计随时间变化的焦距曲线 | 说明“仿射对应 → 焦距”不是新思想，但问题设定不同 |
| **A linear method for camera pair self-calibration and multi-view reconstruction with geometrically verified correspondences**，Melanitis & Maragos，[arXiv:1906.12075](https://arxiv.org/abs/1906.12075) | 从对应点自标定；多相机焦距估计与平均；几何验证对应关系 | 无序图像集合、相机对、不同焦距、已知其他内参；通过旋转平均和焦距平均构建三维重建，不是时间视频曲线 | 多视图焦距融合与我们接近，但无时间参数化 |
| **Scale and Rotation Estimation of Similarity-Transformed Images via Cross-Correlation Maximization Based on Auxiliary Function Method**，Yamashita et al.，APSIPA ASC 2025，[arXiv:2509.22686](https://arxiv.org/abs/2509.22686) | 从两幅图像估计 scale 和 rotation；zoom 是尺度变化来源之一 | 对数极坐标 Fourier/互相关，成对图像配准；不估计物理焦距，也不做时间图积分 | 成对尺度估计的替代方案，不是本方法 |
| **InFlux++: Real and Synthetic Data for Estimating Dynamic Camera Intrinsics**，Liang et al.，ECCV 2026，[arXiv:2607.05389](https://arxiv.org/abs/2607.05389) | 研究动态相机内参、zoom/focus 变化、defocus blur；提供逐帧内参 GT | 数据集和 benchmark；RGB 内参预测模型，不是特征尺度图积分方法 | 最直接的**任务与数据背景**，不是本方法 |

## 逐项判断

### 1. “用特征匹配估计 zoom/scale”：有人做过

这是成熟且常见的思路。图像配准中的相似变换估计、PTZ 相机在线标定、数字稳像、光流/特征匹配中的尺度估计，都处理图像尺度变化。

因此，如果我们只声称：

> 用 SIFT 匹配点估计两帧之间的缩放，再把缩放解释成焦距比，

这**不构成足够的新颖性**。

### 2. “从视频连续估计 PTZ 焦距/zoom”：有人做过

最接近的是 Lisanti et al. 的连续 PTZ 标定工作。它明确处理：

- 连续在线标定；
- 大幅、快速缩放；
- 相机运动补偿；
- 视觉内容驱动的标定；
- 不依赖与视频帧同步的云台位置读数。

所以，“从视频图像内容估计连续 zoom”本身不能算新。

需要进一步核对的是：该工作是否也显式使用了成对焦距比、对数图积分和第一帧锚定。仅从摘要看，不能确认。

### 3. “多帧/多视图联合估计焦距”：有人做过

相机对自标定、多视图自标定、PTZ 增量 BA、视频自监督标定都已经存在。

因此，“用多帧信息联合估计焦距”本身也不是新思想。

### 4. “用第一帧焦距作为绝对尺度锚点”：属于标准 gauge fixing

在只恢复相对尺度/焦距比时，必须有一个绝对尺度参考。第一帧锚定：

$$f_t=f_0e^{g(t)},\qquad g(0)=0$$

在数学上等价于固定尺度规范（gauge）。这类处理在 SfM、SLAM、自标定和尺度恢复中非常常见。

因此，第一帧锚定本身不应作为核心创新，但它是方法可落地的重要组成部分。

### 5. “鲁棒帧图 + 时间平滑”：也是已有组件

帧图优化、循环一致性、鲁棒边权、时间平滑和二阶差分正则，都是已有技术。

我们这里的关键不是发明了图优化，而是把**焦距比**作为边观测，并让这些边服务于动态 7DGS 的逐帧内参估计。

### 6. 可能仍有差异化的组合

目前没有检索到直接同时具备以下全部要素的论文：

- 输入为普通视频图像和已知/估计的相机旋转；
- 用图像特征匹配直接估计成对焦距比；
- 采用 `log f_t = log f_0 + g(t)` 的相对曲线参数化；
- 用鲁棒帧图积分恢复整段 `g(t)`；
- 用第一帧焦距锚定绝对尺度；
- 将曲线作为动态 7DGS 的固定逐帧内参；
- 针对 defocus/motion blur 采用模糊感知匹配置信度，而不是丢弃困难帧。

这套**问题组合与工程实现**可能具有论文价值，但本轮调研不足以支持“首次提出”的表述。

## 建议的论文定位

不要写成：

> 我们首次提出用特征匹配估计视频中的相机缩放/焦距变化。

更稳妥的定位是：

> 我们提出一个面向动态 7DGS 的、由特征匹配驱动的相对焦距曲线估计框架。与学习式单图/单序列内参预测和完整三维 BA 不同，该方法显式恢复成对焦距比，并通过旋转补偿、鲁棒帧图积分和首帧尺度锚定获得可优化的逐帧内参曲线。

需要重点强调的贡献应改为：

1. **动态 7DGS 中焦距误差的可辨识性问题**，以及为什么 RGB 损失不能可靠学习焦距；
2. **相对焦距曲线 + 首帧锚定**的实用参数化；
3. **模糊感知、多尺度的特征匹配**，提高困难帧的边接受率；
4. **不依赖 GT 过滤匹配**的部署流程；
5. 在合成纯 zoom 和真实 InFlux++ 场景上的系统实验。

## 后续核验清单

在正式写 novelty statement 前，还应完成：

- [ ] 核对 Lisanti et al. 正文中的尺度/焦距方程和在线标定流程；
- [ ] 核对 PTZ-Calib 正文中的 PTZ-IBA 参数化；
- [ ] 检查 Self-Supervised Camera Self-Calibration 的相机模型是否允许逐帧变化，还是每序列共享；
- [ ] 用 Google Scholar 搜索 `"focal length" "zoom" "feature matching" video`、`"relative focal length" camera calibration`、`"online PTZ calibration"`；
- [ ] 检查 CVF、ICRA、IROS、RA-L 中 PTZ self-calibration / zoom estimation 工作；
- [ ] 对最接近的 5–10 篇做引用网络检查；
- [ ] 核对 7DGS/4DGS 相关工作中是否已有显式逐帧内参曲线估计。

## 一句话回答

**有人做过其中的核心思想，尤其是连续 PTZ zoom 标定和特征尺度估计；但没有检索到与我们完全相同的“特征焦距比 → 鲁棒帧图积分 → 首帧锚定 → 动态 7DGS 逐帧内参”流程。应把它定位为新的组合与面向动态 7DGS 的应用，而不是声称发明了特征缩放测焦距。**

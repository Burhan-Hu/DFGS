# 实验 E/F：光流变焦与单图分量先验

日期：2026-12-14

## 0. 隔离与诊断性质

- 生产 `data_influx/feature_focal_trend.py` 未修改，SHA-256 仍为 `4874420beccad43fcc5ba44e3fba9d165c5db23e096a4429ca41b8bcdcf27ef4`。
- E/F 均为独立诊断脚本，不进入可部署 Feature 流程。
- E 的 GT 只用于所有图像侧光流估计完成后的评估。
- F 复用已有 ParamNet 缓存；GT 只用于评估和 oracle control，不用于 predicted shift。
- F 的 GT-offset oracle 是诊断上界，不是可部署方法。

## 1. 实验 E：密集光流变焦分解

### 1.1 实施策略

对每个相邻帧对估计 DIS 密集光流，并在原图像素单位下联合拟合：

$$u(p)\approx a(p-c)+t+\omega J(p-c).$$

其中：

- $a$ 是一阶 log-zoom rate；
- $t$ 是平移；
- $\omega J(p-c)$ 是残余图像旋转；
- 使用 IRLS 和 inlier 二次拟合降低离群点影响；
- 图像最长边缩到 640，网格步长 8；
- 仅当 flow inlier ratio ≥ 0.20 时接受 pair；
- 接受边使用生产 Feature 的同一 `integrate_curve`，曲率仍为 0.03；
- 另外报告有效连续前缀的直接累积和，用于检查漂移。

`log1p(a)` 只作为有限 ratio 的近似诊断值，不声称是精确有限变焦模型。

### 1.2 逐帧 pair 结果

| 指标 | 070 | 523 |
|---|---:|---:|
| valid pairs | 219/219 | 219/219 |
| linear corr | 0.7850 | 0.9330 |
| log1p corr | 0.7855 | 0.9360 |
| median abs log error | 0.02536 | 0.01561 |
| log-RMSE | 0.07194 | 0.04906 |
| R@10 | 91.32% | 94.98% |
| sign accuracy | 84.02% | 86.76% |

### 1.3 积分曲线结果

| 指标 | 070 integrated | 070 cumulative | 523 integrated | 523 cumulative |
|---|---:|---:|---:|---:|
| anchored median | 89.07% | 83.91% | 29.44% | 28.10% |
| R@10 | 15.91% | 16.36% | 23.64% | 25.91% |
| mean abs log | 0.61875 | 0.60428 | 0.49361 | 0.47789 |
| P90 abs log | 1.06680 | 1.04458 | 1.25362 | 1.21287 |
| max abs log | 1.30571 | 1.35691 | 1.72386 | 1.71634 |

### 1.4 漂移与离群点诊断

- 070 GT 相邻 log-ratio 总和为 `-1.7166`，光流估计总和为 `-0.3597`。
- 523 GT 总和为 `-1.9841`，光流估计总和为 `-0.2678`。
- 070 最大单对误差为 `0.4541`，出现在 pair 202；GT 为 `+0.3818`，光流为 `-0.0723`。
- 523 最大误差集中在 pair 147–149，光流明显低估快速变焦幅度。
- 两个场景的 pair 误差均值都为正，但曲线恶化主要来自大幅离群点和积分漂移，而不是一个可直接减去的常数偏差。

### 1.5 结论

- 光流确实包含较强的局部焦距变化信息：逐帧相关和 R@10 都较高。
- 但当前密集光流 + 简单仿射/旋转模型不能可靠恢复有限变焦，快速变焦段存在严重幅度低估和符号错误。
- 直接积分后误差远大于 Feature baseline，不能接入生产流程。
- 后续若继续，应先解决有限变焦模型、运动/景深/遮挡分离和离群 pair 拒绝；不能仅靠更换光流算法或调节曲率。

结果文件：`experiment_e_optical_flow_zoom/{070,523}.json`。

## 2. 实验 F：单图分量中位数 offset 先验

### 2.1 实施策略

- 使用已有 `Paramnet-360Cities-edina-centered` 缓存，不重新推理。
- 在 Feature 图的每个分量内计算 ParamNet log-focal 中位数。
- 默认只分析 size ≥ 5 的分量。
- predicted shift：把分量内 ParamNet 中位数对齐到 Feature baseline 的当前分量中位数，不使用 GT。
- GT-offset oracle：只把非锚定分量平移到 GT 均值，锚定分量不动。
- 同时报告分量内 ParamNet MAD、GT std 和原始 offset 误差。

### 2.2 分量覆盖与偏差

| 指标 | 070 | 523 |
|---|---:|---:|
| components total | 35 | 32 |
| usable components | 5 | 5 |
| frames covered | 190 | 183 |
| component pred/GT corr | 0.4261 | 0.9100 |
| raw offset median abs | 0.6692 | 0.6989 |
| pred MAD median | 0.2255 | 0.0958 |
| GT std median | 0.3736 | 0.2810 |

### 2.3 曲线结果

| 指标 | 070 baseline | 070 predicted shift | 070 GT oracle | 523 baseline | 523 predicted shift | 523 GT oracle |
|---|---:|---:|---:|---:|---:|---:|
| shape RMSE | 0.30563 | 0.36057 | 0.29581 | 0.24500 | 0.49380 | 0.18459 |
| shape corr | 0.89681 | 0.84720 | 0.90385 | 0.90713 | 0.59286 | 0.94798 |
| anchored median | 18.12% | 39.32% | 19.18% | 9.18% | 66.29% | 7.14% |
| R@10 | 34.09% | 4.09% | 35.45% | 54.09% | 2.27% | 68.18% |
| mean abs log | 0.24028 | 0.58979 | 0.22674 | 0.17526 | 0.93233 | 0.11785 |
| max abs log | 0.80168 | 1.70086 | 0.80168 | 0.59396 | 1.24950 | 0.59396 |

### 2.4 结论

- 523 的分量级 pred/GT 相关达到 `0.9100`，但原始 offset 中位误差仍为 `0.6989`，说明“相关高”不等于“绝对 offset 可恢复”。
- 070 分量级相关仅 `0.4261`，且多个分量内部 ParamNet MAD 很大，常数偏差假设不成立。
- predicted-shift 在两个场景都严重劣化，不能作为可部署 offset 修正。
- GT oracle 只证明 offset 修复的上界，不证明 ParamNet 提供了可靠 offset 证据。
- 单图绝对焦距预测与 Feature 相对变化是不同信息通道；当前不能直接融合。

结果文件：`experiment_f_single_image_component_prior/{070,523}.json`。

## 3. E/F 联合结论与下一步

1. **E 有局部变化信息，但没有可靠全局积分**：适合作为辅助变化观测或离群检测候选，不适合直接生成 focal curve。
2. **F 不能直接补 offset**：单图模型中位数既存在大的绝对偏差，也存在分量内非常数偏差。
3. **不能把 E/F 直接融合进生产 Feature**：当前没有证据表明它们能改善 523 的跨分量 offset 或 070 的分量内 shape。
4. 若继续 E，优先研究有限变焦模型、快速变焦段失败机制和图像侧可验证的 pair 置信度；若继续 F，需要先校准绝对尺度或学习分量级残差，而不是直接平移。
5. 当前生产 Feature 保持恢复后的最佳版本不变。

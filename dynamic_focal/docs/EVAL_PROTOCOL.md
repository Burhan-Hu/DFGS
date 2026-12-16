# InFlux++ 评估指标与协议

> 记录 7DGS 在 InFlux++ Synth 上的评估口径、指标定义、可复现命令与当前结果。
> 所有脚本位于本目录，**不修改 `../7dgs/` 任何实现**（仅 `dataset.read_dnerf` 的
> `per_frame_intrinsics` 与 `train4d.py --use_per_frame_intrinsics` 两个开关是事先约定的）。

---

## 1. 数据集与数据划分

| 项目 | 取值 |
|---|---|
| 数据源 | InFlux++ **Synth**（非 Real） |
| 分辨率 | 1280×720，每场景 240 帧（10 s @ 24 fps） |
| 3DGS 渲染分辨率 | **640×360**（`--downscale 2`） |
| 训练 / 测试 | 220 / 20 帧（`influx_synth_to_dnerf.py --test-every 12`） |
| 场景数 | 24 个已下载；本轮报告其中 3 个 |
| 内参 | 逐帧真值 `fl_x/fl_y/cx/cy` 由 converter 从 camview npz 的 `K` 写入 transforms JSON |

InFlux++ Synth **没有官方 train/val 划分**，因此上述 220/20 划分是本项目自定义的
重建协议，必须在论文中显式声明。

---

## 2. 两个实验变体

| 变体 | 训练时使用的内参 | 说明 |
|---|---|---|
| **A（基线）** | 单一固定内参，$f_x = \operatorname{median}(f_{x,\text{all 240 frames}})$ | converter 的 `--fixed-fx median` 实际使用全部 240 帧，而非仅训练帧；复现 NeRF/3DGS 系方法的默认假设 |
| **B（oracle）** | 逐帧真值内参 | 上界 / 消融对照，**不参与任何与 SOTA 的公平比较** |

固定 $f_x$ 由 `influx_synth_to_dnerf.py --fixed-fx median` 写入 `camera_angle_x`：

$$
\text{camera\_angle\_x} = 2\arctan\!\left(\frac{W}{2\,\operatorname{median}(f_{x,\text{all 240 frames}})}\right),\quad W = 1280
$$

敏感性检查可用 `--fixed-fx first`（取首帧焦距）作为对照。

---

## 3. 指标定义

### 3.1 图像重建质量（本项目补充，InFlux++ 论文未含）

InFlux++ 原论文不含任何 PSNR/SSIM/LPIPS，此三项是为回答"重建能否用于验证失败"而加。

| 指标 | 实现 | 备注 |
|---|---|---|
| PSNR | `7dgs/metrics.py: psnr` | $\text{PSNR}=-10\log_{10}\mathrm{MSE}$，先 `clamp(0,1)` |
| SSIM | `7dgs/utils.py: ssim` | 自带实现，11×11 高斯窗 $\sigma=1.5$，$C_1=0.01^2$、$C_2=0.03^2$ |
| LPIPS | `7dgs/metrics.py: lpips` | `lpips.LPIPS(net="alex")`，输入先归一化到 $[-1,1]$ |

均为**逐帧计算后取 20 帧算术平均**（`data_influx/eval_influx.py`）。

### 3.2 InFlux++ 内参指标 · 关键适配

原论文指标（Recall @ 阈值）：

| 量 | 误差定义 | 阈值 |
|---|---|---|
| $f_x, f_y$ | 百分相对误差 | 1% / 10% / 20% |
| $c_x, c_y$ | 像素误差（相对 \(W\) 或 \(H\)） | 0.5% / 1% / 2% |
| EPE | GT 与预测内参下 3D 点投影的距离 | 10 / 50 / 300 px |

**问题**：7DGS（及全部 3DGS 系方法）只**消费**内参，不**预测**内参，故 recall 无法直接套用。

**本项目的解法 —— 隐含焦距扫描（implied focal sweep）**：

冻结训练好的模型，对每个测试帧在候选焦距网格上重渲染，取与 GT 图像 PSNR 最高的焦距
作为模型的**隐含焦距** $\hat f_x$：

$$
\hat f_x = \arg\max_{f \in \mathcal{G}} \operatorname{PSNR}\!\Big(\mathcal{R}\big(\Theta,\, \pi(\mathbf{K}(f))\big),\, I_{\text{gt}}\Big)
$$

- 网格 $\mathcal{G}$：粗网格 `geomspace(0.30, 3.30, 13) × fx_med`，再在最优邻域内
  `linspace(0.80, 1.25, 9)` 细化；
- 焦点转换时 $f_{ov,y}$ 由渲染分辨率反算，保证像素保持方形；
- 该量可视为"在不改网络结构的前提下，模型能表达的最优焦距"，是 InFlux++ 指标在
  consuming-only 方法上的最近替代。

**方法自验证**：B 变体（用真值内参训练）的隐含焦距应恢复出真值。实测中位误差
**0.9–1.4%**、R@10% = **95–100%**，说明扫描口径可信。

### 3.3 逐帧焦距偏移分箱

$$
\Delta f_x = \frac{\lvert f_{x,\text{test}} - \operatorname{median}(f_{x,\text{train}})\rvert}{\operatorname{median}(f_{x,\text{train}})}
$$

按 $[0,5\%)$、$[5,15\%)$、$[15,30\%)$、$[30,60\%)$、$\ge 60\%$ 分箱统计 PSNR/SSIM，
用来检验"焦距偏得越多是否掉得越狠"。

### 3.4 无法报告的指标（诚实声明）

| 指标 | 原因 |
|---|---|
| `cx` / `cy` recall | InFlux++ Synth **全部 1841 个场景**的主点恒为 $(W/2, H/2)$，`cx_range = cy_range = 0`，误差恒为 0，无区分度（仅 Real 分区有主点偏移） |
| EPE | 需要真正的内参预测器 + 每帧真值 3D 点云，本项目均无；仅 `_full` 分区有 depth/normals 但不含点云 |

---

## 4. 复现命令

```bash
cd /home/visjiao/Downloads/DF-4DGS/data_influx

# 4.1 训练（A 变体；B 变体额外加 --use_per_frame_intrinsics）
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n 7dgs python -u \
  ../7dgs/train4d.py \
  -s synth/<part>/<scene> -m ../7dgs/output/influx_<scene>_A \
  --iterations 20000 --batch_size 4 --downscale 2 --eval_interval 2000

# 4.2 逐帧 PSNR / SSIM / LPIPS
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n 7dgs python -u eval_influx.py \
  --scene_dir synth/<part>/<scene> --model_path ../7dgs/output/influx_<scene>_A \
  --checkpoint gaussians_best.pth --variant A --iter 20000 \
  --out_csv perframe/<scene>_A.csv
# B 变体追加 --per_frame_intrinsics
# Feature 变体：渲染相机读取估计内参场景，GT 指标读取原始场景，避免把估计值当真值
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n 7dgs python -u eval_influx.py \
  --scene_dir synth/<part>/<scene>_feature_msblur_v2 \
  --gt_scene_dir synth/<part>/<scene> \
  --model_path ../7dgs/output/influx_<scene>_feature_msblur_v2 \
  --checkpoint gaussians_best.pth --variant Feature --iter 20000 --per_frame_intrinsics \
  --out_csv perframe/<scene>_feature_msblur_v2.csv

# 4.3 隐含焦距扫描（InFlux++ 式内参指标）
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n 7dgs python -u sweep_focal.py \
  --scene_dir synth/<part>/<scene> --model_path ../7dgs/output/influx_<scene>_A \
  --checkpoint gaussians_best.pth --out_csv sweep/<scene>_A.csv

# 4.4 汇总
python3 report_influx.py
```

---

## 5. 当前结果（3 场景）

### 5.1 重建质量

| 场景 | 迭代 A/B | 点数 A | 点数 B | PSNR A | PSNR B | ΔPSNR | SSIM A | SSIM B | LPIPS A | LPIPS B |
|---|---|---|---|---|---|---|---|---|---|---|
| `indoors_000070` | 20k / 20k | 303,380 | 579,232 | 22.41 | **34.49** | **+12.08** | 0.8020 | **0.9495** | 0.4785 | **0.1548** |
| `indoors_000523` | 20k / 20k | 503,026 | 759,049 | 25.17 | **36.48** | **+11.31** | 0.8465 | **0.9552** | 0.3765 | **0.1477** |
| `nature_000283` | 14k / 10k ⚠️ | 2,523,658 | 2,400,594 | 21.46 | **24.69** | **+3.23** | 0.6345 | **0.8227** | 0.4807 | **0.3105** |

⚠️ `nature_000283` 因磁盘写满中断于 iter 14000 / 10000，**+3.23 dB 是下限**。

### 5.2 隐含焦距 vs 真值焦距

| 场景 | 变体 | GT $f_x$ 范围 | 隐含 $f_x$ 范围 | 隐含/训练中位数 | 中位误差 | R@1% | R@10% | R@20% |
|---|---|---|---|---|---|---|---|---|
| `indoors_000070` | A | 460–3880 | 1091–1333 | 0.88–1.08 | 52.1% | 0% | 15% | 25% |
| | B | 460–3880 | 465–3960 | 0.38–3.20 | **1.4%** | 30% | **100%** | **100%** |
| `indoors_000523` | A | 372–3709 | 2289–2885 | 0.96–1.22 | 30.1% | 0% | 15% | 40% |
| | B | 372–3709 | 570–3612 | 0.24–1.52 | **0.9%** | 55% | **95%** | **95%** |
| `nature_000283` | A | 2056–13573 | 7550–7988 | 0.96–1.02 | 31.3% | 5% | 20% | 35% |
| | B | 2056–13573 | 2012–13749 | 0.26–1.76 | **0.9%** | 55% | **100%** | **100%** |

**核心结论**：A 的隐含焦距标准差仅为其训练中位数的 **1.3%–4.8%**（48 / 113 / 105 px），
而真值焦距标准差达 946–2909 px。即固定内参模型**不具备表达任何焦距变化的能力**，
对整段视频输出一个恒定焦距。

### 5.3 按 $\Delta f_x$ 分箱的 PSNR

| 场景 | 分箱 | n | PSNR A | PSNR B | gap |
|---|---|---|---|---|---|
| `indoors_000070` | 0–5% | 1 | 23.46 | 28.39 | +4.93 |
| | 5–15% | 3 | 19.51 | 30.96 | +11.45 |
| | 15–30% | 3 | 22.60 | 35.92 | +13.32 |
| | 30–60% | 4 | 19.75 | 33.94 | +14.20 |
| | ≥60% | 9 | 24.38 | 36.12 | +11.74 |
| `indoors_000523` | 0–5% | 1 | 26.53 | 39.15 | +12.63 |
| | 5–15% | 2 | 23.54 | 35.18 | +11.64 |
| | 15–30% | 7 | 24.71 | 36.70 | +12.00 |
| | 30–60% | 9 | 26.58 | 36.74 | +10.16 |
| | ≥60% | 1 | 17.68 | 32.53 | +14.85 |
| `nature_000283` | 0–5% | 2 | 23.09 | 28.13 | +5.05 |
| | 5–15% | 3 | 25.18 | 25.05 | −0.13 |
| | 15–30% | 8 | 20.64 | 23.52 | +2.87 |
| | 30–60% | 3 | 19.06 | 23.49 | +4.43 |
| | ≥60% | 4 | 21.28 | 25.92 | +4.64 |

相关系数：

| 场景 | $\operatorname{corr}(\lvert\Delta f_x\rvert,\ \text{PSNR}_A)$ | $\operatorname{corr}(\text{有符号偏移},\ \text{PSNR}_A)$ | $\text{PSNR}_A$ 标准差 |
|---|---|---|---|
| `indoors_000070` | +0.429 | **+0.538** | 3.73 |
| `indoors_000523` | +0.012 | **+0.865** | 6.79 |
| `nature_000283` | −0.327 | **+0.601** | 3.12 |

**解读**：A 的 PSNR 与 $\lvert\Delta f_x\rvert$ **无单调关系**，但与**带符号**偏移强正相关。
说明 A 不是"焦距偏得越多越差"，而是整体收敛到一个**自洽但几何错误**的折中解——错误的
焦距被场景深度尺度吸收，剩余误差表现为对长焦侧（$f_{x,\text{test}} > f_{x,\text{med}}$）
系统性偏好。因此**不宜把 $\Delta f_x$ 分箱作为主指标**，隐含焦距误差（§5.2）是更硬的证据。

---

## 6. 已知的测量陷阱

1. **评估点落在不透明度重置步**：`--eval_interval 2000` 下，迭代数为 3000 的倍数时
   （6000 / 12000 / 18000）评估发生在 `reset_opacity` 之后，`opa=0.020`，PSNR 骤降至
   ~8 dB 并随后恢复。**这些点必须剔除**，或把 `--eval_interval` 设为非 3000 倍数
   （如 2500）。20k 终值不受影响。
   注意：`densify_until_iter=15000`，不透明度重置只在该阶段内发生；因此 18000 不会重置。
   另外，`gaussians_best.pth` 按训练日志中的最佳 PSNR 保存，可能来自非重置点；
   跨运行比较必须同时核对 checkpoint 的迭代号，不能只比较“best”标签。
2. **点云规模由场景决定，不由焦距变化决定**：`nature_000283` 上 A（固定焦距）2.52M 点，
   B（真值焦距）2.40M 点——A 反而更多；而两个 `indoors` 场景 A 仅 0.30–0.50M。该场景是
   真长焦（$f_x$ 上限 13573 px），相邻帧重叠面积极小，梯度噪声导致大量 clone，与是否
   提供逐帧内参无关。
3. **Checkpoint 命名**：`gaussians_latest.pth`（含优化器状态）与 `gaussians_final.pth`
   **内容不同，不可互相替代或删其一**。`pc.capture()` 不保存迭代号，评估时须显式传入。
4. **磁盘**：单次 checkpoint 在 2.5M 点时约 1.7 GiB；3 场景 × 2 变体曾把 686 GiB 的根分区
   写到 100% 满，导致 `torch.save` 失败。扩展场景前须先确认剩余空间。

---

## 7. 待补

- [ ] `nature_000283` 续训至 20k 后重测（当前 A=14k / B=10k）
- [ ] `--fixed-fx first` 敏感性检查
- [ ] 剩余 21 个场景（需先解决磁盘）
- [ ] `_full` 场景的 depth/normals 几何指标（需 `DepthSharp.tar.gz`，约 700 MiB/场景）

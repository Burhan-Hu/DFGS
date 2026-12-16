# 7DGS focal-first：四阶段正式实验结果

> 日期：2026-12-12。状态：两个场景均已完成；方法未通过焦距可辨识性验收。
> 实现：`data_influx/learn_focal_joint.py` 的 `--stage` 分阶段模式。
> 原始记录：`data_influx/focal_staged/indoors_000070_s*/`、`indoors_000523_s*/`。

## 1. 结论

四阶段优化顺序确实改善了几何拟合和 PSNR，但**没有解决焦距可辨识性**。

- `070`：最终 test 焦距中位误差约 **48.8%**，R@10% 仅 **15%**。
- `523`：最终 test 焦距中位误差约 **29.2%**，R@10% 仅 **15%**。
- focal-only 阶段只产生很小的轨迹变化；scale 基本停留在训练中位焦距附近。
- PSNR 提升主要来自几何在错误焦距下重新适配，不能作为焦距学习成功的证据。

因此不再继续调整样条节点、PF 权重或重锚频率。后续应改变可用信息，
使用独立绝对尺度线索或静态场景子集，而不是继续调参。

## 2. 实际执行的四阶段协议

每个阶段是独立进程，显式传递上一阶段的高斯检查点和焦距状态。

| 阶段 | 迭代数 | 几何 | 焦距 | 目的 |
|---|---:|---|---|---|
| S0 warmup | 2,000 | LR ×0.1 | 冻结 | 建立弱几何起点 |
| S1 focal | 3,000 | 全部冻结 | LR ×1.0 | 只优化低维焦距轨迹 |
| S2 geometry | 5,000 | 正常 LR | 冻结 | 在固定焦距下拟合几何 |
| S3 joint | 3,000 | LR ×0.1，冻结时间/方向补偿 | LR ×0.1 | 轻微联合修正 |

共同设置：

- `--scaled_focal --knots 12`；
- `--scale_lr 0.0003 --focal_lr 0.0003`；
- `--curv_reg 0.01`；
- `--eval_interval 1000`；
- 初始尺度为训练帧 GT 焦距中位数，初始时序形状为零；
- 不使用 PF，不使用首帧 GT 锚点；
- S1--S3 保持 `--freeze_temporal --freeze_direction`；
- S2/S3 通过 `--init_focal_from` 继承 `focal_spline_final.npz`。

### 检查点交接

```text
S0 gaussians_final.pth
  -> S1 --init_from
S1 gaussians_final.pth + focal_spline_final.npz
  -> S2 --init_from / --init_focal_from
S2 gaussians_final.pth + focal_spline_final.npz
  -> S3 --init_from / --init_focal_from
```

## 3. 复现命令模板

以下命令按场景 `SCENE` 和输出目录 `OUT` 执行。实际运行使用绝对 Python
路径 `/home/visjiao/anaconda3/envs/7dgs/bin/python`，并为两个场景分配不同 GPU。

```bash
CUDA_VISIBLE_DEVICES=0 python -u data_influx/learn_focal_joint.py \
  --scene_dir "$SCENE" --out_dir "${OUT}_s0" \
  --iterations 2000 --eval_interval 1000 \
  --scaled_focal --knots 12 --stage warmup \
  --scale_lr 0.0003 --focal_lr 0.0003 --curv_reg 0.01 \
  --warmup_geometry_lr_scale 0.1 --freeze_temporal --freeze_direction

CUDA_VISIBLE_DEVICES=0 python -u data_influx/learn_focal_joint.py \
  --scene_dir "$SCENE" --out_dir "${OUT}_s1" \
  --iterations 3000 --eval_interval 1000 \
  --scaled_focal --knots 12 --stage focal \
  --init_from "${OUT}_s0/gaussians_final.pth" \
  --scale_lr 0.0003 --focal_lr 0.0003 --curv_reg 0.01 \
  --freeze_temporal --freeze_direction

CUDA_VISIBLE_DEVICES=0 python -u data_influx/learn_focal_joint.py \
  --scene_dir "$SCENE" --out_dir "${OUT}_s2" \
  --iterations 5000 --eval_interval 1000 \
  --scaled_focal --knots 12 --stage geometry \
  --init_from "${OUT}_s1/gaussians_final.pth" \
  --init_focal_from "${OUT}_s1/focal_spline_final.npz" \
  --scale_lr 0.0003 --focal_lr 0.0003 --curv_reg 0.01 \
  --geometry_focal_lr_scale 0.0 --freeze_temporal --freeze_direction

CUDA_VISIBLE_DEVICES=0 python -u data_influx/learn_focal_joint.py \
  --scene_dir "$SCENE" --out_dir "${OUT}_s3" \
  --iterations 3000 --eval_interval 1000 \
  --scaled_focal --knots 12 --stage joint \
  --init_from "${OUT}_s2/gaussians_final.pth" \
  --init_focal_from "${OUT}_s2/focal_spline_final.npz" \
  --scale_lr 0.0003 --focal_lr 0.0003 --curv_reg 0.01 \
  --geometry_lr_scale 0.1 --joint_focal_lr_scale 0.1 \
  --freeze_temporal --freeze_direction
```

实际场景路径：

- `070`: `data_influx/synth/indoors/indoors_000070`
- `523`: `data_influx/synth/indoors_full/indoors_000523`

## 4. 结果

### `indoors_000070`

| 阶段 | 最佳 PSNR | test 焦距中位误差 | R@10% | scale 误差 | shape RMS |
|---|---:|---:|---:|---:|---:|
| S0 warmup | 18.01 | 49.3% | 15% | 0.0% | 0.000 |
| S1 focal | 18.04 | 48.6% | 15% | 1.3% | 0.019 |
| S2 geometry | 24.55 | 48.9% | 15% | 1.3% | 0.017 |
| S3 joint | **25.17** | **48.8%** | **15%** | 1.5% | 0.017 |

### `indoors_000523`

| 阶段 | 最佳 PSNR | test 焦距中位误差 | R@10% | scale 误差 | shape RMS |
|---|---:|---:|---:|---:|---:|
| S0 warmup | 18.16 | 31.5% | 15% | 0.0% | 0.000 |
| S1 focal | 18.29 | 28.4% | 15% | 1.7% | 0.029 |
| S2 geometry | 25.84 | 29.4% | 15% | 1.7% | 0.025 |
| S3 joint | **26.41** | **29.2%** | **15%** | 1.9% | 0.025 |

评估时若恰逢 opacity reset，会出现约 7--10 dB 的瞬态低点；最佳 PSNR
取自非 reset 评估，与既有评估协议一致。

## 5. 方法级解释

四阶段实验把“优化顺序”与“焦距可辨识性”拆开了：

1. 先学焦距没有产生可靠的绝对尺度；
2. 固定错误焦距后，几何仍能通过深度、尺度和动态补偿获得较高 PSNR；
3. 轻微联合修正只带来很小的焦距变化；
4. 因此 PSNR 从约 18 提升到 25--26，不能证明焦距被正确学习。

这与既有诊断一致：动态 7DGS 的几何零空间可以吸收焦距误差。下一步必须
引入独立几何信息，并先通过训练前的焦距恢复实验，而不是直接开始 7DGS 训练。

## 6. 与早期设计稿的区别

早期设计稿曾建议单进程 `--focal_only_until` 和三阶段调度。正式实验改用
上述四个独立进程，以便显式继承检查点和焦距状态。旧开关仍保留用于兼容，
但本报告记录的是实际执行并已完成验收的四阶段协议。


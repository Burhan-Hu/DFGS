# EXPERIMENT_PFNET: DGGT-inspired joint pose+focal feedforward (PFNet) + joint-GS camera refinement

> 状态：round2 中途（~10.5k/20k 步，权重封存 train_state_r2.pt）；joint-GS A 档**判负**；
> 结论：**前馈/几何分工架构**（PFNet 出旋转+焦距，BA 出平移）。
> 方案文档：`PLAN_PF_JOINT_GS.md`（DGGT 启发来源、架构设计、判决门 G1-G3）。

## 1. PFNet 是什么

VGGT-1B 底座（camera head 本就是 camera-token + 迭代精化设计，且已输出 FoV），
域内微调为逐帧 **[R, t, log(f/f0), U]** 前馈预测器（`train_pfnet.py`）：

- 损失全部 gauge-free：相对旋转 chordal、相对平移（方向 cosine + log 幅度，
  零基线 pair 按幅度降权）、FoV 绝对 + 首帧锚定双通道；U 头预测逐帧误差
  （评论家，供下游置信度加权）；
- 训练：冻结 patch_embed + blocks[:N]，DINO 表征不重学；输入 196×350（14×25
  patches），窗口 6 帧，~4.5 s/it（A 卡级 GPU）；
- **流式场景池 + 断点续训**：每轮扫描磁盘现有场景；`train_state.pt` 每 eval
  覆写（可训参数 fp16 delta 1.6G + RNG + 步数），`--resume` 续训、优化器热
  重启；`--train_exclude` 把评估场景留在盘上但排除出训练池；
- 输出与 `vggt_poses_*.npz` 格式兼容，S2/7DGS 管线只换 `--poses_npz` 来源。

## 2. 预训练结果（VAL = indoors_000000 / nature_000001，训练窗口口径）

| 轮次 | 池 | 步数 | VAL fov (rad) | anchor | U spearman |
|---|---|---|---|---|---|
| 基线（未微调 VGGT） | — | 0 | 0.098 | 0.0097 | −0.74 |
| round1 | 22 场景 | ~5.5k（饱和停） | **0.032** | **0.0033** | ~0.5 |
| round2（半程） | 44 场景（+24 最大变焦） | ~10.5k/20k | 0.029–0.04 | 0.007 | 0.28–0.75 |

round1 于 ~2k 步后饱和（数据域限制，非优化问题）；round2 的 hard 场景提升
体现在尾部（见下）而非温和 VAL 的均值。

## 3. 全曲线评估（220 帧，r2 权重）

| 场景 | 焦距中位/q90 | 旋转中位 | 平移方向中位/p90 | 基线距离\|log\| 中位 |
|---|---|---|---|---|
| indoors_000000 | 6.7% / 12.9% | 0.94° | 9.5° / 37.8° | 0.17（≈19%） |
| nature_000001 | 5.6% / 15.8% | 1.28° | 11.2° / 26.6° | 0.10（≈10%） |

**短板是平移**：旋转保持 VGGT 水平（~1°），焦距学到 5–7%，但相机间距差
10–19%——r2 对 nature 平移有改善（18°→11°）、indoors 无。

## 4. joint-GS（方案二 A 档）：判负

`train4d.py --joint_cam`：每帧 ΔΠ=(δξ, δt, δlogf) 残差参数（硬界
|δlogf|≤log1.22、锚帧钉零、warmup 3000 / 末段 2000 再冻结）+ 信任域
ν‖ΔΠ‖² + 焦距二阶差分平滑。修复 bug：重复采样共享 apply 子图、
`cam is views[-1]` 身份判断致正则双计。

| 场景 | PFNet-init + joint @10k | PFNet-init plain @10k | self-uw 基线 |
|---|---|---|---|
| 070 | 22.54 | 22.66 | 23.64 |
| 523 | 19.83 | 19.07 | 24.32 |

**残差全程 ≈0**（med|dlogf|=0.0013）：高斯用 dolly-zoom 模糊性 + 4D 形变
完全吸收相机误差，train 视图光度对相机梯度≈0——"轻微调整"没有信号源。
joint≈plain 独立复现零贡献；523 差 self-uw 5 dB 归因于 **PFNet bundle 初值
（尤其平移）远逊于 S2 BA 精化**。

## 5. 教训（流程）

1. **门测前置为硬步骤**：PLAN 的 G1（位姿误差 vs VGGT）被执行前跳过了，
   7DGS 跑了 5 小时对照后才由位姿评估暴露平移短板——任何权重进 7DGS 前
   必须先过 rot/trans/focal 三件套评估（30 秒）；
2. 加权损失值（trans≈0.3）不等于绝对误差，监控必须可换算；
3. 单目变焦视频平移信号天然弱（纯变焦段零基线），网络回归平移上限低于
   几何 BA——**PFNet(rot+focal) + BA(trans) 分工**是 PLAN 的既定下一步。

## 6. 复现

```bash
# 预训练（流式轮换：训一轮 -> --resume + 换场景目录 -> 续训）
python train_pfnet.py --steps 20000 --out experiment_pfnet
python train_pfnet.py --steps 20000 --out experiment_pfnet \
    --resume experiment_pfnet/train_state.pt          # 下一批场景

# 场景轮换下载（按 fx_rel_range 选最大变焦批次）
python download_batch.py --n 30

# 导出 bundle / 建 7DGS 场景（滑窗相似对齐链）
python experiment_pf_export.py                       # 焦距曲线+误差
python experiment_pf_poses.py                        # scenes_pfnet/

# joint-GS 训练（A 档；B 档=加匹配重投影项，未实现）
cd ../7dgs && python train4d.py -s <scene> -m out --use_per_frame_intrinsics \
    --joint_cam --cam_warmup 3000 --cam_trust 0.05 --cam_smooth 0.2
```

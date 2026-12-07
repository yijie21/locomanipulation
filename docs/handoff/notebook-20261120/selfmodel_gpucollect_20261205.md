# selfmodel_gpucollect_20261205：单卡 MuJoCo Warp GPU 并行采集 ScaleBFM 与 SONIC 自身模型数据

- 日期：2026-12-05
- 机器 / GPU：`vastgpu`，单张 RTX 5090（`CUDA_VISIBLE_DEVICES=0`），环境 `/workspace/envs/mjwarp/bin/python`（PyTorch + `warp-lang` + `mujoco_warp`）
- 代码位置：`scripts/experiments/selfmodel_gpucollect_20261205/`（见目录内 `README.md`）
- 远端产出（未入库，留在 `vastgpu`）：
  - ScaleBFM 90k 数据、训练与评测：`outputs/gpu_collect_20261205/`（含 `b1/`, `b2/`, `gpu_collect_summary.json`, `train/`, `online_eval/`）
  - SONIC 90k 数据与计时：`outputs/gpu_collect_sonic_20261205/`（含 `b1/`, `b2/`, `gpu_collect_summary.json`）
- 关联记录：
  - `selfmodel_dex1data_20261201.md`（ScaleBFM Dex1 CPU 90k 基线与 `D2x`）
  - `selfmodel_sonicdex1data_20261201.md`（SONIC Dex1 CPU 45k 基线与 `D_Sx`）
  - `dex1_mass_20261201.md`（Dex1 轻 150 g 导致的系统性抬高偏置）

## 1. 目标与系统架构

CPU 12 进程采集一套 90,000 resets（60k `data3` + 30k `data3b`）自身模型数据在 ScaleBFM 上耗时 **12 小时 07 分**，在 SONIC 上仅 45,000 resets 就耗时 **26.6 小时**（等比 90k 约 **53.2 小时**）。本实验将完整采集链路迁移至单张 RTX 5090 上以 `B = 8,192` 并行环境流式运行，产出与 `reachwm_20261030/data.py`、`sd_mid.py`、`sd_split_check.py`、`t3b_train.py` 完全兼容的 `all.npz`。

核心模块（全部位于 `scripts/experiments/selfmodel_gpucollect_20261205/`）：

1. **物理仿真与流式调度（`gpu_env.py`, `gpu_stream_collect.py`, `gpu_stream_sonic.py`）**：
   - `BatchedWarpSim`：基于 `mujoco_warp` 的 4×5 ms PD 步进与 CUDA Graph 捕获。
   - 逐环境自动重置（zero-tail-waste streaming）：8,192 个并行世界任一完成即刻装入队列中的下一条 reset，无批次长尾空转。
   - `BatchedOdoRoot`：GPU 向量化腿部里程计（对齐 `leg_odo.py` height+sole 2 mm）。
   - `BatchedWalkRef`：GPU 向量化 Mode 2 行走与 Mode 4 锁踝站立/过渡参考生成。
2. **运动学与全身 IK（`gpu_kinematics.py`, `warp_fk.py`）**：
   - `WarpG1FK`：单次启动的融合 Warp CUDA kernel，寄存器内完成 30 连杆 G1 正运动学（`B=8192 × F=5` 约 0.14 ms）。
   - `BatchedG1FK` 与 `BatchedWholeBodyIK`：GPU 批量解析雅可比、质心与多路点 Levenberg-Marquardt 全身逆解，定期攒批求解（`--ik-batch-min 2048`）。
3. **策略 GPU 原生推理（`gpu_env.py`, `gpu_sonic.py`）**：
   - `BatchedScaleBFM`：直接使用 ScaleBFM PyTorch Transformer，支持 `bf16` autocast。
   - `SonicEncDecGPU` + `SonicPlannerGPU` + `BatchedSonicPolicy`：不依赖外部 `onnx` / `onnxruntime-gpu`，用轻量 protobuf 线协议解析器直接从仓库自带的 `model_encoder.onnx`、`model_decoder.onnx` 和 774 MB `planner_sonic.onnx` 提取权重与计算图；将 `kPlanner`（MMM Transformer + VQ-VAE decoder）做常量折叠、`vmap` 批量化、`make_fx` 与 `torch.compile(mode="reduce-overhead")`（默认 FP16，`--planner-chunk 512`）。

## 2. 数值与闭环一致性检验

- **FK / IK 核对（`test_gpu_ik_parity.py`）**：`BatchedG1FK` 与 `BatchedWholeBodyIK` 在 `walk_mars` / `simple_g1_dex1` 上对齐 CPU `WholeBodyIK`。
- **ScaleBFM 闭环核对（`test_gpu_sim_parity.py`, `bench_mjwarp_scalebfm.py`）**：在 16 条真实重置（8 条原地 + 8 条先行走，覆盖 `d3` 和 `task` 两类行走）上与 CPU `sc_collect.py` 对照。
- **SONIC 权重与子模块核对（`gpu_sonic.py`）**：
  - `SonicEncDecGPU`（fp32）：与 ONNX Runtime 相比 `tok_max_diff = 0.00e+00`，`act_max_diff = 2.86e-06`；`bf16` 在 `B=8192` 下 `3.78 ms/tick`。
  - `SonicPlannerGPU`（fp32）：与 ONNX Runtime 相比 `n_exact = True`，`max_diff = 1.26e-05`。
  - 1-env 闭环对照（fp32）：初始站稳骨盆高度 `clean_z = 0.78696` 对 CPU `0.78694`（差 `0.02 mm`）；穿过 0.567 m 深蹲到第 500 tick 时手腕位置差 `1.18 cm`。
  - 1,500-reset SONIC 冒烟：`reachwm_20261030/data.py` 一致性检查通过（`max|derived - jaw_err| = 0.000011 cm`），`data3`/`data3b` 中位数与 CPU 基线吻合。

## 3. ScaleBFM 90,000 Resets GPU 采集、训练与 CPU 验收

### 3.1 采集耗时与数据统计（`outputs/gpu_collect_20261205/gpu_collect_summary.json`）

配方与 CPU `D2x`（`selfmodel_dex1data_20261201`）一致：90,000 resets（60k `data3` + 30k `data3b`，1/3 先行走、2/3 原地，`N(0, 0.007)` 起点扰动，`OdoRoot`，10 Hz `k0=3`，2 cm/s × 0.5 s 停稳规则），`B = 8,192`，`bf16`，单张 RTX 5090。

- **实测总耗时**：**`603.42 s`（`10.06 min`）**，对比 12 核 CPU `12 h 07 min` 提速 **72×**。
- **吞吐与稳定性**：`10,010` global ticks，有效控制吞吐 **`138,033 ctrl/s`**，`fell = 140 (0.16%)`，`lost = 196 (0.22%)`。
- **分项计时**：`plan_gen = 2.44 s`，`gpu_init = 1.62 s`，`sim + fk = 365.59 s`（原始日志记录为 `sim_s = 48.75 s`、`fk_s = 316.84 s`，因 ScaleBFM 脚本当时未使用显式 CUDA event 同步，`sim.step_pd` 与 `BatchedScaleBFM` 的异步 GPU 耗时溢出计入了随后的 `fk` 计时段），`ik = 135.53 s`（88 次调用），`pack = 10.53 s`，`io = 5.24 s`，`reset = 2.96 s`。
- **数据体量**：共产出 **`181,783`** 条单手片段（`178,772` 条 kept），**`7,800,070`** 行，未压缩 **`2.69 GB`**：

| 子集 | Resets | 片段数 | Kept | 行数 | `jaw_err` 中位 | `att_err` 中位 | `ik_err` 中位 | 大小 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `b1/data3` | 30,000 | 47,518 | 46,542 | 2,379,735 | 7.348 cm | 31.51° | 0.113 cm | 817.9 MB |
| `b1/data3b` | 15,000 | 43,435 | 42,946 | 1,525,105 | 5.843 cm | 20.58° | 0.006 cm | 531.0 MB |
| `b2/data3` | 30,000 | 47,301 | 46,268 | 2,365,676 | 7.379 cm | 31.85° | 0.114 cm | 813.1 MB |
| `b2/data3b` | 15,000 | 43,529 | 43,016 | 1,529,554 | 5.813 cm | 20.43° | 0.006 cm | 532.5 MB |

### 3.2 训练与离线对比（`D2x_gpu` vs CPU `D2x`）

使用与 CPU `D2x` 相同的管线（`sd_mid.py` 通过 `MID CHECKS PASS`、`sd_split_check.py` 通过、`t3b_train.py E3_ensemble` 30k steps）在 GPU 数据上训练 `D2x_gpu`：耗时 **`285.9 s`**，自身验证集位置中位误差 **`1.396 cm`**。

在**原版 CPU MuJoCo 冻结留出测试集 `dex1_b1`**（14 个切分）上的离线评测对比：

| 留出切分 | 样本数 | Direct | CPU `D2x`（中位 / p90 / 姿态） | GPU `D2x_gpu`（中位 / p90 / 姿态） | 差值（GPU − CPU） |
|---|---:|---:|---:|---:|---:|
| `data3 val` | 3,277 | 7.86 cm | 1.50 / 5.93 cm / 3.63° | 1.72 / 6.45 cm / 3.99° | +0.22 cm / +0.52 cm / +0.36° |
| `data3 test_iid` | 3,124 | 7.35 cm | 1.25 / 5.76 cm / 3.20° | 1.47 / 6.41 cm / 3.80° | +0.22 cm / +0.65 cm / +0.60° |
| `data3 band_x` | 4,931 | 6.77 cm | 1.12 / 4.06 cm / 2.91° | 1.32 / 4.30 cm / 3.41° | +0.20 cm / +0.24 cm / +0.50° |
| `data3 band_z` | 2,989 | 6.07 cm | 1.11 / 3.77 cm / 2.70° | 1.27 / 3.90 cm / 3.03° | +0.16 cm / +0.13 cm / +0.33° |
| `data3 band_yaw` | 3,044 | 7.07 cm | 1.40 / 5.73 cm / 3.45° | 1.65 / 6.32 cm / 3.92° | +0.25 cm / +0.59 cm / +0.47° |
| `data3 band_pel` | 4,195 | 8.15 cm | 1.58 / 6.37 cm / 3.68° | 1.84 / 6.77 cm / 4.21° | +0.26 cm / +0.40 cm / +0.53° |
| `data3 edge` | 2,148 | 9.72 cm | 2.06 / 5.88 cm / 5.46° | 2.26 / 6.77 cm / 5.72° | +0.20 cm / +0.89 cm / +0.26° |
| `data3b val` | 2,952 | 5.94 cm | 1.53 / 4.86 cm / 3.46° | 1.63 / 4.99 cm / 3.73° | +0.10 cm / +0.13 cm / +0.27° |
| `data3b test_iid` | 2,932 | 5.71 cm | 1.40 / 4.53 cm / 3.21° | 1.47 / 5.20 cm / 3.53° | +0.07 cm / +0.67 cm / +0.32° |
| `data3b band_x` | 3,678 | 5.77 cm | 1.31 / 3.63 cm / 3.08° | 1.39 / 3.90 cm / 3.29° | +0.08 cm / +0.27 cm / +0.21° |
| `data3b band_z` | 2,609 | 5.21 cm | 1.32 / 3.73 cm / 2.95° | 1.41 / 3.91 cm / 3.13° | +0.09 cm / +0.18 cm / +0.18° |
| `data3b band_yaw` | 3,295 | 5.83 cm | 1.43 / 4.46 cm / 3.36° | 1.56 / 4.71 cm / 3.73° | +0.13 cm / +0.25 cm / +0.37° |
| `data3b band_pel` | 3,868 | 6.45 cm | 1.55 / 4.76 cm / 3.57° | 1.72 / 5.21 cm / 3.82° | +0.17 cm / +0.45 cm / +0.25° |
| `data3b edge` | 2,224 | 7.54 cm | 1.95 / 4.46 cm / 5.01° | 2.05 / 4.73 cm / 5.35° | +0.10 cm / +0.27 cm / +0.34° |

总结：位置中位误差 `data3` 差 **`+1.6 ~ +2.6 mm`**，`data3b` 仅差 **`+0.7 ~ +1.7 mm`**；姿态中位误差全 14 切分仅差 **`+0.18° ~ +0.60°`**。

### 3.3 在线闭环 6 任务评测（原版 CPU MuJoCo，每任务 60 局，合计 360 局）

| 任务 | Direct | CPU `D2x` | GPU `D2x_gpu` | 差值（GPU − CPU） |
|---|---:|---:|---:|---:|
| `PegBox` | 21.7% (13/60) | 80.0% (48/60) | 81.7% (49/60) | +1.7 pp |
| `JengaPush`（任务 / 严格） | 41.7% / 18.3% | 100.0% / 73.3% | 98.3% / 78.3% | −1.7 pp / +5.0 pp |
| `ShelfPick` | 51.7% (31/60) | 78.3% (47/60) | 76.7% (46/60) | −1.7 pp |
| `ButtonPress` | 10.0% (6/60) | 96.7% (58/60) | 93.3% (56/60) | −3.3 pp |
| `BreakerToggle` | 0.0% (0/60) | 98.3% (59/60) | 86.7% (52/60) | −11.7 pp |
| `PianoPress` | 8.3% (5/60) | 75.0% (45/60) | 60.0% (36/60) | −15.0 pp |
| **6 任务合计（360 局）** | **22.2% (80/360)** | **88.1% (317/360)** | **82.8% (298/360，0 摔倒)** | **−5.3 pp** |

差距归因：这 `~1–2 mm` 离线差距与 `−5.3 pp` 在线落差（集中在 2 mm 窄边敏感的 `PianoPress` 和 `BreakerToggle`，其余 4 任务基本持平或反超）主要源自 **`mujoco_warp` 不支持 `noslip_iterations=2`** 引起的微小足底接触 sim-to-sim 偏移，叠加 `bf16` 策略推理与 10 路点 IK 简化。

## 4. SONIC v1.1 90,000 Resets GPU 采集与计时

配方与 CPU `D_Sx`（`selfmodel_sonicdex1data_20261201`）一致（放大至 2× = 90,000 resets，其中 `b1` 45,000 resets 使用完全相同种子）：原地（`--no-walk`），`perturb = 0.005 rad`，`delay_f = 4`，2.0 s reset settle，宽松停稳规则（`5 cm/s`，最长 `6 s`，保持 `7.5 s`），`B = 8,192`，encoder `fp32` + decoder/kPlanner `fp16`，`--planner-chunk 512`，单张 RTX 5090。

### 4.1 总耗时与显式 CUDA Event 分项（`outputs/gpu_collect_sonic_20261205/gpu_collect_summary.json`）

- **实测总耗时**：**`1,325.86 s`（`22.10 min`）**（纯采集循环 `1,291.79 s` / `21.53 min`）。
  - 对比 12 核 CPU 基线（45k 耗时 `26.6 h`，等比 90k 约 **`53.2 h`**），单卡提速 **~144×**。
- **吞吐与稳定性**：`12,065` global ticks，有效控制吞吐 **`76,511 ctrl/s`**，`fell = 189 (0.21%)`，`lost = 9,359 (10.40%)`。

| 阶段 / 模块（显式 CUDA Event） | 耗时 (s) | 耗时 (min) | 占总时长 | 说明 |
|---|---:|---:|---:|---|
| `kPlanner`（GPU） | 606.42 | 10.11 | 45.7% | 774 MB MMM Transformer，Inductor FP16，`8,522,047` 次调用（均摊 `71.2 µs/次`） |
| MuJoCo Warp 物理（GPU） | 417.90 | 6.97 | 31.5% | `12,065` global ticks × 8,192 envs（4×5 ms 子步，CUDA Graph） |
| GPU 全身 IK | 138.01 | 2.30 | 10.4% | `BatchedWholeBodyIK`，99 次大批量求解 |
| Reset 与队列管理 | 71.74 | 1.20 | 5.4% | 90k 次 5 mm 落脚 + 初始 kPlanner 状态重置 |
| SONIC Encoder + Decoder（GPU） | 58.98 | 0.98 | 4.4% | 41.2M 参数 MLP（`enc fp32 / dec fp16`） |
| GPU 初始化 | 25.50 | 0.43 | 1.9% | 命中 Inductor 缓存（首次冷编译约 `60.6 s`） |
| 片段打包 `pack` | 10.85 | 0.18 | 0.8% | 152,852 条单手片段（10,361,176 行） |
| 磁盘写入 `io` | 5.73 | 0.10 | 0.4% | 3.46 GB 未压缩 `.npz` |
| Warp FK（GPU） | 3.58 | 0.06 | 0.3% | 12,065 ticks × 8,192 envs 腕部/踝部正运动学 |
| 计划生成 `plan_gen` | 2.34 | 0.04 | 0.2% | 16 CPU workers 生成 90k 计划 |

注：`sim_total_s = 651.26 s`（含物理步与宿主侧同步）和 `ref_interp_s = 333.72 s`（含 kPlanner 等待）为外层墙钟计时，与上方按 GPU CUDA event 拆分的各核函数耗时有重叠，分析瓶颈以 CUDA event 拆分为准。

### 4.2 数据规模与 CPU 基线分布对照

共产出 **`152,852`** 条单手片段（`124,808` 条 settled kept），**`10,361,176`** 行，未压缩 **`3.46 GB`**。`b1` 与 CPU `selfmodel_sonicdex1data_20261201` 种子完全一致：

| 子集 | Resets | 片段数 | Kept 比例 | 有效行数 | `jaw_err` 中位 | `att_err` 中位 | `ik_err` 中位 | `fell / lost` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GPU `b1/data3`** | 30,000 | 41,828 | 78.83% | 3,174,737 | 12.00 cm | 29.78° | 0.057 cm | 总体 0.21% / 10.40% |
| CPU `data3`（同种子） | 30,000 | 42,028 | ~79% | ~3.13M | 12.65 cm | 31.5° | — | 0.2% / 9.6% |
| **GPU `b1/data3b`** | 15,000 | 34,656 | 85.28% | 2,008,441 | 8.01 cm | 19.54° | 0.005 cm | — |
| CPU `data3b`（同种子） | 15,000 | 34,027 | 84.1% | ~1.95M | 8.20 cm | 19.85° | — | 0.2% / 12.6% |
| **GPU `b2/data3`** | 30,000 | 41,852 | 78.53% | 3,181,979 | 12.12 cm | 29.97° | 0.060 cm | — |
| **GPU `b2/data3b`** | 15,000 | 34,516 | 85.23% | 1,996,019 | 8.02 cm | 19.43° | 0.005 cm | — |

当前状态与未验证项：本次 SONIC 90k 运行仅完成了数据采集、计时统计与与 CPU 基线的分布核对，尚未用这份 GPU 数据训练 `D_Sx_gpu` 并在 CPU MuJoCo 闭环任务上评测。

## 5. 附：6 个原地精密任务中 ScaleBFM Direct 低于 SONIC Direct 的根因核查

针对自建 6 个原地精密任务（`np_run_v3_scalebfm_60.sh` / `np_run_v3_sonic_60.sh`，60 局/任务）中 ScaleBFM Direct 成功率低于 SONIC Direct 的现象，核查全部原始 `jsonl` 日志确认 **无代码或评测 bug**：两个控制器的 `ik_cm` 均为 `0.00–0.01 cm`，`odo_cm = 0.00 cm`，`odo_deg = 0.00°`，感知误差 `seen_cm` 一致。

真实原因来自三个物理与接口差异：

1. **跟踪锚点不同引起的手腕姿态杠杆臂放大**：Dex1 指尖/木棍前端距 `wrist_yaw_link` 约 13–18 cm。ScaleBFM 以 `wrist` 为跟踪目标，而 SONIC `vr3pt` 直接跟踪手腕前方 18 cm 处的虚拟目标点。把 `pregrasp` 实测末端误差 `TIP` 拆为掌心误差 `PALM` 与腕转角引起的杠杆臂误差 `LEVER = |tip - palm|`：

| 任务 | ScaleBFM Direct (`PALM` / 腕转角 `rot` / `LEVER` → `TIP`) | SONIC Direct (`PALM` / 腕转角 `rot` / `LEVER` → `TIP`) | Direct 成功数 (BFM vs SONIC) |
|---|---|---|---|
| `PianoPress` | 2.52 cm / 13.0° / 3.19 cm → 5.15 cm | 1.80 cm / 11.7° (`entry` 6.9°) / 2.29 cm → 3.55 cm | 0/60 vs 13/60 |
| `PegBox` | 2.41 cm / 8.8° (`entry` 13.4°) / 2.36 cm → 3.74 cm | 1.25 cm / 6.2° (`entry` 10.9°) / 1.33 cm → 1.91 cm | 13/60 vs 30/60 |
| `BreakerToggle` | 1.75 cm / 9.3° / 2.31 cm → 3.47 cm | 2.40 cm / 6.2° / 1.19 cm → 3.41 cm | 0/60 vs 6/60 |
| `JengaPush` | 1.97 cm / 8.7° (`entry` 12.2°) / 2.32 cm → 3.01 cm | 1.26 cm / 6.0° (`entry` 8.5°) / 1.34 cm → 2.25 cm | 25/60 vs 30/60（严格 `11/60` vs `1/60`） |
| `ButtonPress` | 1.68 cm / 6.9° / 1.70 cm → 2.83 cm | 1.68 cm / 6.1° / 0.96 cm → 2.52 cm | 6/60 vs 5/60 |

2. **任务区间与偏差/方差结构**：6 个原地精密任务都落在胸前站立舒适区（`z ≈ 0.78 m`，无深蹲、无行走），避开了 SONIC `kPlanner` 在深蹲与大范围伸手时 `~10% lost`、12 cm 误差的弱区；且 ScaleBFM 是**系统性偏置大、随机方差极小**，SONIC 是**站立均值偏置较小但随机抖动大**（例如 `JengaPush` 严格不碰歪邻块时 ScaleBFM Direct `11/60` 反超 SONIC Direct `1/60`）。
3. **Dex1 轻 150 g 的重力过补偿**：与 `dex1_mass_20261201.md` 一致，ScaleBFM 叠加约 `+1.0–1.5 cm` 的系统性 `z` 抬高与腕部上翘。正因为 ScaleBFM 的误差高度确定且可预测，加自身模型后 6 任务合计成功率从 `22.2%` 跃升至 `88.1%`（CPU `D2x`）/ `82.8%`（GPU `D2x_gpu`）。

## 6. 复现命令

```bash
PY=/workspace/envs/mjwarp/bin/python

# 1. ScaleBFM 90k resets GPU 采集（单卡 RTX 5090 约 10.1 分钟）
CUDA_VISIBLE_DEVICES=0 $PY scripts/experiments/selfmodel_gpucollect_20261205/gpu_stream_collect.py \
    --out outputs/gpu_collect_20261205 --batch-size 8192

# 2. SONIC v1.1 90k resets GPU 采集（单卡 RTX 5090 约 22.1 分钟）
CUDA_VISIBLE_DEVICES=0 $PY scripts/experiments/selfmodel_gpucollect_20261205/gpu_stream_sonic.py \
    --out outputs/gpu_collect_sonic_20261205 --batch-size 8192 --planner-chunk 512

# 3. FK/IK 与闭环一致性检查
CUDA_VISIBLE_DEVICES=0 $PY scripts/experiments/selfmodel_gpucollect_20261205/test_gpu_ik_parity.py
CUDA_VISIBLE_DEVICES=0 $PY scripts/experiments/selfmodel_gpucollect_20261205/test_gpu_sim_parity.py
```

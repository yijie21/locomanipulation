# LocoMan · Commit-VLA & CoEvoDAgger（Unitree G1 人形机器人闭环自进化框架）

本分支包含两条完整可复现、严格盲测验证的人形机器人 VLA 闭环改进流水线，统一部署在 **Unitree G1 36 任务 LocoMan** 平台（`GR00T-N1.7` + 50 Hz 64 维 SONIC FSQ 潜在运动令牌 + 左/右手闭合控制）上：

1. **Commit-VLA（[`commit_vla/`](commit_vla/)，无教师创新主线）**：基于对 5 Hz 闭环重规划下*重规划诱导动作停滞（replanning-induced motion stalling）*的机制定位，提出**无教师配对延续-覆盖分支采集（Step A）** + **纯物理速度与尺度对齐计划后缀残差适配器及优势头（Step B `ExecutionFeedbackAdapter`）**，不依赖任何特权教师、手工原语或外置视觉诊断服务；在纯 5 Hz 零运行时门控（`fixed10`）下即在盲测 `eval_official` 全协议超越冻结 `70k` 与特权教师 `CoEvo-P1-LoRA`，叠加零调参学出优势门控（$\hat{\Delta}_t > 0$）或阶段重置门控（`pr_gate_r1`）后进一步跃升。
2. **CoEvoDAgger（[`coevodagger/`](coevodagger/)，强特权教师复现基线）**：严格复现自 *CoEvoDAgger: A Self-Improving Agentic DAgger Framework for Robot Manipulation*（`arXiv:2612.13474v1`）的标准化基线；训练/采集阶段使用失败感知接管监控、可逆探索树、可逆交还（Reversible Handback）、SAM3/Cosmos 视觉诊断与对比式 Teacher 进化，测试阶段关闭全部额外模块执行纯策略盲测。

---

## 零、Commit-VLA 核心结果与使用说明（无教师创新主线）

所有机制诊断、消融选型与 Step A 采集严格限定在 `train_raw`（按唯一 `rec_name` 做 80/20 隔离为 `harvest80` 与 `dev20`，仅用 `pert_seed ∈ {-1, 0, 1}`）；所有最终盲测在完全隔离的 `eval_official` 上对冻结模型一次性执行，独立逐 tick 物理跌倒审计全线 **`0` 跌倒**。详细统计与 2×2 因子消融见 [commit_vla/results/COMMIT_VLA_SUMMARY.md](commit_vla/results/COMMIT_VLA_SUMMARY.md)；**含 P0/P1、无偏残余可救回性诊断、Phase 0 Basin-Bridging 7-Arm 验证、已证伪假设与全资产盘点的阶段总档案**见 [commit_vla/results/RESEARCH_ARCHIVE_AND_LESSONS.md](commit_vla/results/RESEARCH_ARCHIVE_AND_LESSONS.md)。

### 0.1 严格盲测 `eval_official` 主表（12 任务 × 20 官方场景 × `pert_seed2 & nom` = 480 局/行，0 跌倒）

| 策略（盲测 `eval_official`, `standard30`） | 特权教师 | `ALL (480)` | `Δ vs 70k e10`（95% CI） | `TGT_p` | `TGT_n` | `RET_p` | `RET_n` | `rst%` |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| `70k @ fixed5`（官方 0.1 s 默认） | 无 | 41.7% | — | 18.8% | 32.2% | 63.8% | 96.7% | — |
| `70k @ fixed10`（5 Hz 同机基准） | 无 | 52.3% | `0.0` | 30.6% | 41.9% | 70.0% | 98.8% | 44.1% |
| `Abl: Naive Action-Hist @ fixed10`（因果混淆对照） | 无 | 35.6% | `-16.7 [-21.9, -11.5]` | 15.0% | 36.9% | 45.0% | 65.0% | 57.9% |
| `Abl: BaseOnly + vel_suffix @ fixed10`（无 Step A） | 无 | 51.0% | `-1.2 [-5.0, +2.5]` | 29.4% | 40.0% | 68.8% | 98.8% | 42.2% |
| `Abl: Step A + Markov-2B L16 @ fixed10`（无适配器） | 无 | 57.7% | `+5.4* [+1.2, +9.8]` | 29.4% | 60.6% | 68.8% | 97.5% | 37.1% |
| `CoEvo-P1-LoRA @ fixed10` | **有** | 58.3% | — | 33.1% | 56.9% | 76.2% | 93.8% | — |
| **`Commit-VLA @ fixed10`（纯 5 Hz 零门控）** | **无** | **60.0%** | **`+7.7* [+3.3, +12.1]`** | **36.9%** | **56.9%** | **75.0%** | **97.5%** | **33.7%** |
| `70k @ fixed30` / `fixed40` / `pr_gate_r1` | 无 | 64.2 / 65.4 / 67.1% | `+11.9* / +13.1* / +14.8*` | 45.0 / 50.0 / 50.0% | 60.6 / 58.1 / 61.9% | 77.5 / 77.5 / 82.5% | 96.2 / 98.8 / 96.2% | 36.4 / — / 27.4% |
| **`Commit-VLA @ learned_gate (τ=0.0)`（零启发式门控）** | **无** | **64.6%** | **`+12.3* [+7.5, +17.3]`** | **52.5%** | 55.0% | 77.5% | 95.0% | 31.0% |
| **`Commit-VLA @ pr_gate_r1`（最差单任务 `Δ=0.0%`）** | **无** | **67.9%** | **`+15.6* [+10.8, +20.0]`** | 46.2% | **66.9%** | **83.8%** | **97.5%** | **24.7%** |
| *正交叠加：`CoEvo-P1-LoRA @ fixed30` / `+ pr_gate_r1`* | *有* | *67.5% / 70.4%* | — | *48.8% / 54.4%* | *70.6% / 67.5%* | *71.2% / 80.0%* | *95.0% / 98.8%* | — |

- **新鲜未见 `extra_ood`（`pert_seed=3`, 240 局）**：`70k fixed10 = 49.6%`、`CoEvo-P1 fixed10 = 47.9%`、**`Commit-VLA fixed10 = 52.1%`**、**`Commit-VLA learned_gate = 59.6% (+10.0 pp*)`**、**`Commit-VLA pr_gate_r1 = 60.4% (+10.8 pp*)`**（正交 `CoEvo-P1 + pr_gate_r1 = 67.5%`）。
- **官方标定初始化协议 `official_cal40`（`nom`, 240 局）**：`70k fixed10 = 50.4%`、`CoEvo-P1 fixed10 = 58.3%`、**`Commit-VLA fixed10 = 62.9% (+12.5 pp*)`**、**`Commit-VLA learned_gate = 72.9% (+22.5 pp*, TGT=69.4% 全场最高)`**、**`Commit-VLA pr_gate_r1 = 71.7% (+21.2 pp*)`**（正交 `CoEvo-P1 + pr_gate_r1 = 77.1%`）。

### 0.2 Commit-VLA 端到端复现命令

```bash
# 1. 本地/远端 CPU 单元测试（24 项，无需 GPU）
"$PY" -m unittest commit_vla.test_commit_vla_local -v

# 2. Step A：多卡分片配对 Continue-30 vs Replace-10 采集（严格限于 train_raw / harvest80）
CUDA_VISIBLE_DEVICES="$GPU" MUJOCO_EGL_DEVICE_ID="$GPU" "$PY" -u -m commit_vla.harvest_paired \
  --runtime-ckpt "$RT_70K" --out-dir "$OUT_HARVEST" \
  --tasks Bimanual-Coordination/task3 Long-Horizon-Execution/task3 Long-Horizon-Execution/task6 \
          Lower-Body-Control/task2 Postural-Adaptation/task1 Postural-Adaptation/task5 \
          Upper-Body-Manipulation/task2 Whole-Body-Coordination/task1 \
  --scenes-per-task 15 --pert-seeds -1 0 1 \
  --branch-ticks 10,30,50,70,90,110,130,150,180,220,260 \
  --max-branches-per-ep 3 --use-cont30 --downstream-mode pr_gate_r1 \
  --shard-idx "$SHARD" --num-shards "$NUM_SHARDS"

# 全部分片完成后组装 LeRobot v2.1 数据集
"$PY" -u -m commit_vla.harvest_paired --build-only \
  --out-dir "$OUT_HARVEST" --dataset-out-dir "$HARVEST_DS"

# 3. Step B：8 卡 DeepSpeed ZeRO-2 联合训练旗舰（vel_suffix + VLM LoRA r=16 + adv_head）
"$PY" -m torch.distributed.run --nproc_per_node=8 -m commit_vla.train_commit_vla \
  --mode train --output-dir "$RUN_DIR" \
  --base-dataset-path "$BASE_DATASET" --harvest-dataset-path "$HARVEST_DS" \
  --ablation-mode vel_suffix --harvest-lambda 0.30 --adv-loss-weight 0.20 \
  --suffix-scale 20.0 --p-drop-suffix 0.15 --no-use-track-err \
  --synth-base-suffix --synth-stale-prob 0.20 \
  --lora-r 16 --lora-alpha 32 --max-steps 1200 --save-steps 600 \
  --global-batch-size 64 --learning-rate 2e-5 --adapter-lr 1e-4 --num-gpus 8

# 导出匹配 WiSE-FT 权重与推理运行时目录
"$PY" -u -m commit_vla.train_commit_vla --mode export_wise \
  --output-dir "$WISE_DIR" --tuned-ckpt "$RUN_DIR/checkpoint-1200" \
  --lora-r 16 --lora-alpha 32 --alpha-vlm 0.85 --alpha-cond 0.55 --alpha-dit 0.35 --alpha-adapter 0.55

# 4. 严格盲测 eval_official（支持 fixed10 / learned_gate / pr_gate_r1 / hybrid_gate）
CUDA_VISIBLE_DEVICES="$GPU" MUJOCO_EGL_DEVICE_ID="$GPU" "$PY" -u -m commit_vla.eval_commit_vla \
  --runtime-ckpt "$RT_FLAGSHIP" --ef-adapter-dir "$WISE_DIR" --out-dir "$EVAL_OUT" \
  --split eval_official --num-scenes 20 --pert-mode pert_seed2 \
  --exec-mode fixed10 --tau 0.0 --shard-idx "$SHARD" --num-shards "$NUM_SHARDS"
```

---

## 一、CoEvoDAgger 基线实验结果（Branch A · 360 集配对盲测）

遵循 CoEvoDAgger 的 8 目标 + 4 保留任务评测协议，在冻结的 **Branch A** 子集上进行严格配对盲测（相同任务、场景、扰动偏移与策略随机种子，官方判分器 `OfficialJudge`，10,000 次配对自助法置信区间，种子 `20261214`）：
- **8 个目标任务（Target，覆盖全部 6 大类别，240 回合 = 160 Nominal / 80 ID / 80 OOD）**：`Bimanual-Coordination/task3`、`Long-Horizon-Execution/task3`、`Long-Horizon-Execution/task6`、`Lower-Body-Control/task2`、`Postural-Adaptation/task1`、`Postural-Adaptation/task5`、`Upper-Body-Manipulation/task2`、`Whole-Body-Coordination/task1`。
- **4 个保留任务（Retention，Tier-A 锚点，严禁进入任何纠错训练集，120 回合 = 80 Nominal / 40 ID / 40 OOD）**：`Bimanual-Coordination/task6`、`Lower-Body-Control/task1`、`Postural-Adaptation/task4`、`Upper-Body-Manipulation/task3`。

### 1.1 主结果对比表（全部策略官方跌倒率均为 `0.00%`）

| 策略 | Target Full (240) | Target ID (80) | Target Nom (160) | Target OOD (80) | Retention Full (120) | Retention ID (40) | Retention OOD (40) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `70k`（官方基座） | 37.92% (91) | 42.50% (34) | 43.75% (70) | 26.25% (21) | 87.50% (105) | 97.50% (39) | 67.50% (27) |
| `Step 3`（历史旧流水线） | 38.75% (+0.83) | 46.25% (+3.75) | 45.00% (+1.25) | 26.25% (+0.00) | 90.83% (+3.33) | 100.00% (+2.50) | 77.50% (+10.00) |
| `Step 4 R2`（历史旧流水线） | 47.92% (+10.00) | 55.00% (+12.50) | 57.50% (+13.75) | 28.75% (+2.50) | 82.50% (-5.00) | 97.50% (+0.00) | 57.50% (-10.00) |
| `Step 4C`（历史旧流水线） | 47.92% (+10.00) | 48.75% (+6.25) | 54.37% (+10.62) | 35.00% (+8.75) | 82.50% (-5.00) | 97.50% (+0.00) | 52.50% (-15.00) |
| **`CoEvo-P1-LoRA`** *(全量 base + 历史两轮救援，验证 Sec. III-E)* | **50.00% (+12.08)** `[+4.58, +19.58]` | **56.25% (+13.75)** `[+1.25, +26.25]` | **58.75% (+15.00)** `[+5.00, +24.38]` | 32.50% (+6.25) | **89.17% (+1.67)** | 97.50% (+0.00) | **70.00% (+2.50)** |
| **`CoEvo-R1`** *(严格零保留 `onpolicy_base` + R1 68 条)* | 43.75% (+5.83) | 45.00% (+2.50) | 52.50% (+8.75) | 26.25% (+0.00) | 86.67% (-0.83) | **100.00% (+2.50)** | 65.00% (-2.50) |
| **`CoEvo-R2`** *(严格零保留 `onpolicy_base` + R1+R2 119 条)* | 43.33% (+5.42) | 46.25% (+3.75) | 51.88% (+8.12) | 26.25% (+0.00) | 84.17% (-3.33) | 97.50% (+0.00) | 62.50% (-5.00) |
| **`CoEvo-R2-FullBase`** *(全量 base + 纯 CoEvo R1+R2 119 条)* | **45.42% (+7.50)** `[+0.42, +14.58]` | **56.25% (+13.75)** `[+1.25, +26.25]` | **54.37% (+10.62)** `[+1.25, +20.00]` | 27.50% (+1.25) | **85.83% (-1.67)** | 95.00% (-2.50) | **67.50% (+0.00)** |

> 完整 12 任务分项明细与置信区间见 [coevodagger/results/final_coevodagger_report.md](coevodagger/results/final_coevodagger_report.md) 与 [coevodagger/results/COEVODAGGER_SUMMARY.md](coevodagger/results/COEVODAGGER_SUMMARY.md)。

### 1.2 两轮 Teacher–Student 共进化指标（384 `train_raw` 场景/轮）

| 指标 | Round 1 ($\pi_{\theta_0}, \mathcal{M}_0$) | Round 2 ($\pi_{\theta_1}, \mathcal{M}_1$) | 变化 |
|---|---:|---:|---:|
| 学生基础成功率（`base_success`） | `116 / 384 (30.21%)` | **`143 / 384 (37.24%)`** | **`+7.03 pp`** |
| 端到端哈希验证纠错轨迹（`recovered_verified`） | `68 / 268`（8/8 任务） | `51 / 241`（8/8 任务） | 累计 **119 条**独特轨迹 |
| 总解出率（`base_success + recovered`） | `184 / 384 (47.92%)` | **`194 / 384 (50.52%)`** | **`+2.60 pp`** |
| 关键难任务 `Corr. SR` | LB2 `57.5%` / LH6 `24.0%` / PA1 `8.3%` / UB2 `14.3%` | **LB2 `72.2%` / LH6 `37.5%` / PA1 `17.1%` / UB2 `18.4%`** | **`+4.1` 至 `+14.7 pp`** |
| 平均 Teacher 干预步占比（`teacher_frac`） | `6.23%`（>93.7% 学生自执行） | `7.66%`（>92.3% 学生自执行） | 极低干预侵入 |
| 对比兄弟对（同一快照 `(win, fail)`） | `167` 对 | `176` 对 | 累计 `343` 对 |
| 进化后 Teacher 技能库 $\mathcal{M}_k$ | `40` 条有效 / `48` 总计（淘汰 `8`） | **`50` 条有效 / `70` 总计（淘汰 `20`）** | 触发条件精准演化 |

### 1.3 8 个目标任务 Full（30 回合/任务）逐项对比

| Target Task (Full 30 eps) | 70k | Step 4C | CoEvo-P1-LoRA | CoEvo-R1 | CoEvo-R2 | CoEvo-R2-FullBase |
|---|---:|---:|---:|---:|---:|---:|
| `Bimanual-Coordination/task3` | 66.67% | 60.00% | 66.67% | 66.67% | 60.00% | 66.67% |
| `Long-Horizon-Execution/task3` | 26.67% | 33.33% | 26.67% | 26.67% | **33.33%** | 26.67% *(Nom 40%)* |
| `Long-Horizon-Execution/task6` | 56.67% | **83.33%** | 73.33% | 63.33% | 76.67% *(Nom 100%)* | 80.00% *(ID 100%, OOD 60%)* |
| `Lower-Body-Control/task2` | 6.67% | 63.33% | **76.67%** | **76.67%** *(Nom 90%)* | 66.67% *(Nom 80%)* | 46.67% |
| `Postural-Adaptation/task1` | 16.67% | **30.00%** | **30.00%** | **30.00%** | 26.67% | 6.67% |
| `Postural-Adaptation/task5` | **56.67%** | 50.00% | 43.33% | 30.00% | 53.33% *(OOD 40%)* | 40.00% |
| `Upper-Body-Manipulation/task2` | 26.67% | 33.33% | 46.67% | 30.00% | 0.00% | **56.67%** *(ID 90%, Nom 85%)* |
| `Whole-Body-Coordination/task1` | **46.67%** | 30.00% | 36.67% | 26.67% | 30.00% | 40.00% *(OOD 40%)* |

### 1.4 关键科学发现与结论

1. **Retention-Aware 更新彻底解决旧流水线的 OOD 灾难性遗忘**：原 Step 4/4C 冻结 VLM 且未做控制器切换块截断，导致 Retention OOD 暴跌 `−10` 至 `−15 pp`。切换到 CoEvoDAgger Sec. III-E（冻结视觉编码器 + 112 层原生 PyTorch VLM LoRA + 二进制控制器切换 40 步动作块截断 + 分段加权 + Modality-Specific WiSE-FT）后，`CoEvo-P1-LoRA` 达到 **Target Full `50.00% (+12.08 pp)`** 且 **Retention Full `89.17% (+1.67 pp)`、Retention OOD `70.00% (+2.50 pp)`**；即便完全不喂 Retention 数据的 `CoEvo-R1` 仍守住 Retention OOD `65.00%`；`CoEvo-R2-FullBase` 实现 **Retention OOD `67.50% (+0.00 pp)` 零遗忘** 与 **Target ID `56.25% (+13.75 pp)` 统计显著提升**。
2. **定位了原版 CoEvoDAgger 迁移至低基线人形平台的核心瓶颈**：在桌面操作基准（如 RoboCasa365 / LIBERO）上基座策略成功率更高，故 `onpolicy_base` 样本充足；但在 36 任务人形平台上，`70k` 在难任务上基线成功率仅 12.5%–25%，导致 `onpolicy_base` 仅有 `68` 条（`Upper-Body/task2` 仅 6 条）。因 CoEvoDAgger 纠错轨迹裁去前缀（`pre_context_ticks=0`），`CoEvo-R2`（`onpolicy_base` + `λ=0.40` / `800` 步）出现前期状态覆盖匮乏（`Upper-Body/task2` 掉至 `0/30`）；换用全量基座混合配方（`CoEvo-R2-FullBase`：全量基座 + `λ=0.25` / `1200` 步 / WiSE `0.85/0.55/0.35`，使用完全相同的 `round2/corr`）后，`Upper-Body/task2` 跃升至 **`56.67%`（Nominal `85%`，ID `90%`，全策略最高）**。
3. **离线复核本页全部统计（无需 GPU，1 秒完成）**：
   ```bash
   python3 -m unittest coevodagger/test_phase1_local.py coevodagger/test_phase2_local.py coevodagger/test_phase3_local.py
   python3 coevodagger/report.py \
     --candidate CoEvo-P1-LoRA=coevodagger/results/phase1_vlm_lora_eval_360.jsonl \
     --candidate CoEvo-R1=coevodagger/results/round1_eval_360.jsonl \
     --candidate CoEvo-R2=coevodagger/results/round2_eval_360.jsonl \
     --candidate CoEvo-R2-FullBase=coevodagger/results/round2_fullbase_eval_360.jsonl \
     --out-json /tmp/check_report.json --out-md /tmp/check_report.md
   diff -u coevodagger/results/final_coevodagger_report.md /tmp/check_report.md
   ```

---

## 二、框架结构与代码地图

`coevodagger/` 通过自包含的 `runtime_bridge.py` 桥接 Unitree G1 MuJoCo/SONIC 仿真与 GR00T-N1.7 上游训练/推理，彻底解耦且替代了旧 Step 2–4 流水线：

```
.
├── README.md                          # 本说明与实验总表（Commit-VLA + CoEvoDAgger）
├── commit_vla/                        # Commit-VLA 无教师创新主线（物理执行反馈延续 vs 覆盖）
│   ├── features.py                    # 严格因果 92 维本体物理速度、10 步历史与 40×66 计划后缀特征
│   ├── model.py                       # 零初始化残差 ExecutionFeedbackAdapter、adv_head 与 ODE Hook 推理
│   ├── harvest_paired.py              # Step A 无教师配对 Continue-30 vs Replace-10 采集与 LeRobot v2.1 构库
│   ├── train_commit_vla.py            # Step B 多卡 DeepSpeed ZeRO-2 联合训练、合成后缀负样本与匹配 WiSE-FT 导出
│   ├── eval_commit_vla.py             # 多协议分片盲测（fixed5..40 / learned_gate / pr_gate_r1 / hybrid_gate）与物理跌倒审计
│   ├── harvest_backtrack.py           # P1 K=8 失败回溯采集、>=2/3 复验与 LeRobot v2.1 构库
│   ├── diagnose_recoverability.py     # 对称选拔/验证种子隔离的无偏 2-Part 残余失败可救回性诊断
│   ├── pilot_basin_bridge.py          # Phase 0 7-Arm 双执行器 Basin-Bridging 可行性验证
│   ├── test_commit_vla_local.py       # 24 项本地 CPU 单元测试（因果性、零初始化、尺度对齐、WiSE、诊断与 Phase 0）
│   └── results/                       # COMMIT_VLA_SUMMARY.md 与阶段总档案 RESEARCH_ARCHIVE_AND_LESSONS.md
├── coevodagger/                       # CoEvoDAgger 主框架（强特权教师基线）
│   ├── manifest.py                    # Branch A 8 Target + 4 Retention 清单与配对评测作业生成器
│   ├── runtime_bridge.py              # 自包含运行时桥接（MuJoCo 36 任务环境、SONIC 流引导、OfficialJudge）
│   ├── det_snapshot.py                # mjSTATE_INTEGRATION + SONIC + RNG + 队列确定性快照与 t=0 哈希校验
│   ├── physical_monitor.py            # 任务无关原生 MuJoCo 物理异常监控与有效进度判定
│   ├── risk_predictor.py              # Sec. III-B 阶段条件注意力池化 + FiLM 失败风险预测器与接管监控
│   ├── collect_base_and_mc.py         # Phase 2 在策略基座 rollout（D）与蒙特卡洛失败率标注收集
│   ├── train_risk_predictor.py        # 按回合分组的 FailureRiskPredictor 训练脚本
│   ├── repair_primitives.py           # SONIC 1/16 FSQ 流形安全修复原语（重采样/全身残差/切空间引导/手部时序）
│   ├── exploration_tree.py            # Sec. III-C 持久化可逆探索树、中途挽救、多切换可逆交还与 t=0 重放校验
│   ├── teacher_evolution.py           # Sec. III-D 同父节点 (win, fail) 对比进化与弱条目淘汰（M_k -> M_{k+1}）
│   ├── harvest_coevodagger.py         # 多分片 CoEvoDAgger 纠错采集主入口（SAM3 + Cosmos VLM）
│   ├── build_student_dataset.py       # 选择性监督 LeRobot 数据集构建（controller_id / segment_weight / active_dim_mask）
│   ├── lora_and_merge.py              # 原生 PyTorch VLM LoRA（零 peft 依赖）、Modality-Specific WiSE-FT 与 NSP 投影
│   ├── finetune_coevodagger.py        # Sec. III-E 进程内 GR00T Hook 微调（40 步切换截断、掩码加权、NSP、WiSE 导出）
│   ├── eval_subset.py                 # 10-shard 纯策略盲测评测与分片合并
│   ├── report.py                      # 360 集严格配对 Bootstrap 统计报告生成器
│   ├── launch_phase1_smoke.sh         # Phase 1 确定性重放 / LoRA 冒烟 / 数据构建 / 训练 / 评测脚本
│   ├── launch_phase2.sh               # Phase 2 双机 MC 风险标注 + onpolicy_base 构建 + 风险模型训练脚本
│   ├── launch_phase3.sh               # Phase 3 多轮共进化采集 / Teacher 进化 / 数据累积 / 训练 / 融合 / 盲测脚本
│   ├── test_phase{1,2,3}_local.py     # 24 项本地 CPU 单元测试（无需 GPU）
│   └── results/                       # 已验证 360 集盲测 JSONL、汇总报表与总结文档
├── baselines/                         # 历史基线 1,080 集配对评测 JSONL（70k / Step 3 / Step 4 R2 / Step 4C）
├── basis/                             # SONIC 流形基、语义映射与 build_wholebody_basis_v2.py 提取的全身残差基
├── build_wholebody_basis_v2.py        # 全身经验残差基提取脚本（11 组 SONIC 步态与上肢模式）
├── env_70k/                           # 远端环境变量 env.sh、pyproject.toml、权重清单 base.json 与 SHA256SUMS
├── code/ .. code_v5_36tasks/          # Unitree G1 36 任务 MuJoCo/SONIC 环境、流引导器、SAM3/Cosmos 诊断服务
├── step1_baseline/                    # 官方 70k 全 36 任务基座盲测入口
└── mac_ssh_preflight.py               # 本机 SSH 远端环境只读盘点脚本
```

---

## 三、环境配置指南（从零搭建）

大体积模型权重、LeRobot 演示数据集、MuJoCo `.mjb` 缓存与 Python 虚拟环境不在 Git 仓库中。以下给出在双机 RTX 4090 D 集群上的完整搭建流程。

### 3.1 硬件红线与集群拓扑（严格遵守）

- **操作系统与驱动**：Ubuntu 22.04（x86_64），NVIDIA RTX 4090 D 24 GiB（实测驱动 `550.127.05`，CUDA `12.8`）。
- **物理 GPU 顺序**：所有命令强制设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID`。
- **绝对红线**：
  - **`4090a` 严禁使用物理 GPU 0**（承载 SAM3 与外部常驻进程），所有训练、采集与评测仅允许使用 **GPU `1, 2, 3`**；
  - `4090b` 可使用 **GPU `0, 1`**（GPU 0 兼跑 SAM3）；
  - 严禁停止 SAM3（端口 `18832`）或 `gpu_keepalive_gpus.py`；严禁通过 SSH 执行 `pkill -f`；
  - 运行 Cosmos VLM（端口 `18833`）的 GPU 上最多并行 `1` 个策略 worker；采集、训练、盲测分阶段串行。

| 主机 | 机器名（脚本校验） | Phase 2 收集 / 盲测分片（10 shards） | Phase 3 树采集（8 shards） | DeepSpeed 训练 |
|---|---|---|---|---|
| `4090a` | `di-20261118145956-zf4sr` | GPUs `1,1,2,2,3,3` → shards `0–5` | GPUs `1,1,2,2,3`（VLM 在 GPU `3`）→ shards `0–4` | GPUs `1,2,3`（3 卡 ZeRO-2） |
| `4090b` | `di-20261125134836-df8vq` | GPUs `0,0,1,1` → shards `6–9` | GPUs `0,0,1`（VLM 在 GPU `1`）→ shards `5–7` | 无 |

### 3.2 系统依赖与本机 SSH 别名

1. 在远端 Ubuntu 主机安装无头 EGL 渲染库与 FFmpeg（实测 `ffmpeg 4.4.2`，需 `libx264` 与 `ffprobe`）：
   ```bash
   sudo apt-get update && sudo apt-get install -y ffmpeg libegl1-mesa libgl1 libosmesa6 git-lfs
   ```
2. 在本机 `~/.ssh/config` 配置 `4090a` 与 `4090b`（真实 IP 与端口仅留本地，不入库）：
   ```sshconfig
   Host 4090a
       HostName <4090A_HOST>
       Port <4090A_PORT>
       User root
       ServerAliveInterval 30

   Host 4090b
       HostName <4090B_HOST>
       Port <4090B_PORT>
       User root
       ServerAliveInterval 30
   ```

### 3.3 Python 主虚拟环境（`$H/.venv`）

基于 **Python 3.10**（实测 `3.10.22`）与 `uv` 管理，完整锁定依赖见 [env_70k/pyproject.toml](env_70k/pyproject.toml)。

| 类别 | 实测锁定版本 |
|---|---|
| 深度学习与分布式训练 | `torch==2.7.0+cu128`、`torchvision==0.22.0+cu128`、`deepspeed==0.20.2`、`accelerate==1.15.0`、`transformers==4.57.3`、`diffusers==0.37.1`、`safetensors==0.7.0` |
| 仿真与全身控制 | `mujoco==3.3.6`、`dm-control==1.0.21`、`gear_sonic[sim]`、`decoupled_wbc[full]`、`unitree-sdk2py`、`onnxruntime-gpu==1.17.1` |
| 数据与视频处理 | `lerobot`（`github.com/songlin/lerobot@09929d80`）、`pyarrow==24.0.0`、`pandas==2.3.3`、`numpy==1.26.4`、`opencv-python==4.11.0`、`imageio==2.37.3`、`tyro==1.0.13` |
| 零 `peft` 依赖说明 | `coevodagger/lora_and_merge.py` 使用纯原生 PyTorch `LoRALinear` 实现 VLM LoRA 注入与无损合并，**无需安装 `peft` 或 `flash_attn`** |

```bash
# 在共享目录 $H（默认 /wuji-vefps-D/wuji-il/yijie/code/HUMANO）构建虚拟环境
uv venv --python 3.10 .venv
uv sync
uv pip install "deepspeed==0.20.2" "accelerate==1.15.0" "pyarrow==24.0.0" "pandas==2.3.3" "imageio[ffmpeg]==2.37.3"
```

### 3.4 上游代码、模型权重与数据集部署

默认共享目录约定（可通过环境变量 `MVP`、`REF`、`S` 覆盖）：
```bash
export MVP=/wuji-vefps-D/wuji-il/yijie/locoman_mvp
export REF="$MVP/evals_v5_36tasks/e1e_70000_20261212"
export S="$MVP/coevodagger_20261215"
```

1. **部署官方判分器与训练版 GR00T-N1.7**：
   - 将官方 LocoMan 仓库提交 `1ccfddefc6e1a3cb90c7016808731ee90525fcf4` 置于 `$REF/official`（提供 `checker_for` 与 `checkpoint.prepare`），训练版 GR00T-N1.7 置于 `$REF/upstream`，将本仓库 `env_70k/` 内容同步至 `$REF/`。
   - 任何远端执行前先 `cd "$REF" && source env.sh`，并始终使用 `"$PY"`（`$H/.venv/bin/python`）与 `"$H/.venv/bin/torchrun"`。
2. **下载官方权重与 VLM 骨干**：
   - **官方 `checkpoint-70000`**：从 Hugging Face [`Zhutengjie/LocoMan`](https://huggingface.co/datasets/Zhutengjie/LocoMan/tree/48eb3836d72805bb2c672001401f668afb06c928/models/gr00t/checkpoint-70000)（revision `48eb3836d72805bb2c672001401f668afb06c928`，见 [env_70k/base.json](env_70k/base.json)）下载至 `$MVP/checkpoints/locoman_official/checkpoint-70000`，并用 [env_70k/SHA256SUMS](env_70k/SHA256SUMS) 核验哈希。
   - **`nvidia/Cosmos-Reason2-2B`**：缓存至 `$MVP/checkpoints/locoman_official/nvidia/Cosmos-Reason2-2B`（供离线训练与采集 VLM 诊断服务使用）。
   - 生成离线推理运行时目录（自动校验 `unitree_g1_sonic` 槽位 `11`）：
     ```bash
     cd "$REF" && source env.sh && "$PY" "$REF/base.py"
     ```
3. **准备 36 任务基座数据集、MuJoCo 资产与本仓库代码**：
   - 官方 4,549 条演示集（`sonic_six_mujoco_left`）转换为 LeRobot v2.1 放至 `$MVP/datasets/locoman_36tasks_base`。
   - 场景 XML 资产放至 `$MVP/LocoMan_fast/data`，运行 `code_v5_36tasks/stage_locoman_fast_and_disjoint.py` 与 `precompile_mjb_and_audit_disjoint36.py` 生成训练/评测零重叠清单与 `.mjb` 缓存。
   - 同步本仓库的 `code/`..`code_v5_36tasks/` 到 `$MVP/`，同步 `basis/sonic_manifold_basis.npz`、`basis/semantic_manifold_map.npz` 到 `$MVP/checkpoints/`，同步 `coevodagger/` 与 `basis/wholebody_empirical_basis_v2.npz` 到 `$S/`：
     ```bash
     mkdir -p "$S/basis"
     rsync -av coevodagger/ 4090a:"$S/coevodagger/"
     rsync -av basis/wholebody_empirical_basis_v2.npz 4090a:"$S/basis/"
     ```
4. **启动常驻 SAM3 定位服务（仅 Phase 3 树采集需要，两机本机各启一个）**：
   ```bash
   # 在独立 venv_sam3 环境中启动（4090a/4090b 均默认监听 18832）
   CUDA_VISIBLE_DEVICES=0 /path/to/venv_sam3/bin/python -s scripts/rsi/sam3_server.py --port 18832
   ```
   > Cosmos VLM 视觉诊断服务（端口 `18833`）由 `launch_phase3.sh` 在采集前自动拉起并在退出时自动回收，无需手动管理。

5. **环境一键自检（`4090a` GPU 1）**：
   ```bash
   cd "$REF" && source env.sh
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1 \
     PYTHONPATH="$S:$PYTHONPATH" "$PY" - <<'PY'
   import torch, mujoco, deepspeed, gr00t
   from coevodagger import runtime_bridge as rb
   print("OK:", torch.__version__, "CUDA:", torch.cuda.is_available(),
         "MuJoCo:", mujoco.__version__, "GR00T:", gr00t.__file__,
         "Judge:", rb.OfficialJudge.__name__)
   PY
   ```

---

## 四、端到端使用说明（CoEvoDAgger 全流程）

以下命令均假定已完成第三节部署，且本地运行报告/单测位于仓库根目录，远端运行位于 `$S`（默认 `$MVP/coevodagger_20261215`）。

### Step 0 · 本地 CPU 单元测试（无需 GPU）

```bash
python3 -m unittest coevodagger/test_phase1_local.py coevodagger/test_phase2_local.py coevodagger/test_phase3_local.py
```

### Step 1 · Phase 1 冒烟校验（`4090a`）

构建全量基座软链接视图并校验 112 层 VLM LoRA 梯度、冻结视觉编码器、控制器切换截断与 WiSE 无损合并（合并误差 `< 1e-6`）：

```bash
# 仅在 4090a 执行
bash "$S/coevodagger/launch_phase1_smoke.sh" build
bash "$S/coevodagger/launch_phase1_smoke.sh" lora_smoke
# 可选：对任意一条验证轨迹 .pkl 做 t=0 全程哈希确定性重放验证
bash "$S/coevodagger/launch_phase1_smoke.sh" det_test /path/to/verified_episode.pkl
```

### Step 2 · Phase 2 在策略基座收集与失败风险预测器训练（Sec. III-B）

1. **双机 10-shard 并行收集 256 个 `train_raw` 场景的在策略基座成功轨迹 $D$ 与蒙特卡洛失败率标注 $y_t$**：
   ```bash
   # 在 4090a 执行（shards 0–5，GPUs 1,2,3）
   bash "$S/coevodagger/launch_phase2.sh" collect_4090a \
     --scenes-per-task 16 --suites nominal,perturbed --mc-rollouts 3 \
     --mc-snapshots-per-fail 4 --mc-snapshots-per-success 2

   # 同时在 4090b 执行（shards 6–9，GPUs 0,1）
   bash "$S/coevodagger/launch_phase2.sh" collect_4090b \
     --scenes-per-task 16 --suites nominal,perturbed --mc-rollouts 3 \
     --mc-snapshots-per-fail 4 --mc-snapshots-per-success 2
   ```
2. **导出在策略基座集 `onpolicy_base` 并训练 `FailureRiskPredictor`（仅 `4090a`）**：
   ```bash
   bash "$S/coevodagger/launch_phase2.sh" build_base
   bash "$S/coevodagger/launch_phase2.sh" train_risk
   # 产物：$S/phase2/onpolicy_base（68 条 8/8 目标任务在策略成功轨迹）
   #       $S/phase2/risk/risk_best.pt（实测 val_bce=0.359, brier=0.0835, ece=0.051, auroc=0.730 / peak 0.800）
   ```

### Step 3 · Phase 3 多轮共进化闭环（Round `k = 1, 2, ...`，Sec. III-C / D / E）

每轮 `R=1` 自动从官方 `70k` 与空库 $\mathcal{M}_0$ 起步；`R>=2` 自动读取上一轮学生策略 `$S/round$((R-1))/runtime.txt` 与进化库 `$S/library_v$((R-1)).json`，并在 `perturbed` 套件切换 `pert_seed = R - 1`。

1. **双机 8-shard 并行可逆探索树 + 可逆交还采集**：
   ```bash
   # 在 4090a（shards 0–4，GPUs 1,2,3，VLM 自动拉起在 GPU 3）
   bash "$S/coevodagger/launch_phase3.sh" harvest_4090a "$R" --target-per-task 30

   # 同时在 4090b（shards 5–7，GPUs 0,1，VLM 自动拉起在 GPU 1）
   bash "$S/coevodagger/launch_phase3.sh" harvest_4090b "$R" --target-per-task 30
   ```
2. **对比式 Teacher 进化（$\mathcal{M}_{R-1} \to \mathcal{M}_R$）与累积纠错数据集构建（仅 `4090a`）**：
   ```bash
   bash "$S/coevodagger/launch_phase3.sh" evolve_teacher "$R"
   bash "$S/coevodagger/launch_phase3.sh" build_round "$R" --max-copies 2
   ```
3. **Retention-Aware 学生微调与 Modality-Specific WiSE-FT 融合（仅 `4090a`，GPUs `1,2,3`）**：
   - **严格原论文零保留设定（默认 `BASE_DATASET=$S/phase2/onpolicy_base`）**：
     ```bash
     # Round 1 用 600 步，Round 2 用 800 步（每次均从官方 70k 重启训练，遵循 Sec. III-E）
     STEPS=800
     bash "$S/coevodagger/launch_phase3.sh" train_round "$R" \
       --corr-lambda 0.40 --lora-r 16 --lora-alpha 32 \
       --max-steps "$STEPS" --save-steps 400 --learning-rate 2e-5 --global-batch-size 48

     bash "$S/coevodagger/launch_phase3.sh" prepare_wise "$R" \
       --tuned-ckpt "$S/round$R/train/checkpoint-$STEPS" \
       --lora-r 16 --lora-alpha 32 --alpha-vlm 0.80 --alpha-cond 0.50 --alpha-dit 0.30
     ```
   - **全量基座混合设定（`CoEvo-R2-FullBase`，推荐用于低基线人形任务）**：
     ```bash
     BASE_DATASET="$S/base" bash "$S/coevodagger/launch_phase3.sh" train_round "$R" \
       --corr-lambda 0.25 --lora-r 16 --lora-alpha 32 \
       --max-steps 1200 --save-steps 600 --learning-rate 2e-5 --global-batch-size 48

     bash "$S/coevodagger/launch_phase3.sh" prepare_wise "$R" \
       --tuned-ckpt "$S/round$R/train/checkpoint-1200" \
       --lora-r 16 --lora-alpha 32 --alpha-vlm 0.85 --alpha-cond 0.55 --alpha-dit 0.35
     ```
   - **可选 Null-Space Projection（NSP）消融**：
     ```bash
     CUDA_VISIBLE_DEVICES=1 "$PY" -m coevodagger.finetune_coevodagger \
       --mode compute_nsp --num-gpus 1 --base-dataset-path "$S/base" \
       --output-dir "$S/nsp" --nsp-basis-path "$S/nsp/basis.pt" --lora-r 16 --lora-alpha 32
     # 训练时追加 --nsp-basis-path "$S/nsp/basis.pt"
     ```
4. **双机 10-shard 360 集纯策略盲测与分片合并**：
   ```bash
   # 4090a（shards 0–5）与 4090b（shards 6–9）并行执行
   bash "$S/coevodagger/launch_phase3.sh" eval_4090a "$R"
   bash "$S/coevodagger/launch_phase3.sh" eval_4090b "$R"

   # 两机全部退出后在 4090a 合并 360 回合
   bash "$S/coevodagger/launch_phase3.sh" merge "$R"
   ```
5. **取回结果并生成配对统计报告（本机仓库根目录）**：
   ```bash
   scp "4090a:$S/round$R/eval/all_eval_results.jsonl" "coevodagger/results/round${R}_eval_360.jsonl"
   python3 coevodagger/report.py \
     --candidate "CoEvo-R$R=coevodagger/results/round${R}_eval_360.jsonl" \
     --out-json "coevodagger/results/round${R}_report.json" \
     --out-md "coevodagger/results/round${R}_report.md"
   ```

---

## 五、工程不变量与避坑清单

1. **预训练统计量逐字节锁定**：始终保持 `override_pretraining_statistics = False`，训练后与 WiSE 融合后均自动断言 `statistics.json` 与官方 `checkpoint-70000` 逐字节一致，避免相同 SONIC 令牌归一化语义漂移。
2. **二进制 `action_mask` 与独立 `segment_weight`**：`Gr00tN1d7ActionHead.forward` 将 `action_mask` 同时用于动作置零与损失计算，故控制器切换截断与非活跃维度屏蔽严格保持 `action_mask ∈ {0, 1}`，分段权重（`repair=2.0`, `handback=1.5`, `student=1.0`）通过独立 `segment_weight` 施加。
3. **进程内 Hook 与 `dataloader_num_workers=0`**：`finetune_coevodagger.py` 通过进程内 monkey-patch 加载自定义 Parquet 监督列（`coevodagger.controller_id` / `segment_weight` / `active_dim_mask`），须保持 `dataloader_num_workers=0`（三卡 4090D 实测稳定 `~1.0 it/s`）。
4. **BF16 DeepSpeed ZeRO-2 与 NCCL 防卡死**：`LoRALinear.forward` 对齐输入至权重 dtype（避免 float32 强转触发 BF16 报错）；三卡训练强制设置 `NCCL_COMM_BLOCKING=1` 与 `TORCH_NCCL_USE_COMM_NONBLOCKING=0`。
5. **快照深拷贝内存防爆**：`OfficialJudge.clone()` 对只读 `checker.ctx` 使用 `deepcopy` memo 共享引用，避免多分支树搜索产生百 GiB 级内存膨胀。
6. **高风险基线任务的接管与交还宽限**：`FailureMonitor.select_takeover_root` 采用相对可恢复性下降触发（`min_risk < risk_hi <= risk` 或 `risk - min_risk >= 0.15`）并回溯 80 ticks；`run_reversible_handback` 设 80-tick 宽限窗口与相对风险跃升门限，避免在初始风险偏高的任务上出现 `tick=0` 误触发或 0-tick 误回滚。

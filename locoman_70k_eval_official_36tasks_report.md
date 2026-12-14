# LocoMan 官方 `checkpoint-70000` 全量 36 任务零重叠官方测试集（`eval_official`）基线报告

## 1. 实验协议与总体结论

- **评测权重**：官方发布 `Zhutengjie/LocoMan` GR00T `checkpoint-70000`（纯策略闭环，`online Critic = OFF`，无任何测试期重试或外部干预）。
- **严格零重叠测试集（`split="eval_official"`）**：共完成 **1,080 回合**盲测（36 任务 × [20 个官方标准测试场景 `scene_00..19` + 10 个与 R0–R3 完全同种子的站姿扰动 OOD 测试场景 `scene_00..09`]），单次运行同时覆盖：
  1. **官方 20 场景标准基准（720 回合）**：`36 × 20`（`scene_00..19` 标准站位）；
  2. **R0–R3 严格同口径 720 回合切片**：`36 × (10 ID + 10 OOD)`（`scene_00..09` 标准站位 + 同参数扰动站位）。
- **双判分器独立锁存**：每回合同时运行官方判分器（`OfficialJudge`，记录完整成功与子阶段得分）与历史第五代判分器（`V5 Legacy`），双方各自独立锁存结果，互不提前截断。

### 核心总表（70k vs 历史 6.4k 基座 R0 / R3）

| 评测切片与策略 | 判分口径 | 总成功率 (720) | 标准站位 ID (360) | 扰动站位 OOD (360) | 子阶段平均完成度 | 摔倒率 |
|---|---|---:|---:|---:|---:|---:|
| **70k 纯策略（官方 20 场景标准集）** | **官方判分器** | **359/720 (49.86%)** | 359/720 (49.86%) | — | 54.86% | 0.00% |
| 70k 纯策略（官方 20 场景标准集） | V5 旧判分器 | 376/720 (52.22%) | 376/720 (52.22%) | — | — | 0.28% |
| **70k 纯策略（R0–R3 同口径切片）** | **官方判分器** | **310/720 (43.06%)** | **177/360 (49.17%)** | **133/360 (36.94%)** | 46.78% | 0.00% |
| **70k 纯策略（R0–R3 同口径切片）** | **V5 旧判分器** | **325/720 (45.14%)** | **190/360 (52.78%)** | **135/360 (37.50%)** | — | 0.00% |
| 历史 R0 基座（6.4k 步，同切片） | V5 旧判分器 | 132/720 (18.33%) | 67/360 (18.61%) | 65/360 (18.06%) | — | 0.28% |
| 历史 R3 Agent-RSI（同切片） | V5 旧判分器 | 173/720 (24.03%) | 101/360 (28.06%) | 72/360 (20.00%) | — | 0.00% |

- **任务覆盖度**：在全部 36 项任务中，70k 在 `eval_official`（30 回合/任务）上至少取得 1 次**官方完整成功**的任务有 **33/36 项**（在 20 场景标准集上为 **31/36 项**）；至少完成部分子阶段或旧判分成功的任务有 **34/36 项**。

## 2. 六大类别对比（R0–R3 同口径 720 回合 & 官方 20 场景标准集）

| 类别 (每类 6 项 / 120 回合) | 历史 R0 (旧判分) | 历史 R3 (旧判分) | 70k 同切片 (旧判分) | 70k 同切片 (**官方判分**) | 70k 官方 20 场景 (**官方判分**) | 70k 子阶段完成度 |
|---|---:|---:|---:|---:|---:|---:|
| `Lower-Body-Control` | 48.33% | 57.50% | **70.00%** | **67.50%** (ID 71.7% / OOD 63.3%) | **74.17%** | 74.17% |
| `Upper-Body-Manipulation` | 23.33% | 31.67% | **45.83%** | **43.33%** (ID 60.0% / OOD 26.7%) | **56.67%** | 59.17% |
| `Bimanual-Coordination` | 5.83% | 15.83% | **46.67%** | **48.33%** (ID 55.0% / OOD 41.7%) | **57.50%** | 59.58% |
| `Postural-Adaptation` | 6.67% | 11.67% | **46.67%** | **49.17%** (ID 55.0% / OOD 43.3%) | **57.50%** | 57.50% |
| `Whole-Body-Coordination` | 22.50% | 25.00% | **32.50%** | **26.67%** (ID 28.3% / OOD 25.0%) | **27.50%** | 34.58% |
| `Long-Horizon-Execution` | 3.33% | 2.50% | **29.17%** | **23.33%** (ID 25.0% / OOD 21.7%) | **25.83%** | 44.17% |

## 3. 协作 Agent 八项开发集（`train_raw`）vs 零重叠测试集（`eval_official`）核查

| 任务 | 协作 Agent `train_raw` 开发 (/20) | 协作 Agent `train_raw` 复核 (/6) | `eval_official` 同切片官方判分 (/20) | `eval_official` 20 场景标准官方判分 (/20) | `eval_official` 同切片旧判分 (/20) | 开发集 − 官方测试集差值 |
|---|---:|---:|---:|---:|---:|---:|
| `Lower-Body-Control/task6` | 20/20 (100.0%) | 6/6 (100.0%) | **20/20 (100.0%)** | 20/20 (100.0%) | 20/20 (100.0%) | +0.0 pp |
| `Upper-Body-Manipulation/task4` | 15/20 (75.0%) | 5/6 (83.3%) | **11/20 (55.0%)** | 15/20 (75.0%) | 13/20 (65.0%) | +20.0 pp |
| `Whole-Body-Coordination/task2` | 0/20 (0.0%) | 2/6 (33.3%) | **2/20 (10.0%)** | 2/20 (10.0%) | 13/20 (65.0%) | -10.0 pp |
| `Whole-Body-Coordination/task5` | 1/20 (5.0%) | 0/6 (0.0%) | **0/20 (0.0%)** | 0/20 (0.0%) | 0/20 (0.0%) | +5.0 pp |
| `Bimanual-Coordination/task4` | 17/20 (85.0%) | 5/6 (83.3%) | **14/20 (70.0%)** | 16/20 (80.0%) | 13/20 (65.0%) | +15.0 pp |
| `Bimanual-Coordination/task6` | 20/20 (100.0%) | 5/6 (83.3%) | **14/20 (70.0%)** | 18/20 (90.0%) | 14/20 (70.0%) | +30.0 pp |
| `Postural-Adaptation/task6` | 0/20 (0.0%) | 1/6 (16.7%) | **2/20 (10.0%)** | 4/20 (20.0%) | 2/20 (10.0%) | -10.0 pp |
| `Long-Horizon-Execution/task2` | 2/20 (10.0%) | 0/6 (0.0%) | **5/20 (25.0%)** | 5/20 (25.0%) | 5/20 (25.0%) | -15.0 pp |
| **八项合计** | **75/160 (46.88%)** | **24/48 (50.00%)** | **68/160 (42.50%)** | **80/160 (50.00%)** | **80/160 (50.00%)** | **+4.38 pp** |

## 4. 全量 36 任务逐项明细表

| 任务 | 指令摘要 | 历史 R0 -> R3 (旧判分) | 70k 同切片旧判分 (/20) | 70k 同切片**官方判分** (ID/10, OOD/10) | 70k 20场景标准**官方判分** (/20) | 子阶段均分 | 第二步 RSI 分层 |
|---|---|---:|---:|---:|---:|---:|---|
| `Lower-Body-Control/task1` | Push the door open. | 25% -> 55% | 15/20 (75%) | **15/20 (75%)** [10/10, 5/10] | **20/20 (100%)** | 1.00/1 | Tier-A 强锚点任务 (>=70%) |
| `Lower-Body-Control/task2` | Kick the object forward along the floor. | 35% -> 40% | 2/20 (10%) | **2/20 (10%)** [0/10, 2/10] | **0/20 (0%)** | 0.00/1 | Tier-B RSI 核心救活甜区 |
| `Lower-Body-Control/task3` | Kick the ball into the goal. | 35% -> 30% | 9/20 (45%) | **5/20 (25%)** [3/10, 2/10] | **11/20 (55%)** | 0.55/1 | Tier-B RSI 核心救活甜区 |
| `Lower-Body-Control/task4` | Push the door open. | 100% -> 100% | 20/20 (100%) | **20/20 (100%)** [10/10, 10/10] | **20/20 (100%)** | 1.00/1 | Tier-A 强锚点任务 (>=70%) |
| `Lower-Body-Control/task5` | Step over the obstacle. | 80% -> 95% | 18/20 (90%) | **19/20 (95%)** [10/10, 9/10] | **18/20 (90%)** | 0.90/1 | Tier-A 强锚点任务 (>=70%) |
| `Lower-Body-Control/task6` | Step on the pedal to open the trash bin lid. | 15% -> 25% | 20/20 (100%) | **20/20 (100%)** [10/10, 10/10] | **20/20 (100%)** | 1.00/1 | Tier-A 强锚点任务 (>=70%) |
| `Upper-Body-Manipulation/task1` | Open the microwave door, then close it. | 0% -> 20% | 2/20 (10%) | **2/20 (10%)** [2/10, 0/10] | **3/20 (15%)** | 0.35/2 | Tier-B RSI 核心救活甜区 |
| `Upper-Body-Manipulation/task2` | Close the laptop on the workbench. | 60% -> 60% | 6/20 (30%) | **5/20 (25%)** [5/10, 0/10] | **8/20 (40%)** | 0.40/1 | Tier-B RSI 核心救活甜区 |
| `Upper-Body-Manipulation/task3` | Open the top drawer. | 20% -> 50% | 17/20 (85%) | **17/20 (85%)** [10/10, 7/10] | **20/20 (100%)** | 1.00/1 | Tier-A 强锚点任务 (>=70%) |
| `Upper-Body-Manipulation/task4` | Pick up the object from the table, then put it in the box. | 20% -> 15% | 13/20 (65%) | **11/20 (55%)** [7/10, 4/10] | **15/20 (75%)** | 1.55/2 | Tier-B RSI 核心救活甜区 |
| `Upper-Body-Manipulation/task5` | Press the door handle down, then push the door open. | 35% -> 35% | 7/20 (35%) | **7/20 (35%)** [3/10, 4/10] | **5/20 (25%)** | 0.60/2 | Tier-B RSI 核心救活甜区 |
| `Upper-Body-Manipulation/task6` | Pick up the candle from the cabinet top, then put it in the trash bin. | 5% -> 10% | 10/20 (50%) | **10/20 (50%)** [9/10, 1/10] | **17/20 (85%)** | 1.80/2 | Tier-B RSI 核心救活甜区 |
| `Bimanual-Coordination/task1` | Pick up the box from the table, then put it on the hand truck. | 0% -> 0% | 8/20 (40%) | **8/20 (40%)** [4/10, 4/10] | **7/20 (35%)** | 0.35/1 | Tier-B RSI 核心救活甜区 |
| `Bimanual-Coordination/task2` | Lift the stool, then carry it. | 10% -> 5% | 4/20 (20%) | **0/20 (0%)** [0/10, 0/10] | **0/20 (0%)** | 0.15/2 | Tier-B RSI 核心救活甜区 |
| `Bimanual-Coordination/task3` | Move the box to the lower shelf. | 0% -> 0% | 8/20 (40%) | **12/20 (60%)** [7/10, 5/10] | **15/20 (75%)** | 0.75/1 | Tier-B RSI 核心救活甜区 |
| `Bimanual-Coordination/task4` | Pick up the box from the floor. | 10% -> 60% | 13/20 (65%) | **14/20 (70%)** [9/10, 5/10] | **16/20 (80%)** | 0.80/1 | Tier-A 强锚点任务 (>=70%) |
| `Bimanual-Coordination/task5` | Move the box from the cabinet top to the table. | 10% -> 5% | 9/20 (45%) | **10/20 (50%)** [4/10, 6/10] | **13/20 (65%)** | 0.65/1 | Tier-B RSI 核心救活甜区 |
| `Bimanual-Coordination/task6` | Pick up the box from the floor, then put it on the table. | 5% -> 25% | 14/20 (70%) | **14/20 (70%)** [9/10, 5/10] | **18/20 (90%)** | 1.90/2 | Tier-A 强锚点任务 (>=70%) |
| `Postural-Adaptation/task1` | Move the mug from the tabletop to the shelf below. | 10% -> 5% | 0/20 (0%) | **0/20 (0%)** [0/10, 0/10] | **5/20 (25%)** | 0.25/1 | Tier-B RSI 核心救活甜区 |
| `Postural-Adaptation/task2` | Move the can to the lower shelf. | 0% -> 0% | 13/20 (65%) | **15/20 (75%)** [8/10, 7/10] | **16/20 (80%)** | 0.80/1 | Tier-A 强锚点任务 (>=70%) |
| `Postural-Adaptation/task3` | Move the can to the upper shelf. | 0% -> 20% | 12/20 (60%) | **12/20 (60%)** [6/10, 6/10] | **9/20 (45%)** | 0.45/1 | Tier-B RSI 核心救活甜区 |
| `Postural-Adaptation/task4` | Pick up the basket from the floor. | 30% -> 40% | 20/20 (100%) | **20/20 (100%)** [10/10, 10/10] | **20/20 (100%)** | 1.00/1 | Tier-A 强锚点任务 (>=70%) |
| `Postural-Adaptation/task5` | Move the brush from the top shelf of the cart to the bottom shelf. | 0% -> 5% | 9/20 (45%) | **10/20 (50%)** [8/10, 2/10] | **15/20 (75%)** | 0.75/1 | Tier-B RSI 核心救活甜区 |
| `Postural-Adaptation/task6` | Pick up the watering can from the floor, then put it on the table. | 0% -> 0% | 2/20 (10%) | **2/20 (10%)** [1/10, 1/10] | **4/20 (20%)** | 0.40/2 | Tier-B RSI 核心救活甜区 |
| `Whole-Body-Coordination/task1` | Push the chair toward the desk. | 15% -> 25% | 6/20 (30%) | **10/20 (50%)** [6/10, 4/10] | **10/20 (50%)** | 0.50/1 | Tier-B RSI 核心救活甜区 |
| `Whole-Body-Coordination/task2` | Pick up the hourglass from the workbench, then put it in the bottom drawer. | 30% -> 20% | 13/20 (65%) | **2/20 (10%)** [1/10, 1/10] | **2/20 (10%)** | 1.05/2 | Tier-B RSI 核心救活甜区 |
| `Whole-Body-Coordination/task3` | Pick up the bottle from the cabinet, then put it in the trash bin. | 0% -> 0% | 0/20 (0%) | **0/20 (0%)** [0/10, 0/10] | **0/20 (0%)** | 0.00/1 | Tier-D 零进展硬瓶颈任务 |
| `Whole-Body-Coordination/task4` | Pick up the bottle from the table, then put it in the trash bin. | 0% -> 5% | 0/20 (0%) | **0/20 (0%)** [0/10, 0/10] | **1/20 (5%)** | 0.05/1 | Tier-C 弱信号/边缘可救任务 |
| `Whole-Body-Coordination/task5` | Pick up the yogurt bottle from the floor and stand up while holding it. | 0% -> 0% | 0/20 (0%) | **0/20 (0%)** [0/10, 0/10] | **0/20 (0%)** | 0.00/2 | Tier-D 零进展硬瓶颈任务 |
| `Whole-Body-Coordination/task6` | Push the cart into the garage. | 90% -> 100% | 20/20 (100%) | **20/20 (100%)** [10/10, 10/10] | **20/20 (100%)** | 1.00/1 | Tier-A 强锚点任务 (>=70%) |
| `Long-Horizon-Execution/task1` | Open the toilet lid, then put the plunger in the toilet. | 0% -> 0% | 2/20 (10%) | **1/20 (5%)** [0/10, 1/10] | **0/20 (0%)** | 0.75/2 | Tier-B RSI 核心救活甜区 |
| `Long-Horizon-Execution/task2` | Take the bottle out of the top drawer, then put it in the box, then move the box onto the table. | 0% -> 0% | 5/20 (25%) | **5/20 (25%)** [3/10, 2/10] | **5/20 (25%)** | 0.75/3 | Tier-B RSI 核心救活甜区 |
| `Long-Horizon-Execution/task3` | Put the soap dispenser in the cabinet under the sink. | 5% -> 5% | 10/20 (50%) | **4/20 (20%)** [1/10, 3/10] | **5/20 (25%)** | 1.05/2 | Tier-B RSI 核心救活甜区 |
| `Long-Horizon-Execution/task4` | Put the bottle from the cabinet top into the fridge, then close the fridge door. | 0% -> 0% | 3/20 (15%) | **2/20 (10%)** [2/10, 0/10] | **4/20 (20%)** | 0.50/2 | Tier-B RSI 核心救活甜区 |
| `Long-Horizon-Execution/task5` | Put the candle in the bowl, then put the mug in the upper left drawer of the dresser, then close the drawer. | 0% -> 5% | 3/20 (15%) | **4/20 (20%)** [2/10, 2/10] | **5/20 (25%)** | 1.35/3 | Tier-B RSI 核心救活甜区 |
| `Long-Horizon-Execution/task6` | Open the top drawer, then put the can inside. | 15% -> 5% | 12/20 (60%) | **12/20 (60%)** [7/10, 5/10] | **12/20 (60%)** | 1.60/2 | Tier-B RSI 核心救活甜区 |

## 5. 面向第二步（基于 70k 的 Agent-RSI 闭环微调）的 36 任务分层诊断

### Tier-A 强锚点任务 (>=70%)（共 10 项）
- `Lower-Body-Control/task1`：官方 20 场景 **100%**（子阶段 `1.00/1`），同切片官方 **75%** / 旧判分 **75%** — _Push the door open._
- `Lower-Body-Control/task4`：官方 20 场景 **100%**（子阶段 `1.00/1`），同切片官方 **100%** / 旧判分 **100%** — _Push the door open._
- `Lower-Body-Control/task5`：官方 20 场景 **90%**（子阶段 `0.90/1`），同切片官方 **95%** / 旧判分 **90%** — _Step over the obstacle._
- `Lower-Body-Control/task6`：官方 20 场景 **100%**（子阶段 `1.00/1`），同切片官方 **100%** / 旧判分 **100%** — _Step on the pedal to open the trash bin lid._
- `Upper-Body-Manipulation/task3`：官方 20 场景 **100%**（子阶段 `1.00/1`），同切片官方 **85%** / 旧判分 **85%** — _Open the top drawer._
- `Bimanual-Coordination/task4`：官方 20 场景 **80%**（子阶段 `0.80/1`），同切片官方 **70%** / 旧判分 **65%** — _Pick up the box from the floor._
- `Bimanual-Coordination/task6`：官方 20 场景 **90%**（子阶段 `1.90/2`），同切片官方 **70%** / 旧判分 **70%** — _Pick up the box from the floor, then put it on the table._
- `Postural-Adaptation/task2`：官方 20 场景 **80%**（子阶段 `0.80/1`），同切片官方 **75%** / 旧判分 **65%** — _Move the can to the lower shelf._
- `Postural-Adaptation/task4`：官方 20 场景 **100%**（子阶段 `1.00/1`），同切片官方 **100%** / 旧判分 **100%** — _Pick up the basket from the floor._
- `Whole-Body-Coordination/task6`：官方 20 场景 **100%**（子阶段 `1.00/1`），同切片官方 **100%** / 旧判分 **100%** — _Push the cart into the garage._

### Tier-B RSI 核心救活甜区（共 23 项）
- `Lower-Body-Control/task2`：官方 20 场景 **0%**（子阶段 `0.00/1`），同切片官方 **10%** / 旧判分 **10%** — _Kick the object forward along the floor._
- `Lower-Body-Control/task3`：官方 20 场景 **55%**（子阶段 `0.55/1`），同切片官方 **25%** / 旧判分 **45%** — _Kick the ball into the goal._
- `Upper-Body-Manipulation/task1`：官方 20 场景 **15%**（子阶段 `0.35/2`），同切片官方 **10%** / 旧判分 **10%** — _Open the microwave door, then close it._
- `Upper-Body-Manipulation/task2`：官方 20 场景 **40%**（子阶段 `0.40/1`），同切片官方 **25%** / 旧判分 **30%** — _Close the laptop on the workbench._
- `Upper-Body-Manipulation/task4`：官方 20 场景 **75%**（子阶段 `1.55/2`），同切片官方 **55%** / 旧判分 **65%** — _Pick up the object from the table, then put it in the box._
- `Upper-Body-Manipulation/task5`：官方 20 场景 **25%**（子阶段 `0.60/2`），同切片官方 **35%** / 旧判分 **35%** — _Press the door handle down, then push the door open._
- `Upper-Body-Manipulation/task6`：官方 20 场景 **85%**（子阶段 `1.80/2`），同切片官方 **50%** / 旧判分 **50%** — _Pick up the candle from the cabinet top, then put it in the trash bin._
- `Bimanual-Coordination/task1`：官方 20 场景 **35%**（子阶段 `0.35/1`），同切片官方 **40%** / 旧判分 **40%** — _Pick up the box from the table, then put it on the hand truck._
- `Bimanual-Coordination/task2`：官方 20 场景 **0%**（子阶段 `0.15/2`），同切片官方 **0%** / 旧判分 **20%** — _Lift the stool, then carry it._
- `Bimanual-Coordination/task3`：官方 20 场景 **75%**（子阶段 `0.75/1`），同切片官方 **60%** / 旧判分 **40%** — _Move the box to the lower shelf._
- `Bimanual-Coordination/task5`：官方 20 场景 **65%**（子阶段 `0.65/1`），同切片官方 **50%** / 旧判分 **45%** — _Move the box from the cabinet top to the table._
- `Postural-Adaptation/task1`：官方 20 场景 **25%**（子阶段 `0.25/1`），同切片官方 **0%** / 旧判分 **0%** — _Move the mug from the tabletop to the shelf below._
- `Postural-Adaptation/task3`：官方 20 场景 **45%**（子阶段 `0.45/1`），同切片官方 **60%** / 旧判分 **60%** — _Move the can to the upper shelf._
- `Postural-Adaptation/task5`：官方 20 场景 **75%**（子阶段 `0.75/1`），同切片官方 **50%** / 旧判分 **45%** — _Move the brush from the top shelf of the cart to the bottom shelf._
- `Postural-Adaptation/task6`：官方 20 场景 **20%**（子阶段 `0.40/2`），同切片官方 **10%** / 旧判分 **10%** — _Pick up the watering can from the floor, then put it on the table._
- `Whole-Body-Coordination/task1`：官方 20 场景 **50%**（子阶段 `0.50/1`），同切片官方 **50%** / 旧判分 **30%** — _Push the chair toward the desk._
- `Whole-Body-Coordination/task2`：官方 20 场景 **10%**（子阶段 `1.05/2`），同切片官方 **10%** / 旧判分 **65%** — _Pick up the hourglass from the workbench, then put it in the bottom drawer._
- `Long-Horizon-Execution/task1`：官方 20 场景 **0%**（子阶段 `0.75/2`），同切片官方 **5%** / 旧判分 **10%** — _Open the toilet lid, then put the plunger in the toilet._
- `Long-Horizon-Execution/task2`：官方 20 场景 **25%**（子阶段 `0.75/3`），同切片官方 **25%** / 旧判分 **25%** — _Take the bottle out of the top drawer, then put it in the box, then move the box onto the table._
- `Long-Horizon-Execution/task3`：官方 20 场景 **25%**（子阶段 `1.05/2`），同切片官方 **20%** / 旧判分 **50%** — _Put the soap dispenser in the cabinet under the sink._
- `Long-Horizon-Execution/task4`：官方 20 场景 **20%**（子阶段 `0.50/2`），同切片官方 **10%** / 旧判分 **15%** — _Put the bottle from the cabinet top into the fridge, then close the fridge door._
- `Long-Horizon-Execution/task5`：官方 20 场景 **25%**（子阶段 `1.35/3`），同切片官方 **20%** / 旧判分 **15%** — _Put the candle in the bowl, then put the mug in the upper left drawer of the dresser, then close the drawer._
- `Long-Horizon-Execution/task6`：官方 20 场景 **60%**（子阶段 `1.60/2`），同切片官方 **60%** / 旧判分 **60%** — _Open the top drawer, then put the can inside._

### Tier-C 弱信号/边缘可救任务（共 1 项）
- `Whole-Body-Coordination/task4`：官方 20 场景 **5%**（子阶段 `0.05/1`），同切片官方 **0%** / 旧判分 **0%** — _Pick up the bottle from the table, then put it in the trash bin._

### Tier-D 零进展硬瓶颈任务（共 2 项）
- `Whole-Body-Coordination/task3`：官方 20 场景 **0%**（子阶段 `0.00/1`），同切片官方 **0%** / 旧判分 **0%** — _Pick up the bottle from the cabinet, then put it in the trash bin._
- `Whole-Body-Coordination/task5`：官方 20 场景 **0%**（子阶段 `0.00/2`），同切片官方 **0%** / 旧判分 **0%** — _Pick up the yogurt bottle from the floor and stand up while holding it._

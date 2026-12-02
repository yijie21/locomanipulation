# selfmodel_simpledata_vastgpu_20261127：在 vastgpu 上照 4090 的配方，给 ScaleBFM 重采 SIMPLE 里的数据、重训自身模型 D

- **日期**：2026-11-27。在正式采集之前写好，单独提交。
- **为什么重做**：用户 11-27 定在 vastgpu 上跑"统一方案"（自身模型 D 加按点云判断的绕行，加按数据停稳标准提速，条目 `selfmodel_unified_20261127`，另行登记）。4090 那份 D（`selfmodel_simpledata_20261126`）和它的数据都在 4090 的共享盘上，vastgpu 连不过去，也拷不过来，所以在这里照原配方重采、重训。只做 ScaleBFM；SONIC 以后在远程机器上补（用户 11-27 同意）。
- **机器**：vastgpu。采集只用 CPU，每个进程一个线程，nice 10；整机进程总数 ≤ 15，按当时另一个会话占用的核数定进程数（开跑时写进"运行"）。训练用 1 号卡。
- **代码**：私有冻结副本 `outputs/selfmodel_simpledata_vastgpu_20261127/asrun/repo`，从 selfwm `199db2f3` 拷出：
  - `src/`、`scripts/` 是真拷贝，和 `git ls-files src scripts` 一一对应。另一个会话在工作区里未提交的 `perceive.py` 改动和未跟踪的 `selfcal.py` 没带进来，`perceive.py` 换成了提交版。每个文件的 md5 在 `asrun/CODE_MD5`（1601 个文件）。
  - `third_party`、`assets`、`configs` 是指向工作区的只读链接。
  - 场景 `outputs/scene/simple_g1_sonic` 拷自 `outputs/reachwm_20261030/scene/simple_g1_sonic`（`scene_locomani.xml` md5 `de84dc29…`）。和 4090 那份（`282a424b…`）逐行比只差 `meshdir` 一行（见 `docs/handoff/selfmodel-4090-20261123.md`）。`walk_mars` 拷自 `outputs/scene/walk_mars`。
  - LocoManiLab 的 G1 运动学模型：采集器的规划器和检查要读 `g1_backend/assets/g1_unified/robot_fk.xml`。vastgpu 上没装 LocoManiLab，11-27 从 `github.com/LocoManiLab/g1_backend` 按 LocoManiLab `306d62d` 钉住的子模块版本 `25d262a56a6f034e679c0f4bc6be63585233ad20`，只取 `assets/g1_unified`（31 MB，模型和网格，没有可执行文件），放在 `/workspace/third_party_downloads/g1_backend_25d262a`，用 `LML_G1_BACKEND` 指过去。
- **配方**：和 `selfmodel_simpledata_20261126` 完全相同，开关和种子不改：
  - data3 式 30 000 次重置（编号 50M+i，种子 81M+i），data3b 式 15 000 次重置（`--b`，60M+i / 83M+i）；
  - 起始扰动 0.007 rad；先走后伸的重置一半照 d3 规则，一半任务式（按 `crc32("taskwalk:<重置编号>")`）；
  - 停稳判据：骨盆和两只手在 0.5 s 窗口里都 < 2 cm/s，最多 3 s；
  - 训练：train3b 冻结版 `t3b_train.py`（c7ecf581）和 `t3b_mid.py`（6a39671c，用 simpledata 修订 2 的 `sd_mid.py`，k0 = 3），E3_ensemble，seed 0，frac 1.0 和 0.3，`REACHWM_GOAL_REF / APPROACH / QFIX / FDVEL = 1`，不开 X0_REF。
- **关联**：`selfmodel_simpledata_20261126`（原配方和它的结果：data3 falls 33 / lost 125 / unsettled 714 of 59 966；data3b falls 37 / lost 108 / unsettled 703 of 59 708；851 294 段；val 中位数 1.856 cm；frac 1.0 对 0.3 是 0.734）。

## 开跑前的冒烟（2026-11-27，`outputs/selfmodel_simpledata_vastgpu_20261127/smoke/`，不并进正式数据）

两个进程，每种 3 次重置（第 0、1 片，片数取得很大，只取开头几次）：

```
sc scalebfm shard 0: 3/3 resets, 6 segments, walked 1, falls 0, lost 0, unsettled 1/6, 18 s (6.1 s/reset)
scb scalebfm shard 0: 3/3 resets, 12 segments, walked 0, falls 0, lost 0, unsettled 0/12, 20 s (6.5 s/reset)
data3:  CHECK PASSED / SIMPLE CHECK PASSED
data3b: CHECK PASSED / SIMPLE CHECK PASSED
```

当时另一个会话的基准循环在跑，整机负载约 8–11。

## 假设

1. 同一份冻结代码、同样的种子，vastgpu 上采出的数据和 4090 的统计相当；两台机器如果逐位相同，摔倒、丢失、没停稳的计数会完全一样。
2. 照原配方训出的 D，SIMPLE val 误差和 4090 那份相当。

## 预测

**采集**
- data3：摔倒加丢失 0–1 %；没停稳 1–5 %；data3b：摔倒加丢失 0–1.5 %，没停稳 ≤ 3 %。
- 和 4090 的计数（上面"关联"）：逐个相同的可能性约一半（不同的 CPU 可能让浮点结果不同）；不相同时，各项比例相差不超过 0.5 个百分点。
- 任务式走法下，走完髋偏航扭转 ≤ 15° 的重置 ≥ 90 %。
- 段数：data3 6–7.5 万，data3b 6.5–8 万，合计连中间点约 80–90 万。
- 用时：冒烟是每次重置 6.1 s 和 6.5 s。进程多了会慢一些，按每次 6.5–8 s 算，12 个进程约 6–9 h，6 个进程约 12–17 h。

**模型**
- SIMPLE val 落点误差中位数 1.6–2.2 cm（4090 是 1.856）；frac 1.0 对 0.3 的误差比 0.65–0.85。

## 判据

| 结果 | 结论和下一步 |
|---|---|
| merge / check 有任何一项不过 | 停下查清，不训练 |
| 任务式走法扭转 ≤ 15° 的重置 < 80 % | 任务式走法没做对，查清再训练 |
| SIMPLE val ≤ 2.5 cm | 这个 D 用于 `selfmodel_unified_20261127`；在真实 SIMPLE 局上的范围检查和误差倍数在那个条目里做 |
| 2.5–3.5 cm | 照用，但在 unified 条目里先看真实局的误差倍数再定 |
| > 3.5 cm | 模型没学好，先查数据和训练 |
| 学习曲线 frac 1.0 对 0.3 仍降 10 % 以上 | 记下，这次不加采（时间），unified 的结论注明 |

**不做的**：原条目的评估 2（xfer 的 400 次重置记录在 4090 上）。评估 3、4（真实 SIMPLE 局）并进 unified 条目，用那边重跑的 A 局做。

## 运行

## 预测修订

**修订 1（2026-11-27 08:35 UTC，北京时间 16:35，正式采集进行中，还没训练）：加三项离线诊断，只用于回答用户的问题，不改 D、不改判据。**
- 用户 11-27 问"模型有没有完全学到这些数据，模型侧还有没有改进的可能"，要求 D 训完先做三个离线诊断。
- 训练多两个模型：frac 0.6 和 0.1（seed 0，按重置嵌套，同一配方），只作学习曲线的点。登记的 D 仍是 frac 1.0；0.3 照原计划。
- 诊断脚本 `sdv_diag.py`（调用 sd_eval.py 的统计）：
  1. D 在自己的训练重置上（最多抽 6000 次重置）和留出的 val、test_iid 上的误差，旁边是不用模型（直接执行）的误差；
  2. 按伸手种类分开（data3 原地第一下、先走后伸的两种走法、连续伸手；data3b 进入、预抓取、相对）；
  3. frac 0.1 / 0.3 / 0.6 / 1.0 的学习曲线，过四个中位数拟合 e = c·N^(−α)，外推数据翻倍的误差。
- 预测：训练重置上的误差比 val 低，val / train 在 1.1–1.6（D 的训练损失没有降到 0，没有背下数据）；α 在 0.15–0.35（4090 两个点算出约 0.26）；数据翻倍外推 1.4–1.7 cm。按伸手种类，先走后伸的误差高于原地，进入段（8 cm 慢伸）最低。
- 这些诊断的结果不作为 D 能不能用的判据，判据照原表。
- 流程已在冒烟数据上空跑（200 步），中间点核对、划分检查、训练、sd_eval、sdv_diag 都通过，数字无意义。

## 结果（贴原始输出，不转述）

### 采集（finish，2026-11-27 13:45 UTC）
```
2026-11-27T13:44:05Z data3: 2 of 2 checks passed
2026-11-27T13:45:45Z data3b: 2 of 2 checks passed
2026-11-27T13:45:45Z finished

30000 resets (9927 walked first, 9927 drew a walk); wall 4.9 s/reset median, 5.4 mean
  in place  : 20073 resets, fell 0.1 %, lost 0.3 % (during the walk 0.0 %), fell+lost 0.4 %, wall 4.5 s/reset
  walk first: 9927 resets, fell 0.1 %, lost 0.6 % (during the walk 0.0 %), fell+lost 0.7 %, wall 7.1 s/reset
  reaches right: 24148 tried, unsettled (skipped) 1.2 %, wait before the command median 1.06 s
  reaches left : 23968 tried, unsettled (skipped) 1.2 %, wait before the command median 1.06 s
  reaches both : 11849 tried, unsettled (skipped) 1.2 %, wait before the command median 1.06 s
  reaches all  : 59965 tried, unsettled (skipped) 1.2 %, wait before the command median 1.06 s
  data: 47533 segments (81 fell/lost); settled_end 97.9 %
  data_both: 23410 segments (146 fell/lost); settled_end 94.5 %
15000 resets (4960 walked first); wall 6.4 s/reset median, 6.8 mean; rel targets that fell back to a table draw 23
  all       : 15000 resets, fell 0.2 %, lost 0.7 %, fell+lost 0.9 %
  in place  : 10040 resets, fell 0.3 %, lost 0.6 %, fell+lost 0.9 %
  walk first: 4960 resets, fell 0.1 %, lost 0.8 %, fell+lost 1.0 %
  slots 60000: {'done': 59006, 'unsettled': 710, 'pair skipped': 111, 'not reached': 173}; skipped (the wait before it ran out) 1.2 % of 59716 waited for
  per reach (commanded, with a label or a fall):
    pre   : 13632 reaches, fell+lost during it 0.3 %, not settled 3 s after the reference ended 2.2 %
    entry : 13287 reaches, fell+lost during it 0.2 %, not settled 3 s after the reference ended 1.4 %
    rel   : 27069 reaches, fell+lost during it 0.2 %, not settled 3 s after the reference ended 1.0 %
    detour:  5017 reaches, fell+lost during it 0.2 %, not settled 3 s after the reference ended 2.0 %
  data (one hand, no detour): 43344 segments, kept (not fell, settled) 42757
```

### 主评估（sd_eval，eval1.txt）
```
SIMPLE val (data3 val, all, kept): D 1.847 cm [1.749, 1.948] (n 3247, 2375 resets); learning curve D / D_f0.3 0.709 (0.6814324110913973, 0.7380212146294808); test_iid: D 1.5754926204681396, curve 0.6823152581588574
```

### 三项离线诊断（sdv_diag，diag.txt；按伸手种类只列 val 的位置误差中位数）
```
data3: D on its training resets 0.370 cm, on val 1.847 cm, val / train 4.99; no model (direct) 8.006 cm on val
data3b: D on its training resets 0.440 cm, on val 1.765 cm, val / train 4.01; no model (direct) 5.975 cm on val
learning curve val: frac 0.1: 3.380 cm, frac 0.3: 2.604 cm, frac 0.6: 2.094 cm, frac 1.0: 1.847 cm; e ~ N^-0.266, twice the data -> 1.538 cm (extrapolated)
learning curve test_iid: frac 0.1: 3.035 cm, frac 0.3: 2.309 cm, frac 0.6: 1.818 cm, frac 1.0: 1.575 cm; e ~ N^-0.288, twice the data -> 1.299 cm (extrapolated)
```
```
== data3 val: 3247 kept segments from 2375 resets ||   all | all: all  n 3247 (2375 resets) ||     position cm, median: direct 8.01 [7.80, 8.23] | D 1.85 [1.75, 1.95] | D_f0.6 2.09 [1.99, 2.23] | D_f0.3 2.60 [2.50, 2.69] | D_f0.1 3.38 [3.25, 3.49]
== data3 val: 3247 kept segments from 2375 resets ||   first | all: all  n 1665 (1665 resets) ||     position cm, median: direct 7.10 [6.91, 7.41] | D 1.10 [1.03, 1.16] | D_f0.6 1.27 [1.20, 1.35] | D_f0.3 1.67 [1.58, 1.78] | D_f0.1 2.29 [2.19, 2.40]
== data3 val: 3247 kept segments from 2375 resets ||   first | start: in place  n 1125 (1125 resets) ||     position cm, median: direct 6.52 [6.20, 6.94] | D 0.80 [0.77, 0.86] | D_f0.6 0.94 [0.90, 1.00] | D_f0.3 1.24 [1.18, 1.30] | D_f0.1 1.86 [1.75, 1.95]
== data3 val: 3247 kept segments from 2375 resets ||   first | start: walk first, d3 walk  n 540 (540 resets) ||     position cm, median: direct 8.20 [7.75, 8.92] | D 1.94 [1.78, 2.13] | D_f0.6 2.23 [1.97, 2.45] | D_f0.3 2.82 [2.55, 3.08] | D_f0.1 3.41 [3.25, 3.71]
== data3 val: 3247 kept segments from 2375 resets ||   chained | all: all  n 1582 (1582 resets) ||     position cm, median: direct 9.34 [8.96, 9.62] | D 3.11 [2.95, 3.24] | D_f0.6 3.36 [3.22, 3.49] | D_f0.3 3.81 [3.62, 4.06] | D_f0.1 4.76 [4.55, 4.96]
== data3b val: 2923 kept segments from 1294 resets ||   all | all: all  n 2923 (1294 resets) ||     position cm, median: direct 5.98 [5.75, 6.19] | D 1.77 [1.70, 1.86] | D_f0.6 2.02 [1.91, 2.11] | D_f0.3 2.39 [2.27, 2.49] | D_f0.1 3.05 [2.93, 3.18]
== data3b val: 2923 kept segments from 1294 resets ||   all | kind: entry  n 730 (675 resets) ||     position cm, median: direct 6.85 [6.58, 7.34] | D 1.85 [1.70, 1.97] | D_f0.6 2.14 [1.97, 2.34] | D_f0.3 2.36 [2.18, 2.59] | D_f0.1 3.25 [3.03, 3.49]
== data3b val: 2923 kept segments from 1294 resets ||   all | kind: pre-grasp  n 720 (664 resets) ||     position cm, median: direct 6.76 [6.46, 7.10] | D 1.85 [1.72, 2.03] | D_f0.6 2.13 [1.96, 2.33] | D_f0.3 2.49 [2.28, 2.69] | D_f0.1 3.23 [2.97, 3.57]
== data3b val: 2923 kept segments from 1294 resets ||   all | kind: relative  n 1473 (956 resets) ||     position cm, median: direct 5.17 [4.87, 5.41] | D 1.71 [1.63, 1.82] | D_f0.6 1.91 [1.81, 2.03] | D_f0.3 2.33 [2.20, 2.48] | D_f0.1 2.92 [2.79, 3.05]
== data3b val: 2923 kept segments from 1294 resets ||   first | all: all  n 564 (564 resets) ||     position cm, median: direct 4.74 [4.31, 5.20] | D 0.83 [0.75, 0.95] | D_f0.6 0.92 [0.87, 1.01] | D_f0.3 1.23 [1.13, 1.36] | D_f0.1 1.79 [1.58, 1.98]
== data3b val: 2923 kept segments from 1294 resets ||   first | kind: pre-grasp  n 233 (233 resets) ||     position cm, median: direct 6.57 [5.61, 7.09] | D 1.06 [0.92, 1.33] | D_f0.6 1.11 [0.96, 1.40] | D_f0.3 1.50 [1.30, 1.75] | D_f0.1 2.16 [1.86, 2.65]
== data3b val: 2923 kept segments from 1294 resets ||   first | kind: relative  n 331 (331 resets) ||     position cm, median: direct 3.78 [3.42, 4.28] | D 0.73 [0.65, 0.80] | D_f0.6 0.84 [0.76, 0.92] | D_f0.3 1.12 [0.99, 1.27] | D_f0.1 1.49 [1.36, 1.80]
== data3b val: 2923 kept segments from 1294 resets ||   chained | all: all  n 2359 (1242 resets) ||     position cm, median: direct 6.29 [6.03, 6.57] | D 2.03 [1.94, 2.13] | D_f0.6 2.31 [2.20, 2.43] | D_f0.3 2.65 [2.54, 2.78] | D_f0.1 3.37 [3.23, 3.51]
== data3b val: 2923 kept segments from 1294 resets ||   chained | kind: entry  n 730 (675 resets) ||     position cm, median: direct 6.85 [6.57, 7.39] | D 1.85 [1.70, 1.96] | D_f0.6 2.14 [1.97, 2.34] | D_f0.3 2.36 [2.17, 2.58] | D_f0.1 3.25 [3.03, 3.48]
== data3b val: 2923 kept segments from 1294 resets ||   chained | kind: pre-grasp  n 487 (487 resets) ||     position cm, median: direct 6.83 [6.52, 7.43] | D 2.21 [2.08, 2.37] | D_f0.6 2.51 [2.38, 2.76] | D_f0.3 2.99 [2.76, 3.29] | D_f0.1 3.79 [3.42, 4.09]
== data3b val: 2923 kept segments from 1294 resets ||   chained | kind: relative  n 1142 (844 resets) ||     position cm, median: direct 5.53 [5.29, 5.80] | D 2.05 [1.93, 2.16] | D_f0.6 2.27 [2.15, 2.45] | D_f0.3 2.67 [2.57, 2.81] | D_f0.1 3.33 [3.18, 3.46]
```

## 意外

- **val / train 是 5.0（data3）和 4.0（data3b），预测 1.1–1.6，不符。** D 在自己的训练重置上中位数 0.37 / 0.44 cm，几乎背下了训练数据；留出的 val 是 1.85 / 1.77 cm。容量不是瓶颈，差距在泛化上。
- **按伸手种类：进入段（data3b entry）不是最低，预测不符。** val 上 entry 1.85、pre-grasp 1.85、relative 1.71 cm，三者相当。先走后伸高于原地（1.94 对 0.80 cm），符合预测。误差最大的是连续伸手里后面那几下（data3 chained 3.11 cm，原地第一下的约 4 倍）。

## 结论与下一步

- 主判据：SIMPLE val 1.847 cm [1.749, 1.948]（4090 是 1.856），≤ 2.5 cm，**这个 D 用于 `selfmodel_unified_20261127`**。frac 1.0 对 0.3 是 0.709 [0.681, 0.738]，仍降 29 %（> 10 %），按判据记下、这次不加采。
- 学习曲线：α 0.266（预测 0.15–0.35），数据翻倍外推 val 1.54 cm（预测 1.4–1.7），符合。
- 回答用户的问题：训练数据已经"背下"（训练重置 0.37 cm），留出数据 1.85 cm，差 5 倍；曲线还很陡。所以模型侧有改进空间，在泛化，不在容量：加数据（翻倍约 −17 %），或正则化 / 早停，或给连续伸手更多起始状态的信息（它们的误差是原地第一下的 4 倍）。这些都没做，是候选。

## 独立复核

- 待做（主判据的数字直接来自 eval1.txt；诊断不作判据）。

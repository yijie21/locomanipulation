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

## 意外

## 结论与下一步

## 独立复核

# selfmodel_unified_f3s_test_20261130：unified 第三轮——F3S 节奏在四个任务的测试局上，直接发命令对自身模型修正

> 预注册（2026-11-30 写，测试局运行之前提交）。前两轮：selfmodel_unified_20261127（F2，结果在该条目）、selfmodel_unified_f1_20261128（F1，现行主表）。节奏在开发局上的选择：selfmodel_unified_f3_20261130、selfmodel_unified_f3s_20261130。

- 日期：2026-11-30
- 机器 / GPU：vastgpu，GPU 1，8 路
- 代码：工作区改动冻结到 `outputs/selfmodel_unified_f3s_test_20261130/asrun/repo`（scripts/、src/ 的副本，assets、configs、outputs、third_party 为链接），`asrun/CODE_MD5` 1683 个文件，md5 fb1c44d9…；每一步运行前核对。simple_bench.py md5 ea3d3f72…（F3S 开发局那次用的同一份）。底座 git 404e1d1e 加未提交改动。
- 配置：`scripts/experiments/selfmodel_unified_f3_20261130/f3s_test.sh`（冻结副本里的 md5 ae16a2bd…），评估 `f3s_test_eval.py`（bf28a357…）
- 关联：上面四个条目；记忆 bendpick-official-limit-is-timing

## 为什么有第三轮，以及它是第几次看测试局

- 现行主表（第二轮，F1）：官方时限 UF1 90 对 AF1 73；BendPick 官方 AF1 = UF1 = 0，因为两次伸手之间照搬数据的等待太长，BendPick 的官方时限只有 8 s。
- 用户 11-30 看了视频后问能否去掉停顿。开发局上（BendPick 没用过的 20 局）：F3 不等停稳，自身模型组 8 s 内 0 → 18 / 20，成败逐局不变，但下蹲局 D 伸进抓取位的误差变差（配对中位数 +0.33 cm）；F3S（两段之间固定停 0.2 s）手速降六成，下蹲局配对 +0.27 cm（中位数，没过 +0.2 的开发判据）/ +0.15 cm（均值）。两次复核都判"证据不足"，用户 11-30 同意用 F3S 上测试局。
- **这是第三次看同一批测试局**（第一轮 F2，第二轮 F1）。F3S 的合手和抬起设置就是第一轮 F2 的，F2 在测试局上的结果（XMoveBendPick 的 AF 少 2 局）在选 F3S 之前已经知道。三轮都报告，并排列出，写明顺序；第三轮不替换前两轮。

## 做法

- 同一批测试局：四个任务（XMovePick、XMoveBendPick、BendPick、TabletopGrasp）各 30 局，同一个模型 D，ScaleBFM，感知列（RGB-D）。
- 组（同一次运行、同一份冻结代码）：
  - AF1、UF1：现行节奏 F1（`--settle-v 0.02`）。必须和 11-28 的 AF1、UF1 逐局相同（成败、成功时刻、每段落点），用来核对这份冻结副本。
  - **AF3S、UF3S**：F3S = F1 + `--close-s 0.3 --close-hold-s 0.2 --lift-speed 0.2 --pre-s 0 --short-hold pregrasp=0.2`。
  - U 组的规则和前两轮一样：R_D（模型 D）、`--record-ref`、第一轮 run 的路线（P/U/via：TabletopGrasp 判挡的局走 cuRobo 路线，`--joint`），其余直伸。
- 运行：`NUMPY_MADVISE_HUGEPAGE=0 bash outputs/selfmodel_unified_f3s_test_20261130/asrun/repo/scripts/experiments/selfmodel_unified_f3_20261130/f3s_test.sh all`。
- 评估：`python3 scripts/experiments/selfmodel_unified_f3_20261130/f3s_test_eval.py outputs/selfmodel_unified_f3s_test_20261130/run outputs/selfmodel_unified_20261127/run`（统计和前两轮相同：布局 = 任务 × 序号、三档合并，40 个布局，符号检验；按局 McNemar；4000 次布局重采样区间，seed 0）。
- 下蹲局：pz > 0 的局（测试局里 XMoveBendPick 15 局、BendPick 22 局）。

## 假设

去掉段与段之间照搬数据的等待（伸手前 0.3 s、两段之间改为固定 0.2 s），自身模型组在官方时限下能拿到 BendPick，从而在四个任务合计上明显胜过同样提速的直接发命令；提速不明显损害 D 在下蹲局的准度，也不让任何一组在任何任务上少抓起 1 局以上。

## 预测（启动前写，首次启动后锁定）

每格 45 s / 官方，30 局：

| 组 | XMovePick | XMoveBendPick | BendPick | TabletopGrasp | 合计 |
|---|---|---|---|---|---|
| AF1、UF1 | 与 11-28 逐局相同：AF1 28/28、27/27、10/0、18/18（83/73）；UF1 30/30、30/30、30/0、30/30（120/90） | | | | |
| AF3S | 27–29 / 27–29 | 24–28 / 24–28 | 9–11 / 9–11 | 17–19 / 17–19 | 77–87 / 77–87 |
| UF3S | 29–30 / 29–30 | 28–30 / 28–30 | 27–30 / 22–30 | 28–30 / 27–30 | 114–120 / 106–120 |

- 主比较 UF3S − AF3S 官方：+22 到 +40；布局符号检验 p < 0.01。
- BendPick 的 UF3S 成功时刻中位数 7.0–7.7 s；最慢一局 7.6–8.4 s。
- 下蹲局 D 伸进抓取位误差，配对 UF3S − UF1：均值 +0.05 到 +0.35 cm，中位数 +0.05 到 +0.40 cm。
- AF3S 在 XMoveBendPick 可能比 AF1 少 2 局（F2 的快合手在那里碰过桌面），判据 3 有可能因此不成立。
- 理由：F2 在测试局上 UF 99、AF 81（BendPick UF 9、AF 10）；F3S 比 F2 每局再少约 0.6–0.8 s（两次 0.3 s 和第一段停稳换成 0.2 s），F2 下 BendPick 下蹲局 8.57 s，减去后约 7.8 s 左右；开发局 F3S 每局成败和 F1 相同。

## 判据（运行前写定；`f3s_test_eval.py` 第 7 节逐条打印）

1. 主判据 C1：官方时限，四个任务合计，UF3S − AF3S ≥ +8，并且布局符号检验 p < 0.05。
2. 准度 C2：下蹲局 D 伸进抓取位误差，配对 UF3S − UF1 的均值和中位数都 ≤ +0.5 cm。
3. 不倒退 C3：每个任务 45 s 成功，UF3S 不比 UF1 少 1 局以上，AF3S 不比 AF1 少 1 局以上（提速不许让任何一组变差，包括对照组）。
4. 一致性 C4：AF1、UF1 和 11-28 的行逐局相同；不成立 → 先查清楚，这次任何数都不报。

结果对应的下一步：
- C1–C4 都成立：主表的节奏换成 F3S（UF3S 对 AF3S），F1 那行并排保留，写明是第三次看测试局、F3S 的选择过程。
- C4 成立，C1 不成立：F3S 下统一方案在官方时限下没证明胜过直接发命令；主表维持 F1。
- C4 成立，C1 成立但 C2 或 C3 不成立：不换主表；F3S 的数作为描述报告，写清楚是准度（C2）还是哪个任务哪一组倒退（C3）。
- 无论结果如何，都报给用户；主表换不换以这四条为准，不另挑。

## 预测修订

## 结果（贴原始输出，不转述）

## 意外

## 结论与下一步

## 独立复核

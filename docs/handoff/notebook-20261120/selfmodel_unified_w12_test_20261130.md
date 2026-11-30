# selfmodel_unified_w12_test_20261130：unified 第四轮——W12 节奏在四个任务的测试局上，直接发命令对自身模型修正

> 预注册（2026-11-30 写，测试局运行之前提交）。前几轮：selfmodel_unified_20261127（F2）、_f1_20261128（F1，现行主表）、_f3s_test_20261130（F3S，主表不换）。W12 的来历：_abl_20261130（逐项拆开）、_fastsettle_20261130（开发局选出 W12）。

- 日期：2026-11-30
- 机器 / GPU：vastgpu，GPU 1，8 路
- 代码：工作区改动冻结到 `outputs/selfmodel_unified_w12_test_20261130/asrun/repo`（scripts/、src/ 副本，assets、configs、outputs、third_party 为链接），`asrun/CODE_MD5` 1689 个文件，md5 548e4d18…；每一步运行前核对。simple_bench.py md5 d9aa28db…、uni_settle.py 93f09502…（开发局 fastsettle 那次用的同一份）。底座 git 153a0a13 加未提交改动。
- 配置：`scripts/experiments/selfmodel_unified_f3_20261130/w12_test.sh`（冻结副本里 md5 914eabd4…），评估 `w12_test_eval.py`（a99bd874…）
- 关联：上面各条目及其复核；记忆 bendpick-official-limit-is-timing

## 为什么有第四轮，以及它是第几次看测试局

- F3S 测试局：自身模型组官方时限 120 / 120，但直接发命令一组少抓起 21 局（TabletopGrasp 18 → 1：固定 0.2 s 截断了还在走的手；XMoveBendPick 27 → 23：合手阶段碰桌，原因没拆开），C3 不成立，主表维持 F1（90 对 73）。
- 开发局逐项拆开：只有"两段之间固定停 0.2 s"伤到直接发命令；合手、抬起、伸手前不停都没有标记。开发局 fastsettle：保留停稳、把观察窗从 0.5 s 缩到 0.24 s（W12），BendPick 下蹲局 7 / 7 进 8 s（最慢 7.82 s），两组 45 s 成败和 F1 逐局相同，TabletopGrasp 直接发命令仍等手走完（1.85 s）。复核支持用 W12 上测试局。用户 11-30："按推荐来，上测试局"。
- **这是第四次看同一批测试局**（F2、F1、F3S、W12）。W12 里的合手和抬起设置就是 F2 的，F2 和 F3S 在测试局上的结果在设计 W12 之前都已知道。四轮都报告，并排列出，写明顺序；第四轮不替换前几轮。

## 做法

- 同一批测试局：四个任务（XMovePick、XMoveBendPick、BendPick、TabletopGrasp）各 30 局，同一个模型 D，ScaleBFM，感知列（RGB-D）。
- 组（同一次运行、同一份冻结代码）：
  - AF1、UF1：F1（`--settle-v 0.02`），必须和 11-28 的 AF1、UF1 逐局相同。
  - **AW12、UW12**：W12 = F1 + `--close-s 0.3 --close-hold-s 0.2 --lift-speed 0.2 --pre-s 0 --settle-win-steps 12`。
  - U 组规则和前几轮一样：R_D（模型 D）、`--record-ref`、第一轮 run 的路线（TabletopGrasp 判挡局走关节路线，`--joint`），其余直伸。
- 运行：`NUMPY_MADVISE_HUGEPAGE=0 bash outputs/selfmodel_unified_w12_test_20261130/asrun/repo/scripts/experiments/selfmodel_unified_f3_20261130/w12_test.sh all`。
- 评估：`python3 scripts/experiments/selfmodel_unified_f3_20261130/w12_test_eval.py outputs/selfmodel_unified_w12_test_20261130/run outputs/selfmodel_unified_20261127/run`（统计同前几轮：40 个布局的符号检验、按局 McNemar、4000 次布局重采样区间，seed 0）。

## 假设

保留"等手走完"、只缩短停住以后的观察窗，再加上合手、抬起、伸手前不停，自身模型组在官方时限下能拿到 BendPick，从而在四个任务合计上明显胜过同样提速的直接发命令；提速不让任何一组在任何任务上少抓起 1 局以上，也不明显损害 D 在下蹲局的准度。

## 预测（启动前写，首次启动后锁定）

每格 45 s / 官方，30 局：

| 组 | XMovePick | XMoveBendPick | BendPick | TabletopGrasp | 合计 |
|---|---|---|---|---|---|
| AF1、UF1 | 与 11-28 逐局相同：AF1 83 / 73，UF1 120 / 90 | | | | |
| AW12 | 27–29 / 27–29 | 23–28 / 23–28 | 9–11 / 9–11 | 16–19 / 16–19 | 75–87 / 75–87 |
| UW12 | 29–30 / 29–30 | 28–30 / 28–30 | 29–30 / 26–30 | 28–30 / 28–30 | 116–120 / 112–120 |

- 主比较 UW12 − AW12 官方：+25 到 +40，布局符号检验 p < 0.01。
- BendPick UW12 成功时刻中位数 6.9–7.4 s，最慢 7.5–8.3 s。两种估计：按测试局 F1 下蹲局最慢 10.20 s 减开发局最少省时 2.40 s，最慢约 7.8 s、全进；复核按开发局 W12 的散布估计至少一局超 8 s 的概率 40–60 %。
- 下蹲局 D 伸进抓取位误差，配对 UW12 − UF1：均值和中位数都在 −0.05 到 +0.15 cm。
- TabletopGrasp：AW12 不会像 F3S 那样崩（16–19）。
- C3 最可能出问题的地方：XMoveBendPick 的 AW12（F2 少 2 局、F3S 少 4 局，都在合手阶段碰桌；W12 含同样的合手设置），我估计 C3 不成立的概率约 40 %。

## 判据（运行前写定；`w12_test_eval.py` 第 7 节逐条打印，同 F3S 测试局）

1. C1：官方时限，四个任务合计，UW12 − AW12 ≥ +8，并且布局符号检验 p < 0.05。
2. C2：下蹲局 D 伸进抓取位误差，配对 UW12 − UF1 的均值和中位数都 ≤ +0.5 cm。
3. C3：每个任务 45 s 成功，UW12 不比 UF1 少 1 局以上，AW12 不比 AF1 少 1 局以上。
4. C4：AF1、UF1 和 11-28 的行逐局相同；不成立 → 先查清楚，任何数都不报。

结果对应的下一步：
- C1–C4 都成立：主表的节奏换成 W12（UW12 对 AW12），F1 那行并排保留，写明是第四次看测试局、W12 的来历（看过 F2、F3S 测试局之后在开发局上选的）。
- C4 成立、C1 不成立：W12 下没证明；主表维持 F1。
- C4 成立、C1 成立但 C2 或 C3 不成立：不换主表；W12 的数作为描述报告，写清楚卡在哪。
- 无论结果如何都报给用户；主表换不换以这四条为准，不另挑。

## 预测修订

## 结果（贴原始输出，不转述）

## 意外

## 结论与下一步

## 独立复核

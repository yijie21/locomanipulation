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

- 2026-11-30 14:12:18–14:20:46 UTC，vastgpu GPU 1，8 路，冻结副本每步核对通过；160 个任务全部 exit 0，四组各 120 行。`outputs/selfmodel_unified_w12_test_20261130/run/`（run.log、rows/、logs/、corr_UF1、corr_UW12、eval.txt）。
- `python3 scripts/experiments/selfmodel_unified_f3_20261130/w12_test_eval.py outputs/selfmodel_unified_w12_test_20261130/run outputs/selfmodel_unified_20261127/run`：

```
== 1. consistency (this copy's F1 rows against 2026-11-28's)
  AF1: 120 rows, 0 differ []
  UF1: 120 rows, 0 differ []
== 2. success per task (45 s / official)
  XMovePick     : AF1 28 / 28, UF1 30 / 30, AW12 28 / 28, UW12 30 / 30
  XMoveBendPick : AF1 27 / 27, UF1 30 / 30, AW12 24 / 24, UW12 30 / 30
  BendPick      : AF1 10 / 0, UF1 30 / 0, AW12 10 / 10, UW12 30 / 30
  TabletopGrasp : AF1 18 / 18, UF1 30 / 30, AW12 18 / 18, UW12 30 / 30
  all four      : AF1 83 / 73, UF1 120 / 90, AW12 80 / 80, UW12 120 / 120
== 3. paired comparisons
  MAIN UW12 vs AW12    45 s     all four: 120 / 120 vs 80 / 120 (+33.3 pp [+20.8, +46.7] by layout); layouts + 17 / - 0 of 40, sign test p 1.526e-05; episodes + 40 / - 0, McNemar p 1.819e-12
                       45 s     XMovePick: 30 / 30 vs 28 / 30 (+6.7 pp [+0.0, +20.0] by layout); layouts + 1 / - 0 of 10, sign test p 1; episodes + 2 / - 0, McNemar p 0.5
                       45 s     XMoveBendPick: 30 / 30 vs 24 / 30 (+20.0 pp [+6.7, +36.7] by layout); layouts + 4 / - 0 of 10, sign test p 0.125; episodes + 6 / - 0, McNemar p 0.03125
                       45 s     BendPick: 30 / 30 vs 10 / 30 (+66.7 pp [+40.0, +90.0] by layout); layouts + 8 / - 0 of 10, sign test p 0.007812; episodes + 20 / - 0, McNemar p 1.907e-06
                       45 s     TabletopGrasp: 30 / 30 vs 18 / 30 (+40.0 pp [+10.0, +70.0] by layout); layouts + 4 / - 0 of 10, sign test p 0.125; episodes + 12 / - 0, McNemar p 0.0004883
  UW12 vs UF1          45 s     all four: 120 / 120 vs 120 / 120 (+0.0 pp [+0.0, +0.0] by layout); layouts + 0 / - 0 of 40, sign test p 1; episodes + 0 / - 0, McNemar p 1
  AW12 vs AF1          45 s     all four: 80 / 120 vs 83 / 120 (-2.5 pp [-6.7, +0.0] by layout); layouts + 0 / - 2 of 40, sign test p 0.5; episodes + 0 / - 3, McNemar p 0.25
  UF1 vs AF1 (current) 45 s     all four: 120 / 120 vs 83 / 120 (+30.8 pp [+18.3, +44.2] by layout); layouts + 15 / - 0 of 40, sign test p 6.104e-05; episodes + 37 / - 0, McNemar p 1.455e-11
  MAIN UW12 vs AW12    official all four: 120 / 120 vs 80 / 120 (+33.3 pp [+20.8, +46.7] by layout); layouts + 17 / - 0 of 40, sign test p 1.526e-05; episodes + 40 / - 0, McNemar p 1.819e-12
                       official XMovePick: 30 / 30 vs 28 / 30 (+6.7 pp [+0.0, +20.0] by layout); layouts + 1 / - 0 of 10, sign test p 1; episodes + 2 / - 0, McNemar p 0.5
                       official XMoveBendPick: 30 / 30 vs 24 / 30 (+20.0 pp [+6.6, +36.7] by layout); layouts + 4 / - 0 of 10, sign test p 0.125; episodes + 6 / - 0, McNemar p 0.03125
                       official BendPick: 30 / 30 vs 10 / 30 (+66.7 pp [+40.0, +90.0] by layout); layouts + 8 / - 0 of 10, sign test p 0.007812; episodes + 20 / - 0, McNemar p 1.907e-06
                       official TabletopGrasp: 30 / 30 vs 18 / 30 (+40.0 pp [+10.0, +70.0] by layout); layouts + 4 / - 0 of 10, sign test p 0.125; episodes + 12 / - 0, McNemar p 0.0004883
  UW12 vs UF1          official all four: 120 / 120 vs 90 / 120 (+25.0 pp [+12.5, +37.5] by layout); layouts + 10 / - 0 of 40, sign test p 0.001953; episodes + 30 / - 0, McNemar p 1.863e-09
  AW12 vs AF1          official all four: 80 / 120 vs 73 / 120 (+5.8 pp [-2.5, +15.0] by layout); layouts + 5 / - 2 of 40, sign test p 0.4531; episodes + 10 / - 3, McNemar p 0.09229
  UF1 vs AF1 (current) official all four: 90 / 120 vs 73 / 120 (+14.2 pp [+5.0, +25.0] by layout); layouts + 7 / - 0 of 40, sign test p 0.01562; episodes + 17 / - 0, McNemar p 1.526e-05
== 4. no-regress at 45 s per task
  XMovePick     : UW12 30 vs UF1 30, AW12 28 vs AF1 28 -> ok
  XMoveBendPick : UW12 30 vs UF1 30, AW12 24 vs AF1 27 -> REGRESS
  BendPick      : UW12 30 vs UF1 30, AW12 10 vs AF1 10 -> ok
  TabletopGrasp : UW12 30 vs UF1 30, AW12 18 vs AF1 18 -> ok
== 5. crouch episodes: D's entry error, UW12 - UF1 (cm)
  XMoveBendPick : n 15, mean -0.090, median -0.088, higher in 1
  BendPick      : n 22, mean +0.280, median +0.202, higher in 22
  all crouch    : n 37, mean +0.130, median +0.108, higher in 23;  UF1 median 1.008, UW12 median 1.073
== 6. success time median (s, successes at 45 s)
  XMovePick     : AF1 8.40, UF1 8.64, AW12 6.24, UW12 6.44
  XMoveBendPick : AF1 9.10, UF1 9.37, AW12 6.68, UW12 7.03
  BendPick      : AF1 8.49, UF1 9.60, AW12 6.27, UW12 7.14
  TabletopGrasp : AF1 10.16, UF1 12.16, AW12 8.30, UW12 10.26
== 7. criteria
  C1 official UW12 - AW12 >= +8 and layout sign test p < 0.05: True (+40, p 1.526e-05)
  C2 crouch D entry error UW12 - UF1, mean and median <= +0.5 cm: True (+0.130, +0.108)
  C3 no task loses more than 1 at 45 s (UW12 vs UF1, AW12 vs AF1): False
  C4 AF1 and UF1 equal 2026-11-28's rows: True
  -> KEEP F1 in the main table; report W12 as described
```

- XMoveBendPick 上直接发命令各轮的成败（rows 直接算，只读）：AW12 丢的 3 局是 1_8、2_2、2_8，都是合手阶段碰桌（1_8、2_8：食指 + 桌面；2_2：桌面），之后抬起时物体掉了（rise −6 到 −8 cm）；落点和 AF1 差不多（4.12–4.65 对 3.91–4.52 cm）。同一批局：F2 丢 2_2、2_8；F3S 丢 0_8、1_8、2_2、2_8；W12 丢 1_8、2_2、2_8（0_8 这次没丢）。合手时碰桌的局数：AF1 25（失败 1）、AF（F2）19（失败 3）、AF3S 24（失败 5）、AW12 23（失败 3）。

预测对照：AF1、UF1 逐局相同（成立）；AW12 XMovePick 28（内）、XMoveBendPick 24（23–28 内）、BendPick 10 / 10（内）、TabletopGrasp 18 / 18（内），合计 80（内）；UW12 每个任务 30 / 30，合计 120 / 120（内，上沿）；主比较 +40（+25 到 +40 的上沿）；BendPick UW12 中位数 7.14 s（内）；下蹲局 D 误差配对均值 +0.130、中位数 +0.108（预测 −0.05 到 +0.15，内）；C3 在 XMoveBendPick 的 AW12 上不成立（预测时估计约 40 % 的可能）。

## 意外

- TabletopGrasp 的直接发命令这次完全没受伤（18 = 18），保留"等手走完"的改法在测试局上成立。
- BendPick 下蹲局 D 误差 22 局全部变大（均值 +0.280、中位数 +0.202 cm）；XMoveBendPick 下蹲局反而略小（−0.09）。开发局 9 局上只看到 +0.034（中位数），测试局的变差更明显，但没有改变任何一局的成败（UW12 BendPick 30 / 30）。
- 自身模型组四个任务官方时限 120 / 120，BendPick 下蹲局全部进 8 s。

## 结论与下一步

- 按登记：C1（+40，p 1.5e-05）、C2（+0.130 / +0.108）、C4 成立；**C3 不成立**（AW12 在 XMoveBendPick 比 AF1 少 3 局）→ **主表维持 F1（UF1 90 对 AF1 73）**；W12 的数只作描述。
- 描述（不是判据，也不能当 C3 的缓冲）：就算把直接发命令丢的这 3 局都算它成功，官方时限差仍是 120 对 83（+37）；UW12 的 120 / 120 不是独立确认（W12 的合手和抬起就是 F2 的，F2、F3S 的测试局结果在设计 W12 之前已知），而且已到上限；W12 下直接发命令本身官方 80，比 F1 的 73 多（BendPick 10 局进了 8 s）。
- XMoveBendPick 的倒退：F2、F3S、W12 三轮都在同一批局（2_2、2_8 每轮都丢）上出现，三者共有的改动是合手加快（C）和抬起加快（L）；失败都是合手阶段碰桌后抬起时掉落。C 和 L 哪一个是原因，这里分不开（开发局里两项在 BendPick、TabletopGrasp 上都无害，XMoveBendPick 没有开发局）。复核补充：合手碰桌的局数并没有变多（AW12 23 对 AF1 25），变多的是碰桌以后掉落（AF1 1 / 25、F2 3 / 19、F3S 5 / 24、AW12 3 / 23），更像是抬起加快把碰过桌、没抓牢的物体甩掉了——弱倾向 L，未证；每轮都丢 2_2、2_8，和这几局的几何有关。
- 证据强度：一次运行，四个任务各 30 局，仿真确定（AF1、UF1 和 11-28 逐局相同）。这是第四次看同一批测试局。
- 四类陷阱：同一批测试局、第四次看（已写明）；D 的数据不含测试局；判据和前一轮相同、事先提交，C3 不成立就按登记不换主表；没有事后挑任务改判据。
- 下一步问用户。
- **用户决定（2026-11-30）**：要报 120。"90 比 120 这么差的成绩，审稿人直接不看了"。这偏离了登记写的规则（C3 不成立时不换主表），是用户的决定，记在这里。报 120 时要一起写明：两组用同一个节奏 W12（直接发命令在 W12 下官方总数 80，比 F1 的 73 还多）；直接发命令在 XMoveBendPick 被提速伤了 3 局（补回也是 120 对 83）；W12 是在看过前几轮测试局之后、在开发局上选的；F1 下的 90 对 73 作为附表保留。

## 独立复核

- 2026-11-30 独立子代理（只读），判定：支持（归因一句已改为"弱倾向 L、未证"，+37 已注明只是描述）。报告原文 `outputs/selfmodel_unified_w12_test_20261130/run/review.md`，原样贴在下面：

> # 独立复核：selfmodel_unified_w12_test_20261130
> 
> ## 1. 重算
> 全部从 rows/*.jsonl 重算，与结果一致：
> - 每任务每组 45 s / 官方：16 格全部相同（AF1 83/73，UF1 120/90，AW12 80/80，UW12 120/120）。
> - XMoveBendPick 丢局（45 s）：AF1 丢 0_6、1_6、2_0；AW12 在这 3 局之外又丢 1_8、2_2、2_8，合计 6 局，也就是 24。F2 在 AF1 之外多丢 2_2、2_8，F3S 多丢 0_8、1_8、2_2、2_8，都与条目一致。AW12 三局的 knocked 都是 close 阶段，touch 含 table，抬起 rise 为 -6.0 到 -7.8 cm。
> - 合手时碰桌局数（knocked.phase=close 且 touch 含 table）：AF1 25（败 1）、AF 19（败 3）、AF3S 24（败 5）、AW12 23（败 3），一致。
> - 下蹲局 D 的 entry 误差配对（UW12-UF1）：XMoveBendPick n=15 均值 -0.090 / 中位数 -0.088；BendPick n=22 均值 +0.280 / 中位数 +0.202（22 局全变大）；合计 n=37，+0.130 / +0.108，一致。C1 是 +40，p=1.5e-5。C3 不成立只因 AW12 的 XMoveBendPick 少 3 局，一致。
> 
> ## 2. 陷阱与冻结
> - 冻结副本：在 asrun/repo 下 md5sum -c CODE_MD5 通过（1689 个文件）；simple_bench、w12_test.sh（914eabd4）和 w12_test_eval.py 的 md5 与条目一致，工作区里的 w12_test.sh 与副本相同。
> - 选项：settle 记录显示 AW12/UW12 的等待中位数约 0.38 到 0.46 s，最大 0.78 s；AF1 约 0.71 s。窗口确实缩短了。示例局的 wait_s：AF1 0.82/0.58，AW12 0.56/0.32。AF1/UF1 与 11-28 逐局相同（C4）。
> - 第四次看同一批测试局：条目已写明。补充两点。第一，W12 的合手和抬起设置本来就是 F2 的，F2、F3S 的测试结果在选 W12 之前已知，所以 UW12 的 120/120 是在已知的局上调参后的结果，不是独立确认。第二，120/120 已到天花板，也就不会再有区分度。
> 
> ## 3. 对结论的判断
> - 主表维持 F1：符合登记规则（C3 不成立 → 不换）。但这个规则对 AW12 在 XMoveBendPick 的 3 局很敏感。AW12 总数 80，不比 AF1 的 83 低多少，官方还多 7，所以"不换"是规则的结果，不是 W12 更差的证据。报告时要写明主表的官方差距是 +17（F1），而 W12 是 +40，差别主要来自 F1 在 BendPick 官方 0 局（8 s 时限）。
> - "+37"：算术对（80+3=83，120-83=37），能作描述。但它等于补回 3 局，C3 容许的是 1 局，而 UW12 对 UF1 无变化，所以这个数不新增信息，只说明丢局不改变方向。可以说，不应当作为 C3 的缓冲。
> - C 或 L 的归因：说"分不开"是对的，但条目的强度仍略高于证据。数据的提示是，W12 的碰桌局数（23）并不比 AF1（25）多，增加的是碰桌后的丢失（1/25 → 3/23；F2 3/19；F3S 5/24）。这更像是抬起（L）把碰桌后的物体甩掉，而不是合手（C）造成更多碰桌，不过每格只有几局，不能定论。应写成"弱倾向 L，未证"。另外三轮丢的局重复（2_2、2_8 每轮都丢），说明与局的几何有关，而不是随机。
> - 可分离的实验（不用这批测试局）：XMoveBendPick 没有开发局，所以新生成一批布局（不同种子，至少 60 局，先确认不与测试局重叠），只跑 A 组，做 2x2：F1 / 只 C（--close-s 0.3 --close-hold-s 0.2）/ 只 L（--lift-speed 0.2）/ C+L。主要读数是"碰桌后掉落率"。另可对 AF1 的碰桌局在抬起前加 0.2 s 保持，看掉落是否消失。再用物体-手相对位移的 trace 区分是滑脱还是被桌挤。
> - 其他限制：BendPick 下蹲局 D 误差 22/22 变大，虽然不改成败，但方向一致，说明缩短窗口有代价，应写进描述。
> 
> ## 4. 判定
> 支持。数字全部对得上，C 判据应用正确，结论里的推断保持了描述的口径。建议把归因一句改成"弱倾向 L、未证"，并在 +37 旁写明它只是描述。

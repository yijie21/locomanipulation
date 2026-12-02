# targeted_stancepick_20261130：给三个针对性场景（钢琴、按钮、书架）按直接发命令挑站位，再在测试局上测 ScaleBFM 原地开始

> 预注册（2026-11-30 写，运行之前提交）。上一步：targeted_stance_20261130（原地开始：钢琴 RDT 22 / 60、按钮 31、书架 34；走过去那一版 42 / 27 / 48）。

- 日期：2026-11-30
- 机器 / GPU：vastgpu，GPU 1；扫描 8 路（同时 GPU 1 上有 4 个 SONIC 训练在跑，见 selfmodel_sonic_bigmodel_20261130），开发和测试各 9 路
- 代码：工作区（底座 9814ec5b + 未提交改动），测试局从冻结副本 `outputs/targeted_stancepick_20261130/asrun/repo` 跑（`asrun/CODE_MD5` 1704 个文件，md5 a88444ae…）；simple_bench.py md5 98e730f3…；脚本 `scripts/experiments/targeted_stancepick_20261130/`：sp_one.sh（= targeted_stance 的 tg_test_dex1_stance.sh，只把站位改成参数）、sp_select.py、sp_drive.sh、sp_eval.py
- 关联：targeted_stance_20261130、targeted_dex1_20261130

## 为什么做

- 用户 11-30 问"走过去比原地开始低"——实际是钢琴、书架上原地开始低（22 对 42、34 对 48），按钮差不多（31 对 27）。钢琴的原因查过：站距按走过去调的，改到 0.28 m 只补回一部分；原地开始时生成的伸手姿势指尖高约 2 cm。
- 用户："就直接把机器人放在钢琴、按钮、书架前的合适位置，然后直接测试不可以吗"；"按推荐来，给三个场景选站位再测"。

## 做法

1. 扫描（开发局 0–29，只跑直接发命令 A）：站距 = 现用值 + {−0.04, 0, +0.04, +0.08} m，左右偏移 = 现用值 + {−0.06, 0, +0.06} m；现用值钢琴 0.28 / −0.05，按钮、书架 0.30 / −0.20。每个场景 12 个站位 × 30 局。其余设置同 targeted_stance：原地开始，站位加每局固定的随机偏移（±6 cm、±8°），Dex1 合爪按压 / 夹取，深度 1.5 倍行程，停 1 s。
2. 挑站位（sp_select.py，只看直接发命令，不看修正后的结果）：按压场景选指尖离目标点（伸进结束时的 3 维距离）中位数最小的站位；书架选 45 s 成功最多的站位，平手看手掌误差中位数。差别在 0.05 cm 以内（按压）或平手时，选离现用站位近的。
3. 开发局复核：在选中的站位上跑 A、RD（修手掌）、RDT（修指尖 / 夹爪中心），各 30 局，只作描述；A 必须和扫描里同一站位的 A 逐局相同。
4. 测试局：在选中的站位上，从冻结副本跑 A、RD、RDT，各 60 局（同 targeted_stance 的测试局）。
5. 评估 sp_eval.py：每个场景三组成功数、精确 McNemar（RDT 对 A、RD 对 A、RDT 对 RD）、分层，以及同一批测试局上原地开始（旧站位）、走过去两版的结果并列。
- 自身模型：D2（ScaleBFM，Dex3 数据），同 targeted_stance。
- 这批测试局 ScaleBFM 已经跑过两次（走过去、原地开始），这是第三次；站位只按开发局的直接发命令挑，测试局上不再调。

## 假设

原地开始偏弱的一部分是站位没选好；按直接发命令的到达误差挑站位，可以让钢琴和书架的原地成绩向走过去那一版靠拢，修正指尖相对直接发命令的提升仍然显著。

## 预测（启动前写，首次启动后锁定）

- 至少一个场景选中的站位和现用的不同；钢琴最可能变（站距更远或左右偏移）。
- 开发局直接发命令的指尖误差中位数，钢琴比现用站位小 0.3–1.5 cm，按钮小 0–0.8 cm。
- 测试局（60 局）：
  - 钢琴：A 0–3，RD 0–5，RDT 25–45（旧站位 22）
  - 按钮：A 0–6，RD 2–10，RDT 28–40（旧 31）
  - 书架：A 18–32，RD 30–45，RDT 30–48（旧 34）
- 判据 1 在三个场景都成立。

## 判据（运行前写定）

1. 每个场景：RDT − A ≥ +10，并且精确 McNemar p < 0.05 → 该场景"原地开始、选过站位"下修正指尖胜过直接发命令。
2. 描述（不是判据）：和旧站位的原地开始、走过去两版并列；如果新站位下 RDT 比旧站位高 ≥ 8 局，就说"站位是原地版偏弱的原因之一"，否则说"换站位补不回来"。
3. 开发复核里 A 和扫描的同一站位逐局不同 → 先查，测试局的数不报。
- 结果报给用户；报告里 ScaleBFM 原地开始那一列换不换成新站位，问用户再定。SONIC 仍是旧站位的结果，要给 SONIC 也选站位，另行登记。

## 预测修订

## 结果（贴原始输出，不转述）

- 2026-11-30 15:45:55–16:14:14 UTC。run.log 里扫描 36 个、开发 9 个、测试 9 个运行全部 exit 0，eval exit 0；冻结副本核对通过。`outputs/targeted_stancepick_20261130/`（run.log、sweep/、select.txt、chosen.json、dev/、test/、test/eval.txt）。
- 扫描和挑选（`select.txt`）：

```
== PianoPress (current (0.28, -0.05))
  stand 0.24 side -0.11: A 45 s  0/30, fingertip miss median 4.37 cm, palm median 2.16 cm, fell 0
  stand 0.24 side -0.05: A 45 s  0/30, fingertip miss median 4.84 cm, palm median 2.44 cm, fell 0
  stand 0.24 side +0.01: A 45 s  0/30, fingertip miss median 7.99 cm, palm median 7.78 cm, fell 0
  stand 0.28 side -0.11: A 45 s  0/30, fingertip miss median 4.16 cm, palm median 1.51 cm, fell 0
  stand 0.28 side -0.05: A 45 s  0/30, fingertip miss median 4.76 cm, palm median 1.93 cm, fell 0
  stand 0.28 side +0.01: A 45 s  0/30, fingertip miss median 9.87 cm, palm median 9.47 cm, fell 0
  stand 0.32 side -0.11: A 45 s  2/30, fingertip miss median 4.08 cm, palm median 1.11 cm, fell 0
  stand 0.32 side -0.05: A 45 s  0/30, fingertip miss median 4.86 cm, palm median 1.46 cm, fell 0
  stand 0.32 side +0.01: A 45 s  0/30, fingertip miss median 6.48 cm, palm median 5.37 cm, fell 0
  stand 0.36 side -0.11: A 45 s  0/30, fingertip miss median 3.80 cm, palm median 1.42 cm, fell 0 <- chosen
  stand 0.36 side -0.05: A 45 s  0/30, fingertip miss median 4.10 cm, palm median 1.60 cm, fell 0
  stand 0.36 side +0.01: A 45 s  1/30, fingertip miss median 4.34 cm, palm median 1.75 cm, fell 0
== ButtonPress (current (0.3, -0.2))
  stand 0.26 side -0.26: A 45 s  1/30, fingertip miss median 3.94 cm, palm median 2.24 cm, fell 0
  stand 0.26 side -0.20: A 45 s  1/30, fingertip miss median 4.18 cm, palm median 2.47 cm, fell 0
  stand 0.26 side -0.14: A 45 s  1/30, fingertip miss median 4.49 cm, palm median 3.66 cm, fell 0
  stand 0.30 side -0.26: A 45 s  0/30, fingertip miss median 4.19 cm, palm median 1.97 cm, fell 0
  stand 0.30 side -0.20: A 45 s  0/30, fingertip miss median 4.46 cm, palm median 1.84 cm, fell 0
  stand 0.30 side -0.14: A 45 s  1/30, fingertip miss median 4.63 cm, palm median 2.26 cm, fell 0
  stand 0.34 side -0.26: A 45 s  1/30, fingertip miss median 3.22 cm, palm median 1.75 cm, fell 0
  stand 0.34 side -0.20: A 45 s  1/30, fingertip miss median 3.68 cm, palm median 1.45 cm, fell 0
  stand 0.34 side -0.14: A 45 s  0/30, fingertip miss median 4.35 cm, palm median 1.59 cm, fell 0
  stand 0.38 side -0.26: A 45 s  4/30, fingertip miss median 2.77 cm, palm median 1.50 cm, fell 0 <- chosen
  stand 0.38 side -0.20: A 45 s  2/30, fingertip miss median 3.33 cm, palm median 1.36 cm, fell 0
  stand 0.38 side -0.14: A 45 s  0/30, fingertip miss median 3.90 cm, palm median 1.52 cm, fell 0
== ShelfPick (current (0.3, -0.2))
  stand 0.26 side -0.26: A 45 s 12/30, fingertip miss median - cm, palm median 4.01 cm, fell 0
  stand 0.26 side -0.20: A 45 s  9/30, fingertip miss median - cm, palm median 6.75 cm, fell 0
  stand 0.26 side -0.14: A 45 s 10/30, fingertip miss median - cm, palm median 9.39 cm, fell 0
  stand 0.30 side -0.26: A 45 s 13/30, fingertip miss median - cm, palm median 4.01 cm, fell 0
  stand 0.30 side -0.20: A 45 s 11/30, fingertip miss median - cm, palm median 6.37 cm, fell 0
  stand 0.30 side -0.14: A 45 s 10/30, fingertip miss median - cm, palm median 9.37 cm, fell 0
  stand 0.34 side -0.26: A 45 s 16/30, fingertip miss median - cm, palm median 2.67 cm, fell 0
  stand 0.34 side -0.20: A 45 s 12/30, fingertip miss median - cm, palm median 3.06 cm, fell 0
  stand 0.34 side -0.14: A 45 s 12/30, fingertip miss median - cm, palm median 6.23 cm, fell 0
  stand 0.38 side -0.26: A 45 s 21/30, fingertip miss median - cm, palm median 1.99 cm, fell 0 <- chosen
  stand 0.38 side -0.20: A 45 s 18/30, fingertip miss median - cm, palm median 2.18 cm, fell 0
  stand 0.38 side -0.14: A 45 s 17/30, fingertip miss median - cm, palm median 2.52 cm, fell 0
{"PianoPress": {"stand": 0.36, "side": -0.11}, "ButtonPress": {"stand": 0.38, "side": -0.26}, "ShelfPick": {"stand": 0.38, "side": -0.26}}
```

- 开发复核（rows 直接算）：选中站位上开发局 A 和扫描里同一站位的 A 逐局相同（三个场景都是 0 局不同）；开发局成功 A / RD / RDT：钢琴 0 / 0 / 21，按钮 4 / 10 / 14，书架 21 / 27 / 28（30 局）。
- 测试局（`test/eval.txt`）：

```
== PianoPress: stance {'stand': 0.36, 'side': -0.11}; rows A 60, RD 60, RDT 60; same episodes True
   success: A 5/60, RD 0/60, RDT 31/60
   RDT vs A: RDT only 26, A only 0, diff +26, exact McNemar p 2.98e-08
   RD vs A: RD only 0, A only 5, diff -5, exact McNemar p 0.0625
   RDT vs RD: RDT only 31, RD only 0, diff +31, exact McNemar p 9.313e-10
   level 0 (n 30): A 0, RD 0, RDT 12
   level 1 (n 30): A 5, RD 0, RDT 19
   wrong presses: A 5, RD 0, RDT 1
   fell: A 0, RD 0, RDT 0
   earlier, start-at-stance (targeted_stance): A 0/60, RD 0/60, RDT 22/60
   earlier, walk-in (targeted_dex1): A 0/60, RD 5/60, RDT 42/60
   criterion (RDT - A >= +10 and p < 0.05): True
== ButtonPress: stance {'stand': 0.38, 'side': -0.26}; rows A 60, RD 60, RDT 60; same episodes True
   success: A 6/60, RD 15/60, RDT 25/60
   RDT vs A: RDT only 21, A only 2, diff +19, exact McNemar p 6.604e-05
   RD vs A: RD only 10, A only 1, diff +9, exact McNemar p 0.01172
   RDT vs RD: RDT only 14, RD only 4, diff +10, exact McNemar p 0.03088
   level 0 (n 20): A 0, RD 0, RDT 0
   level 1 (n 20): A 1, RD 5, RDT 8
   level 2 (n 20): A 5, RD 10, RDT 17
   wrong presses: A 1, RD 0, RDT 0
   fell: A 0, RD 0, RDT 0
   earlier, start-at-stance (targeted_stance): A 2/60, RD 5/60, RDT 31/60
   earlier, walk-in (targeted_dex1): A 0/60, RD 3/60, RDT 27/60
   criterion (RDT - A >= +10 and p < 0.05): True
== ShelfPick: stance {'stand': 0.38, 'side': -0.26}; rows A 60, RD 60, RDT 60; same episodes True
   success: A 31/60, RD 43/60, RDT 46/60
   RDT vs A: RDT only 15, A only 0, diff +15, exact McNemar p 6.104e-05
   RD vs A: RD only 13, A only 1, diff +12, exact McNemar p 0.001831
   RDT vs RD: RDT only 5, RD only 2, diff +3, exact McNemar p 0.4531
   level 0 (n 20): A 1, RD 10, RDT 13
   level 1 (n 20): A 19, RD 19, RDT 20
   level 2 (n 20): A 11, RD 14, RDT 13
   fell: A 0, RD 0, RDT 0
   earlier, start-at-stance (targeted_stance): A 23/60, RD 35/60, RDT 34/60
   earlier, walk-in (targeted_dex1): A 21/60, RD 41/60, RDT 48/60
   criterion (RDT - A >= +10 and p < 0.05): True
```

预测对照：至少一个场景站位改变（成立，三个都变了）；开发局 A 指尖误差钢琴小 0.96 cm（0.3–1.5 内）、按钮小 1.69 cm（预测 0–0.8，出界）；测试局钢琴 A 5（预测 0–3，出界）、RD 0（内）、RDT 31（25–45 内）；按钮 A 6（0–6 内）、RD 15（预测 2–10，出界）、RDT 25（预测 28–40，出界）；书架 A 31（18–32 内）、RD 43（30–45 内）、RDT 46（30–48 内）；判据 1 三个场景都成立（成立）。

## 意外

- 三个场景选中的站位都落在扫描网格的同一个角上（站距 +0.08 m，左右 −0.06 m）：越远、越往侧边，直接发命令越准，最好的站位可能还在网格外。网格是事先定的，没有再往外扫。
- 新站位让直接发命令本身好了很多（书架 23 → 31，按钮 2 → 6，钢琴 0 → 5）。
- 按钮上修正指尖反而变差（旧站位 31 → 新站位 25），修手掌变好（5 → 15）；钢琴、书架的修正指尖变好（22 → 31，34 → 46）。站位是按直接发命令挑的，对修正后不一定最好。

## 结论与下一步

- 判据 1：三个场景都成立——钢琴 RDT 31 对 A 5（多 26、少 0，p 3.0e-08），按钮 25 对 6（多 21、少 2，p 6.6e-05），书架 46 对 31（多 15、少 0，p 6.1e-05）。
- 描述（判据 2）：钢琴、书架新站位下 RDT 比旧站位高 9、12 局（≥ 8）→ 站位是原地版偏弱的原因之一；新站位下书架（46）已接近走过去那一版（48），钢琴（31）还差 11 局（走过去 42），剩下的差距和走过去以后的姿势有关（targeted_stance 的诊断）；按钮反而低 6 局（25 对 31）。
- 三个场景合计 RDT：新站位 102、旧站位 87、走过去 117；修正指尖相对直接发命令的提升：新站位 +26 / +19 / +15，旧站位 +22 / +29 / +11。
- 证据强度：每个场景一次运行、60 个测试局；这批测试局 ScaleBFM 第三次跑；站位只按开发局的直接发命令挑。
- 其他解释：站得更远、更偏，可能让伸手更靠近手臂舒服的工作区，直接发命令和修正都受益；按钮上修正指尖变差的原因没查。
- 四类陷阱：站位挑选只用开发局、只看直接发命令（对基线有利、不看修正结果）；判据事先定；三组都报；网格边角的问题写明。
- 复核后收窄（2026-11-30）：
  - 判据 1 三个场景成立，复核同意（按 (level, index) 配对重算一致）。
  - 判据 2 只按局数算，没做配对检验。配对后新站位对旧站位（修指尖）：书架多 13、少 1（显著）；钢琴多 23、少 14（p ≈ 0.19，不显著）；按钮多 7、少 13（p ≈ 0.26，不显著）。所以只能说：书架受站位影响明显；钢琴方向一致但不显著；按钮"没有改善"（不是"变差"）。
  - 钢琴的选点依据很弱：指尖误差中位数 3.80 对 4.10 cm，开发局直接发命令 0 / 30，接近噪声；三个场景都停在网格角上，选点没有收敛，可能是在贴着网格边界。
  - 站位变了，直接发命令的基线也变了，"提升"的口径和旧站位不同。
  - 没报的：按钮最小一档（level 0）三组都是 0 / 20；书架 RD 对 RDT 只差 3（p 0.45）；钢琴 RD 是 0。
- 下一步问用户：报告里 ScaleBFM 原地开始那一列换不换成新站位；SONIC 要不要也按同样办法挑站位（另行登记）。
- 用户决定（2026-12-01）：报告里原地开始那一列换成新站位（ScaleBFM 11-30，SONIC 12-01），已更新汇总报告（版本 4、5），复核指出的限制写进了报告的"要和结果一起说的"。

## 独立复核

- 2026-11-30 独立子代理（只读），判定：证据不足（部分支持；结论已收窄）。报告原文 `outputs/targeted_stancepick_20261130/review.md`，原样贴在下面：

> # 独立复核：targeted_stancepick_20261130
> 
> ## 1. 重算
> - 选站位：select.txt / chosen.json 的 36 行表与 sp_select.py 规则一致。钢琴指尖中位 3.80 cm 最小，容差 0.05 内无并列；按钮 2.77 cm 最小；书架 21/30 最多。三个场景都选中了网格同一角。
> - 测试成功数重算无误：钢琴 5/0/31，按钮 6/15/25，书架 31/43/46。McNemar 必须按 (level, index) 配对，因为 index 在各难度内重复。这样配对后与 eval.txt 完全一致（钢琴 26:0 p 3e-8；按钮 21:2 p 6.6e-5；书架 15:0 p 6.1e-5）。
> - 每行的 stand / side_off 都等于所选站位，共 540 行，没有混入其他站位。asrun/repo 的 1704 个文件 md5 全部通过。sp_one.sh 与 tg_test_dex1_stance.sh 只差站位参数。同样的局键集合与旧两版完全相同（60 对 60）。
> 
> ## 2. 陷阱
> - 盲选：sp_select.py 只读 `<task>_A.jsonl`，挑选在 RD / RDT 运行之前完成（run.log 先 chosen 再 dev），没有泄露。
> - 网格角：边界最优意味着真正最优在网格外，选点没有收敛。钢琴选中的依据很弱：指尖中位 3.80 对 4.10（只差 0.3 cm），A 在开发局 0/30，选择近似噪声。书架和按钮的趋势是单调的，较可信。
> - 和旧版对比：同样的局，同样的抖动设置，公平。但"高 ≥ 8 局"的判据 2 是按局数算的，没有配对检验。按 (level, index) 配对：钢琴新对旧 23:14（p 约 0.19，不显著）；书架 13:1（p 约 0.002，显著）；按钮 7:13（旧站位更好，p 约 0.26）。
> - 站位变化同时改变了 A，所以"提升"的口径变了，不是同一条基线。
> - 未报告：按钮 level 0 的 A、RD、RDT 全是 0/20，三个站位都救不回来；书架 RD 对 RDT 只差 3（p 0.45），修指尖没有带来额外好处；钢琴 RD 为 0，A 的 5 个成功不被 RD 保留。
> - 按钮 RDT 31 到 25：配对 7 得 13 失，与噪声相容。notebook 写的"反而变差"应降级为"没有改善、方向为负"。
> - 开发局只有 30 局，测试局 60 局，同一批测试局已被三次使用，但站位没有在测试局上调，没有选择性。
> 
> ## 3. 对结论的判断
> - 判据 1 在三场景成立，我重算同意。
> - "站位是钢琴、书架原地偏弱的原因之一"：书架证据充分（RDT +12，配对显著，A 也 +8）。钢琴只有 +9 局，配对不显著，只算方向一致。
> - "按钮 RDT 掉"：只是描述，统计上无力。
> - 站位效应与"更靠近手臂舒服区"的替代解释无法区分，笔记已承认这一点。
> 
> ## 可推翻站位解释的实验
> 1. 在测试集之外的新种子上，用旧站位和新站位各跑 120 局，看钢琴的差是否消失。
> 2. 把网格往外扩（站距 0.42、0.46，侧偏 −0.32），如果成功率继续升高就说明在拟合边界，而不是找到了"合适站位"。如果在按钮上继续升高，则"站位"更像是在补偿控制器的短停。
> 3. 保持站位不变，在旧站位上单独加 +4 cm 站距的指尖补偿，看是否复现同样的提升，用来区分"站位"与"平均少走一段"。
> 
> ## 4. 结论
> **证据不足**（部分支持）。判据 1 与书架的站位结论支持；钢琴的站位结论缺乏配对显著性，网格边界未收敛，按钮的下降无法解释。结论应写成"书架受站位影响明显，钢琴有方向性迹象，按钮无变化"。

## 诊断（2026-12-01，只读，没跑仿真，未复核）：ScaleBFM 钢琴为什么走过去比原地高

用户 12-01 问"走一段比站着不动还高，明显不合理"。读已有的测试局行（走过去 `targeted_20261130/test_dex1`、原地旧站位 `test_stance/scalebfm`、原地新站位本条 `test`），脚本 `scripts/experiments/targeted_stancepick_20261130/diag_bias_20261201.py`、`diag_tip_20261201.py`（selfwm 工作区）。

- 配对（同一批 60 局，自身模型 RDT，走过去对原地新站位）：钢琴走过去独成 19、原地独成 8（精确符号检验 p 0.052）；按钮 11 对 9、书架 10 对 8（p 0.82）。只有钢琴不同，且在显著线边上。直接发命令 A 原地三个都更好（5 / 6 / 31 对 0 / 0 / 21）。
- 自身模型的系统偏差（落点 − 预测，手的朝向坐标，中位数，cm）：三个场景、两种开始方式都是手比预测**高**；碰琴键之前（预抓取）就有，手掌 +0.56–0.89、指尖 +1.0–1.55；按下时指尖 +1.1–1.9。同一个 D2 在 Dex3 按按钮（`targeted_button_20261130`）手掌也高 +1.4–1.6，不是换 Dex1 造成的。对照：SIMPLE 主表 UW12（模型 D）进入段手掌 z 偏差 −0.31 到 +0.54。
- 钢琴的成败由这个偏差决定：按下时指尖偏高 ≥ 2 cm 的局几乎全失败（走过去 0 / 7，原地新站位 3 / 12，旧站位 1 / 22），< 2 cm 的成功 60–86 %。偏差中位数走过去 1.51、原地新站位 1.78、旧站位 1.84 cm；目标键按下比例的中位数走过去 1.03、原地新站位 0.80（判定线 0.80）、旧站位 0.65。
- 读法：不是"走一段更好"，是钢琴的余量被自身模型约 1.5–1.8 cm 的向上偏差吃掉，起点姿势让偏差差 0.3 cm 就翻十几局。偏差来源未验证；猜测是这三个场景的手势（水平 / 朝下 45°、高 0.75–1.06 m）在 D2 数据里稀少，预测被拉向平均。
- 补充（同日）：Dex3 按按钮（同一个 D2、Dex3 真手）碰按钮之前手掌也高 +0.90 cm，所以偏差的主因不是换 Dex1。原地新站位的钢琴 29 个失败局里，28 个按在目标键上，按下比例中位数 0.74（四分位 0.67–0.77）。原地选中的站位比走过去实际停下的位置远约 8 cm，两版之间并不是只差"走没走"。

# targeted_stancepick_sonic_20261130：SONIC 也按直接发命令给三个针对性场景挑站位，再测原地开始

> 预注册（2026-11-30 写，运行之前提交）。上一步：targeted_stancepick_20261130（ScaleBFM 用同样办法挑站位，三个场景判据都成立；复核指出选点停在网格角上）。

- 日期：2026-11-30
- 机器 / GPU：vastgpu，GPU 1；扫描 8 路，开发和测试各 9 路
- 代码：工作区（底座 2f9aa3ba + 未提交改动），测试局从冻结副本 `outputs/targeted_stancepick_sonic_20261130/asrun/repo` 跑（`asrun/CODE_MD5` 1706 个文件，md5 0a5b939a…）；simple_bench.py md5 98e730f3…；脚本 `scripts/experiments/targeted_stancepick_20261130/`：sp_one_sonic.sh（= targeted_stance 的 tg_test_dex1_sonic_stance.sh，只把站位改成参数）、sp_drive_sonic.sh、sp_select.py（同 ScaleBFM 用的那份）、sp_eval.py（加了 sonic 参数和新旧站位的配对比较）
- 关联：targeted_stance_20261130（SONIC 原地开始、旧站位：钢琴 A 6 / RD 49 / RDT 60，按钮 7 / 11 / 24，书架 39 / 29 / 31）

## 为什么做

- ScaleBFM 原地开始那一列已换成按直接发命令挑的站位（用户 11-30）。为了两个控制器用同一套办法，用户："sonic 也要挑站位"。
- ScaleBFM 三个场景的选点都停在网格最远、最偏的角上；这次网格往外扩一圈。

## 做法

- 和 targeted_stancepick_20261130 相同的流程，控制器换成 SONIC、自身模型换成 D_S（REACHWM_WALKED0=1），其余设置同 targeted_stance 的 SONIC 原地开始（随机偏移 ±6 cm、±8°，Dex1 合爪，深度 1.5 倍行程，停 1 s）：
  1. 扫描（开发局 0–29，只跑直接发命令 A）：站距 = 现用值 + {−0.04, 0, +0.04, +0.08, +0.12} m，左右 = 现用值 + {−0.12, −0.06, 0, +0.06} m（含 ScaleBFM 用过的 12 个点，再往外扩一圈），每个场景 20 个站位。现用值钢琴 0.28 / −0.05，按钮、书架 0.30 / −0.20。
  2. 挑站位（sp_select.py，规则同 ScaleBFM：按压看直接发命令指尖误差中位数最小，书架看直接发命令成功最多；只看直接发命令）。
  3. 开发局复核：选中站位上 A、RD、RDT 各 30 局；A 必须和扫描的同一站位逐局相同。
  4. 测试局：选中站位上 A、RD、RDT 各 60 局，冻结副本。
  5. 评估：每个场景三组成功数、精确 McNemar（按 level、index 配对），和旧站位逐局配对比较。

## 假设

按直接发命令挑的站位对 SONIC 同样有帮助；修正指尖相对直接发命令的提升在钢琴、按钮上保持显著；书架上 SONIC 的自身模型误差大（约 4 cm），换站位不一定能扭转。

## 预测（启动前写，首次启动后锁定）

- 至少两个场景的站位变；扩大网格后，至少一个场景的选点不在新网格的边上。
- 测试局（60 局）：钢琴 A 3–15、RDT 50–60；按钮 A 5–15、RDT 20–35；书架 A 35–50、RDT 28–45。
- 判据 1：钢琴、按钮成立，书架不成立。

## 判据（运行前写定）

1. 每个场景：RDT − A ≥ +10 且精确 McNemar p < 0.05 → 该场景修正指尖胜过直接发命令。
2. 描述：和旧站位逐局配对比较（A、RDT 各自），报多 / 少 / p。
3. 开发复核里 A 和扫描的同一站位逐局不同 → 先查，测试局的数不报。
- 结果报给用户；报告里 SONIC 原地开始那一列换不换成新站位，问用户再定。

## 预测修订

## 结果（贴原始输出，不转述）

- 2026-11-30 16:58:21–18:41:29 UTC。run.log 里扫描 60 个、开发 9 个、测试 9 个运行全部 exit 0，eval exit 0；冻结副本核对通过。`outputs/targeted_stancepick_sonic_20261130/`（run.log、sweep/、select.txt、chosen.json、dev/、test/、test/eval.txt）。
- 扫描和挑选（`select.txt`）：

```
== PianoPress (current (0.28, -0.05))
  stand 0.24 side -0.17: A 45 s 18/30, fingertip miss median 2.51 cm, palm median 1.94 cm, fell 0
  stand 0.24 side -0.11: A 45 s 13/30, fingertip miss median 2.66 cm, palm median 2.04 cm, fell 0
  stand 0.24 side -0.05: A 45 s  5/30, fingertip miss median 3.39 cm, palm median 2.13 cm, fell 0
  stand 0.24 side +0.01: A 45 s  0/30, fingertip miss median 5.21 cm, palm median 3.04 cm, fell 0
  stand 0.28 side -0.17: A 45 s 18/30, fingertip miss median 2.54 cm, palm median 1.69 cm, fell 0
  stand 0.28 side -0.11: A 45 s 10/30, fingertip miss median 2.37 cm, palm median 1.78 cm, fell 0 <- chosen
  stand 0.28 side -0.05: A 45 s  2/30, fingertip miss median 3.76 cm, palm median 2.11 cm, fell 0
  stand 0.28 side +0.01: A 45 s  1/30, fingertip miss median 4.33 cm, palm median 2.76 cm, fell 0
  stand 0.32 side -0.17: A 45 s 10/30, fingertip miss median 2.68 cm, palm median 1.84 cm, fell 0
  stand 0.32 side -0.11: A 45 s  2/30, fingertip miss median 3.07 cm, palm median 2.02 cm, fell 0
  stand 0.32 side -0.05: A 45 s  2/30, fingertip miss median 3.56 cm, palm median 2.11 cm, fell 0
  stand 0.32 side +0.01: A 45 s  0/30, fingertip miss median 3.99 cm, palm median 2.80 cm, fell 0
  stand 0.36 side -0.17: A 45 s  3/30, fingertip miss median 2.70 cm, palm median 1.88 cm, fell 0
  stand 0.36 side -0.11: A 45 s  4/30, fingertip miss median 3.19 cm, palm median 2.12 cm, fell 0
  stand 0.36 side -0.05: A 45 s  3/30, fingertip miss median 3.21 cm, palm median 2.35 cm, fell 0
  stand 0.36 side +0.01: A 45 s  0/30, fingertip miss median 3.58 cm, palm median 2.92 cm, fell 0
  stand 0.40 side -0.17: A 45 s  1/30, fingertip miss median 3.18 cm, palm median 2.26 cm, fell 0
  stand 0.40 side -0.11: A 45 s  3/30, fingertip miss median 3.41 cm, palm median 2.59 cm, fell 0
  stand 0.40 side -0.05: A 45 s  0/30, fingertip miss median 3.57 cm, palm median 3.05 cm, fell 0
  stand 0.40 side +0.01: A 45 s  0/30, fingertip miss median 3.82 cm, palm median 3.05 cm, fell 0
== ButtonPress (current (0.3, -0.2))
  stand 0.26 side -0.32: A 45 s  3/30, fingertip miss median 4.39 cm, palm median 2.83 cm, fell 0
  stand 0.26 side -0.26: A 45 s  5/30, fingertip miss median 3.88 cm, palm median 2.61 cm, fell 0
  stand 0.26 side -0.20: A 45 s  2/30, fingertip miss median 4.30 cm, palm median 2.47 cm, fell 0
  stand 0.26 side -0.14: A 45 s  2/30, fingertip miss median 4.97 cm, palm median 2.71 cm, fell 0
  stand 0.30 side -0.32: A 45 s  0/30, fingertip miss median 4.18 cm, palm median 2.69 cm, fell 0
  stand 0.30 side -0.26: A 45 s  2/30, fingertip miss median 3.47 cm, palm median 2.27 cm, fell 0
  stand 0.30 side -0.20: A 45 s  2/30, fingertip miss median 3.89 cm, palm median 2.36 cm, fell 0
  stand 0.30 side -0.14: A 45 s  2/30, fingertip miss median 4.82 cm, palm median 2.31 cm, fell 0
  stand 0.34 side -0.32: A 45 s  0/30, fingertip miss median 4.82 cm, palm median 3.21 cm, fell 0
  stand 0.34 side -0.26: A 45 s  1/30, fingertip miss median 4.06 cm, palm median 2.39 cm, fell 0
  stand 0.34 side -0.20: A 45 s  3/30, fingertip miss median 4.08 cm, palm median 1.92 cm, fell 0
  stand 0.34 side -0.14: A 45 s  2/30, fingertip miss median 4.07 cm, palm median 2.18 cm, fell 0
  stand 0.38 side -0.32: A 45 s  0/30, fingertip miss median 4.50 cm, palm median 3.23 cm, fell 0
  stand 0.38 side -0.26: A 45 s  1/30, fingertip miss median 4.23 cm, palm median 2.53 cm, fell 0
  stand 0.38 side -0.20: A 45 s  3/30, fingertip miss median 3.41 cm, palm median 2.12 cm, fell 0
  stand 0.38 side -0.14: A 45 s  3/30, fingertip miss median 3.47 cm, palm median 2.20 cm, fell 0
  stand 0.42 side -0.32: A 45 s  1/30, fingertip miss median 5.07 cm, palm median 4.01 cm, fell 0
  stand 0.42 side -0.26: A 45 s  1/30, fingertip miss median 3.33 cm, palm median 2.53 cm, fell 0 <- chosen
  stand 0.42 side -0.20: A 45 s  2/30, fingertip miss median 3.68 cm, palm median 2.57 cm, fell 0
  stand 0.42 side -0.14: A 45 s  3/30, fingertip miss median 3.73 cm, palm median 2.45 cm, fell 0
== ShelfPick (current (0.3, -0.2))
  stand 0.26 side -0.32: A 45 s 11/30, fingertip miss median - cm, palm median 4.23 cm, fell 0
  stand 0.26 side -0.26: A 45 s 19/30, fingertip miss median - cm, palm median 3.18 cm, fell 0
  stand 0.26 side -0.20: A 45 s 20/30, fingertip miss median - cm, palm median 3.72 cm, fell 0
  stand 0.26 side -0.14: A 45 s 18/30, fingertip miss median - cm, palm median 6.04 cm, fell 0
  stand 0.30 side -0.32: A 45 s 16/30, fingertip miss median - cm, palm median 4.23 cm, fell 0
  stand 0.30 side -0.26: A 45 s 18/30, fingertip miss median - cm, palm median 3.29 cm, fell 0
  stand 0.30 side -0.20: A 45 s 18/30, fingertip miss median - cm, palm median 3.72 cm, fell 0
  stand 0.30 side -0.14: A 45 s 18/30, fingertip miss median - cm, palm median 6.15 cm, fell 0
  stand 0.34 side -0.32: A 45 s 22/30, fingertip miss median - cm, palm median 3.81 cm, fell 0
  stand 0.34 side -0.26: A 45 s 20/30, fingertip miss median - cm, palm median 3.67 cm, fell 0
  stand 0.34 side -0.20: A 45 s 15/30, fingertip miss median - cm, palm median 4.45 cm, fell 0
  stand 0.34 side -0.14: A 45 s 14/30, fingertip miss median - cm, palm median 6.86 cm, fell 0
  stand 0.38 side -0.32: A 45 s 19/30, fingertip miss median - cm, palm median 4.83 cm, fell 0
  stand 0.38 side -0.26: A 45 s 21/30, fingertip miss median - cm, palm median 3.74 cm, fell 0
  stand 0.38 side -0.20: A 45 s 17/30, fingertip miss median - cm, palm median 4.69 cm, fell 0
  stand 0.38 side -0.14: A 45 s 17/30, fingertip miss median - cm, palm median 6.22 cm, fell 0
  stand 0.42 side -0.32: A 45 s 19/30, fingertip miss median - cm, palm median 5.53 cm, fell 0
  stand 0.42 side -0.26: A 45 s 20/30, fingertip miss median - cm, palm median 4.77 cm, fell 0
  stand 0.42 side -0.20: A 45 s 23/30, fingertip miss median - cm, palm median 4.53 cm, fell 0 <- chosen
  stand 0.42 side -0.14: A 45 s 20/30, fingertip miss median - cm, palm median 3.83 cm, fell 0
{"PianoPress": {"stand": 0.28, "side": -0.11}, "ButtonPress": {"stand": 0.42, "side": -0.26}, "ShelfPick": {"stand": 0.42, "side": -0.2}}
```

- 开发复核（rows 直接算）：选中站位上开发局 A 和扫描里同一站位的 A 逐局相同（三个场景都是 0 局不同）；开发局成功 A / RD / RDT：钢琴 10 / 26 / 28，按钮 1 / 14 / 12，书架 23 / 22 / 22（30 局）。
- 测试局（`test/eval.txt`）：

```
== PianoPress: stance {'stand': 0.28, 'side': -0.11}; rows A 60, RD 60, RDT 60; same episodes True
   success: A 14/60, RD 55/60, RDT 57/60
   RDT vs A: RDT only 43, A only 0, diff +43, exact McNemar p 2.274e-13
   RD vs A: RD only 41, A only 0, diff +41, exact McNemar p 9.095e-13
   RDT vs RD: RDT only 5, RD only 3, diff +2, exact McNemar p 0.7266
   level 0 (n 30): A 3, RD 25, RDT 27
   level 1 (n 30): A 11, RD 30, RDT 30
   wrong presses: A 0, RD 5, RDT 3
   fell: A 0, RD 0, RDT 0
   earlier, start-at-stance (targeted_stance): A 6/60, RD 49/60, RDT 60/60
     paired A this stance vs start-at-stance (targeted_stance): this only 12, earlier only 4, exact McNemar p 0.07681
     paired RDT this stance vs start-at-stance (targeted_stance): this only 0, earlier only 3, exact McNemar p 0.25
   criterion (RDT - A >= +10 and p < 0.05): True
== ButtonPress: stance {'stand': 0.42, 'side': -0.26}; rows A 60, RD 60, RDT 60; same episodes True
   success: A 5/60, RD 27/60, RDT 23/60
   RDT vs A: RDT only 18, A only 0, diff +18, exact McNemar p 7.629e-06
   RD vs A: RD only 22, A only 0, diff +22, exact McNemar p 4.768e-07
   RDT vs RD: RDT only 6, RD only 10, diff -4, exact McNemar p 0.4545
   level 0 (n 20): A 0, RD 4, RDT 3
   level 1 (n 20): A 0, RD 10, RDT 6
   level 2 (n 20): A 5, RD 13, RDT 14
   wrong presses: A 0, RD 0, RDT 0
   fell: A 0, RD 0, RDT 0
   earlier, start-at-stance (targeted_stance): A 7/60, RD 11/60, RDT 24/60
     paired A this stance vs start-at-stance (targeted_stance): this only 4, earlier only 6, exact McNemar p 0.7539
     paired RDT this stance vs start-at-stance (targeted_stance): this only 15, earlier only 16, exact McNemar p 1
   criterion (RDT - A >= +10 and p < 0.05): True
== ShelfPick: stance {'stand': 0.42, 'side': -0.2}; rows A 60, RD 60, RDT 60; same episodes True
   success: A 40/60, RD 42/60, RDT 39/60
   RDT vs A: RDT only 7, A only 8, diff -1, exact McNemar p 1
   RD vs A: RD only 5, A only 3, diff +2, exact McNemar p 0.7266
   RDT vs RD: RDT only 6, RD only 9, diff -3, exact McNemar p 0.6072
   level 0 (n 20): A 7, RD 7, RDT 8
   level 1 (n 20): A 18, RD 20, RDT 18
   level 2 (n 20): A 15, RD 15, RDT 13
   fell: A 0, RD 0, RDT 0
   earlier, start-at-stance (targeted_stance): A 39/60, RD 29/60, RDT 31/60
     paired A this stance vs start-at-stance (targeted_stance): this only 11, earlier only 10, exact McNemar p 1
     paired RDT this stance vs start-at-stance (targeted_stance): this only 13, earlier only 5, exact McNemar p 0.09625
   criterion (RDT - A >= +10 and p < 0.05): False
```

预测对照：至少两个场景站位改变（成立，三个都变了）；至少一个选点不在网格边上（成立：钢琴 0.28 / −0.11 在网格内部；按钮、书架的站距 0.42 在新网格的最外圈）；测试局钢琴 A 14（3–15 内）、RDT 57（50–60 内）；按钮 A 5（5–15 内）、RDT 23（20–35 内）；书架 A 40（35–50 内）、RDT 39（28–45 内）；判据 1 钢琴、按钮成立、书架不成立（和预测一致）。

## 意外

- 预测全部落在区间内。
- 书架上 SONIC 不再"帮倒忙"：旧站位 RDT 31 对 A 39（少 8），新站位 39 对 40（少 1）；RDT 新旧配对 13 : 5（p 0.096）。
- 按钮上修手掌（27）比修指尖（23）还多，差别不显著（p 0.45）；钢琴上修手掌 55、修指尖 57 也差不多——SONIC 上修手掌已经很有用，和 ScaleBFM（修手掌几乎没用）不同。
- 按钮、书架的选点仍在站距的最外圈（0.42 m）；钢琴的选点在网格内部，站距没变、只往侧边挪了 6 cm。

## 结论与下一步

- 判据 1：钢琴 RDT 57 对 A 14（多 43、少 0，p 2.3e-13）成立；按钮 23 对 5（多 18、少 0，p 7.6e-06）成立；书架 39 对 40（多 7、少 8，p 1）不成立。
- 描述（新旧站位逐局配对）：A——钢琴 12 : 4（p 0.077）、按钮 4 : 6、书架 11 : 10；RDT——钢琴 0 : 3、按钮 15 : 16、书架 13 : 5（p 0.096）。换站位对 SONIC 的影响都不显著。
- 证据强度：每个场景一次运行、60 个测试局；SONIC 这批测试局第二次跑；站位只按开发局的直接发命令挑。
- 其他解释：SONIC 书架上的不成立和它自身模型在书架上的误差大（约 4 cm）有关（targeted_stance 的诊断），换站位改变不了。
- 四类陷阱：挑站位只看开发局的直接发命令；判据事先定；三组都报；网格外圈的问题写明。
- 复核后收窄（2026-11-30）：
  - 判据 1 成立（差值很大，复核重算一致）。
  - "换站位对 SONIC 影响不显著"改为"每格 60 局没有检出显著差别"：钢琴 A 12 : 4（p 0.077）、书架 RDT 13 : 5（p 0.096）都指向有影响；九个配对比较没做多重比较校正，也没做站位 × 组别的交互检验；书架 RD 29 → 42 没做配对检验。
  - "书架不再帮倒忙"不能说：点估计从 −8 变 −1，但两者之间没有显著差别，区间仍覆盖 −10 以上。
  - 钢琴的挑选规则（指尖误差最小）选中了直接发命令只成 10 / 30 的站位，邻近站位（左右 −0.17）有 18 / 30、误差只大 0.13–0.17 cm；选中一个对基线偏弱的站位会抬高 RDT − A（按开发局比例估，换到 −0.17 时差值可能从 +43 降到 +25 左右，仍显著，没跑）。
  - 按钮 20 个站位上直接发命令都只有 0–5 / 30，选点是在噪声里挑的；书架是在 20 个站位里取直接发命令最多的，开发局 23 / 30 到测试局回落到 40 / 60（赢家诅咒）。按钮、书架的选点在最外圈，网格仍没包住最优点。
- 下一步问用户：报告里 SONIC 原地开始那一列换不换成新站位。
- 用户决定（2026-12-01）：报告里原地开始那一列换成新站位（ScaleBFM 11-30，SONIC 12-01），已更新汇总报告（版本 4、5），复核指出的限制写进了报告的"要和结果一起说的"。

## 独立复核

- 2026-11-30 独立子代理（只读），判定：证据不足（判据 1 成立；两句结论已收窄）。报告原文 `outputs/targeted_stancepick_sonic_20261130/review.md`，原样贴在下面：

> # 独立复核：targeted_stancepick_sonic_20261130
> 
> **1. 重算**
> - 选点：重算钢琴扫描，最小指尖误差中位数为 2.373 cm，站位 (0.28, -0.11)，与 chosen.json 一致。第二名 2.507 cm，差 0.13 cm，大于 0.05 cm 的平手容差，所以规则确实选它。按钮、书架的选点与 select.txt 一致。sp_select.py 只读 `*_A.jsonl`，对 RD 和 RDT 盲，属实。
> - 测试成功数全部与 eval.txt 一致。钢琴 A/RD/RDT 为 14/55/57，按钮 5/27/23，书架 40/42/39。各行的 stand 和 side_off 字段都是所选站位，60 局，按 (level, index) 对齐。
> - McNemar 重算一致：钢琴 RDT 对 A 为 43:0，p 2.3e-13；按钮 18:0，p 7.6e-6；书架 7:8，p 1。
> - 旧站位 A 为 6、7、39 局，站位字段为旧值。
> - 冻结副本：CODE_MD5 共 1706 行，其 md5 为 0a5b939a…，与记录相符；用 `md5sum -c` 校验 asrun/repo 无报错。
> - sp_one_sonic.sh 与 tg_test_dex1_sonic_stance.sh 只差站位参数化。
> 
> **2. 陷阱**
> - 钢琴的选点规则不合理，但不影响判据 1。规则用指尖误差中位数，而成功率与它不同步：所选点 A 10/30，邻点 (0.28, -0.17) 和 (0.24, -0.17) 为 18/30，误差只高 0.13 到 0.17 cm。选中一个 A 偏弱的站位，会抬高 RDT − A 的差。钢琴的 A 若换成 -0.17，差大约从 +43 缩到 +25 左右。我没有跑这个站位，只是按开发局比例估的，所以这是推测。该差仍会显著，RDT 57 也不依赖站位。判据 1 不受影响，但「钢琴站位有利于直接发命令」没有证据。
> - 外圈选点：按钮站距 0.42 和书架站距 0.42 在站距最外圈，钢琴 side -0.17 的邻点也在外圈。网格没有包住最优点，「站位合适」无从谈起。
> - 按钮：20 个站位的 A 都只有 0 到 5/30，按钮和钢琴不同，选点是在噪声里挑的。所选点 A 为 1/30，开发局 RDT 12 比 RD 14 差。
> - 书架：在 20 个站位里取 A 最大，这是赢家诅咒。开发局 23/30，测试局 40/60，回落到 67%，而且 A 与旧站位持平（40 对 39）。
> - 公平性：A 的选点按 A 挑，修正臂没有这个待遇，对 A 的比较偏严。但比较的是同一站位，所以公平。
> - 未报告：没有对「站位 × 臂」的交互做检验。RDT 对旧站位 13:5（p 0.096），RD 书架旧 29 对新 42，没有配对检验。开发局 RD 数字报了，但没有分析。九个配对 p 没有多重比较校正。
> 
> **3. 对结论的判断**
> - 判据 1：钢琴、按钮成立，书架不成立。成立，且不依赖站位选择，差值太大，在任何站位下都会成立。
> - 「换站位对 SONIC 无显著影响」：证据不足。每格 n=60，配对 p 在 0.08 到 1 之间，是没有检出，不是没有影响。钢琴 A 的 12:4（p 0.077）、书架 RDT 的 13:5（p 0.096）都指向有影响。
> - 「书架不再帮倒忙」：只有点估计 -1，95% 区间覆盖 -10 以上；旧站位 -8 与新站位 -1 之间没有显著差，因此无法说换站位消除了伤害。
> 
> **可推翻关键结论的实验**
> 1. 在书架固定站位 (0.30, -0.20)，用新的 60 局（开发局 30 到 59，测试局未用）重跑 A 与 RDT。若 RDT 少于 A 达 7 局以上，则「不再有害」被推翻。
> 2. 钢琴在 (0.28, -0.17) 与 (0.24, -0.17) 重测 A 与 RDT，看差值是否降到 +10 以下。能否推翻判据 1 的钢琴项。
> 3. 把网格往站距 0.46、0.50 外扩一圈，看按钮、书架的选点是否仍在最外圈。
> 
> **4. 判决：证据不足。** 判据 1 的三项数字准确，冻结副本合规，选点盲于 RD/RDT 属实。但「站位无显著效应」「书架不再有害」两句写得比 n=60、p 0.1 的证据强，且选点落在外圈、钢琴选了 A 偏弱的点。

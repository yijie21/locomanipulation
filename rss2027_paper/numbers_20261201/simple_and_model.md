# SIMPLE timing, self-model arms and model accuracy: verbatim number extraction

Source directory: /home/yijie/research-notebook/experiments/ (file names below are relative to it). Quotes are verbatim from the notes (Chinese kept). Tags: CORRECTED = corrected value (its superseded original is listed in the row above it, tagged ORIGINAL); CONFLICT = same quantity, different numbers in the sources. No values were computed.

| item | value | file:line | verbatim quote |
|---|---|---|---|
| 1.1 U row definition | U = R_D (every reach through model D) plus route rule | selfmodel_unified_20261127.md:34 | `| U | 统一规则 | R_D | 现在的 |` |
| 1.2 U rule, route condition | route only if the straight reference collides and cuRobo gives a route | selfmodel_unified_20261127.md:20 | "会撞、并且 cuRobo 规划得出路线，就绕行，路线终点按 D 平移（J_D），进入段仍走 R_D；否则直线 R_D" |
| 1.3 U rule, every command | every command goes through D | selfmodel_unified_20261127.md:19 | "每一下命令都经 D 反解（R_D）" |
| 1.4 route tasks, round 1 | TabletopGrasp only: blocked 30, U routed 30; other three tasks 0 | selfmodel_unified_20261127.md:177-180 | "TabletopGrasp : blocked 30 [0, 1, 2, ...]; U routed 30 [0, 1, 2, ...]" |
| 1.5 route tasks, F1 round | same as round 1 (TabletopGrasp 30 / 30 blocked and routed) | selfmodel_unified_f1_20261128.md:59 | "TabletopGrasp : blocked 30 [0, 1, 2, ...]; U routed 30 [0, 1, 2, ...]" |
| 1.6 route tasks, SONIC | TabletopGrasp blocked 19, routed 19; BendPick blocked 1, routed 0 | selfmodel_unified_sonic_20261128.md:150-151 | "BendPick      : blocked 1 [29]; U routed 0 []" |
| 1.7 route in W12 round | TabletopGrasp blocked-case episodes use joint route, others straight | selfmodel_unified_w12_test_20261130.md:23 | "TabletopGrasp 判挡局走关节路线，`--joint`，其余直伸" |
| 2.1 W12 XMovePick | AW12 45 s 28 / official 28; UW12 45 s 30 / official 30 | selfmodel_unified_w12_test_20261130.md:72 | "XMovePick     : AF1 28 / 28, UF1 30 / 30, AW12 28 / 28, UW12 30 / 30" |
| 2.2 W12 XMoveBendPick | AW12 24 / 24; UW12 30 / 30 | selfmodel_unified_w12_test_20261130.md:73 | "XMoveBendPick : AF1 27 / 27, UF1 30 / 30, AW12 24 / 24, UW12 30 / 30" |
| 2.3 W12 BendPick | AW12 10 / 10; UW12 30 / 30 | selfmodel_unified_w12_test_20261130.md:74 | "BendPick      : AF1 10 / 0, UF1 30 / 0, AW12 10 / 10, UW12 30 / 30" |
| 2.4 W12 TabletopGrasp | AW12 18 / 18; UW12 30 / 30 | selfmodel_unified_w12_test_20261130.md:75 | "TabletopGrasp : AF1 18 / 18, UF1 30 / 30, AW12 18 / 18, UW12 30 / 30" |
| 2.5 W12 totals | AW12 80 / 80; UW12 120 / 120 (45 s / official) | selfmodel_unified_w12_test_20261130.md:76 | "all four      : AF1 83 / 73, UF1 120 / 90, AW12 80 / 80, UW12 120 / 120" |
| 2.6 W12 main paired, official | UW12 vs AW12, +33.3 pp [+20.8, +46.7] by layout; sign test p 1.526e-05; McNemar p 1.819e-12 (episodes +40 / -0) | selfmodel_unified_w12_test_20261130.md:86 | "official all four: 120 / 120 vs 80 / 120 (+33.3 pp [+20.8, +46.7] by layout); layouts + 17 / - 0 of 40, sign test p 1.526e-05" |
| 2.7 W12 main paired, 45 s | UW12 vs AW12, +33.3 pp; sign test p 1.526e-05 | selfmodel_unified_w12_test_20261130.md:78 | "MAIN UW12 vs AW12    45 s     all four: 120 / 120 vs 80 / 120 (+33.3 pp [+20.8, +46.7] by layout)" |
| 2.8 W12 paired XMovePick, official | +6.7 pp; layouts +1 / -0 of 10; sign test p 1; McNemar p 0.5 | selfmodel_unified_w12_test_20261130.md:87 | "official XMovePick: 30 / 30 vs 28 / 30 (+6.7 pp [+0.0, +20.0] by layout); layouts + 1 / - 0 of 10, sign test p 1" |
| 2.9 W12 paired XMoveBendPick, official | +20.0 pp; sign test p 0.125; McNemar p 0.03125 | selfmodel_unified_w12_test_20261130.md:88 | "official XMoveBendPick: 30 / 30 vs 24 / 30 (+20.0 pp [+6.6, +36.7] by layout); layouts + 4 / - 0 of 10, sign test p 0.125" |
| 2.10 W12 paired BendPick, official | +66.7 pp; sign test p 0.007812; McNemar p 1.907e-06 | selfmodel_unified_w12_test_20261130.md:89 | "official BendPick: 30 / 30 vs 10 / 30 (+66.7 pp [+40.0, +90.0] by layout); layouts + 8 / - 0 of 10, sign test p 0.007812" |
| 2.11 W12 paired TabletopGrasp, official | +40.0 pp; sign test p 0.125; McNemar p 0.0004883 | selfmodel_unified_w12_test_20261130.md:90 | "official TabletopGrasp: 30 / 30 vs 18 / 30 (+40.0 pp [+10.0, +70.0] by layout); layouts + 4 / - 0 of 10, sign test p 0.125" |
| 2.12 W12 UW12 vs UF1, official | +25.0 pp; sign test p 0.001953 | selfmodel_unified_w12_test_20261130.md:91 | "UW12 vs UF1          official all four: 120 / 120 vs 90 / 120 (+25.0 pp [+12.5, +37.5] by layout)" |
| 2.13 W12 AW12 vs AF1, official | +5.8 pp; sign test p 0.4531 | selfmodel_unified_w12_test_20261130.md:92 | "AW12 vs AF1          official all four: 80 / 120 vs 73 / 120 (+5.8 pp [-2.5, +15.0] by layout)" |
| 2.14 W12 criterion C1 | True (+40, p 1.526e-05) | selfmodel_unified_w12_test_20261130.md:109 | "C1 official UW12 - AW12 >= +8 and layout sign test p < 0.05: True (+40, p 1.526e-05)" |
| 2.15 W12 criterion C2 | True (+0.130, +0.108 cm) | selfmodel_unified_w12_test_20261130.md:110 | "C2 crouch D entry error UW12 - UF1, mean and median <= +0.5 cm: True (+0.130, +0.108)" |
| 2.16 W12 criterion C3 | FAILED (False) | selfmodel_unified_w12_test_20261130.md:111 | "C3 no task loses more than 1 at 45 s (UW12 vs UF1, AW12 vs AF1): False" |
| 2.17 W12 C3 why (count) | XMoveBendPick: UW12 30 vs UF1 30, AW12 24 vs AF1 27 -> REGRESS | selfmodel_unified_w12_test_20261130.md:96 | "XMoveBendPick : UW12 30 vs UF1 30, AW12 24 vs AF1 27 -> REGRESS" |
| 2.18 W12 C3 why (cause) | the 3 AW12 losses are contact with the table during the grasp phase | selfmodel_unified_w12_test_20261130.md:116 | "AW12 丢的 3 局是 1_8、2_2、2_8，都是合手阶段碰桌" |
| 2.19 W12 criterion C4 | True | selfmodel_unified_w12_test_20261130.md:112 | "C4 AF1 and UF1 equal 2026-11-28's rows: True" |
| 2.20 W12 main-table decision | recorded user decision to report 120 (deviates from the registered rule; not a number correction) | selfmodel_unified_w12_test_20261130.md:134 | "用户决定（2026-11-30）：要报 120。" |
| 3.1 F1 XMovePick | 45 s: AF1 28, UF1 30; official: AF1 28, UF1 30 | selfmodel_unified_f1_20261128.md:64, :70 | "XMovePick     : A 28, AL 28, RD 30, U 30, AF 28, UF 30" |
| 3.2 F1 XMoveBendPick | 45 s: AF1 27, UF1 30; official: AF1 27, UF1 30 | selfmodel_unified_f1_20261128.md:65, :71 | "XMoveBendPick : A 27, AL 27, RD 30, U 30, AF 27, UF 30" |
| 3.3 F1 BendPick | 45 s: AF1 10, UF1 30; official: AF1 0, UF1 0 | selfmodel_unified_f1_20261128.md:66, :72 | "BendPick      : A 0, AL 0, RD 0, U 0, AF 0, UF 0" |
| 3.4 F1 TabletopGrasp | 45 s: AF1 18, UF1 30; official: AF1 18, UF1 30 | selfmodel_unified_f1_20261128.md:67, :73 | "TabletopGrasp : A 18, AL 18, RD 15, U 30, AF 18, UF 30" |
| 3.5 F1 totals, 45 s | AF1 83 / 120; UF1 120 / 120 | selfmodel_unified_f1_20261128.md:68 | "all four      : A 83/120, AL 83/120, RD 105/120, U 120/120, AF 83/120, UF 120/120" |
| 3.6 F1 totals, official | AF1 73 / 120; UF1 90 / 120 | selfmodel_unified_f1_20261128.md:74 | "all four      : A 73/120, AL 73/120, RD 75/120, U 76/120, AF 73/120, UF 90/120" |
| 3.7 F1 main paired, official | UF1 vs AF1, +14.2 pp [+5.0, +25.0] by layout; sign test p 0.01562; McNemar p 1.526e-05 (episodes +17 / -0) | selfmodel_unified_f1_20261128.md:86 | "MAIN UF vs AF        official all four: 90 / 120 vs 73 / 120 (+14.2 pp [+5.0, +25.0] by layout); layouts + 7 / - 0 of 40, sign test p 0.01562" |
| 3.8 F1 main paired, 45 s | UF1 vs AF1, +30.8 pp [+18.3, +44.2]; sign test p 6.104e-05; McNemar p 1.455e-11 | selfmodel_unified_f1_20261128.md:76 | "MAIN UF vs AF        45 s     all four: 120 / 120 vs 83 / 120 (+30.8 pp [+18.3, +44.2] by layout)" |
| 3.9 F1 TabletopGrasp, official paired | +40.0 pp; sign test p 0.125; McNemar p 0.0004883 | selfmodel_unified_f1_20261128.md:87 | "MAIN UF vs AF        official TabletopGrasp: 30 / 30 vs 18 / 30 (+40.0 pp [+10.0, +70.0] by layout)" |
| 3.10 F1 official gain by task | +17 = TabletopGrasp +12, XMoveBendPick +3, XMovePick +2 (from review) | selfmodel_unified_f1_20261128.md:134 | "官方时限 +17 = TabletopGrasp +12、XMoveBendPick +3、XMovePick +2" |
| 3.11 F1 criterion 1 | passed: UF1 90 vs AF1 73, +17 | selfmodel_unified_f1_20261128.md:127 | "判据 1 成立：官方时限 UF1 90 对 AF1 73，+17" |
| 4.1 compute time per episode or reach | NOT FOUND (no number in any of the five unified files) | selfmodel_unified_20261127.md:58 | rule only: "墙钟加上计算时间的数另报，不作判据" |
| 4.2 simulation paused during self-model compute | yes (stated rule) | selfmodel_unified_20261127.md:58 | "时限口径不变：仿真时间，计算时仿真暂停。" |
| 4.3 counts toward official limit | no; official limit is simulation time | selfmodel_unified_20261127.md:58 | "时限口径不变：仿真时间" |
| 4.4 success numbers counting compute time | NOT FOUND (said to be reported separately; no number present) | selfmodel_unified_20261127.md:58 | "墙钟加上计算时间的数另报，不作判据" |
| 5.1 BendPickTeleop official 16 s | A 22 / 30, RD2 30 / 30, diff +8 (RD2 only 8, A only 0); exact McNemar p 0.007812 | simple_newtasks_20261129.md:70 | "success_official: A 22/30, RD2 30/30, diff +8; RD2 only 8, A only 0, exact McNemar p 0.007812" |
| 5.2 BendPickTeleop 45 s | A 22 / 30, RD2 30 / 30; exact McNemar p 0.007812 | simple_newtasks_20261129.md:71 | "success_45: A 22/30, RD2 30/30, diff +8; RD2 only 8, A only 0, exact McNemar p 0.007812" |
| 5.3 BendPickTeleop time limit | 16 s (800 steps) | simple_newtasks_20261129.md:8 | "桌子 0.4 m、目标远 3–5 cm、官方时限 16 s（800 步）" |
| 5.4 BendPickTeleop by level (official) | level 0: A 8, RD2 10; level 1: A 8, RD2 10; level 2: A 6, RD2 10 | simple_newtasks_20261129.md:72-74 | " level 2 official A 6 RD2 10" |
| 5.5 BendPickTeleop palm and time | palm median A 2.43, RD2 0.5 cm; t_success median A 11.86, RD2 12.03 | simple_newtasks_20261129.md:75 | "palm median cm A 2.43 RD2 0.5 | fell A 0 RD2 0 | t_success median A 11.86 RD2 12.030000000000001" |
| 5.6 BendPickTeleop dev (not test) | dev official 16 s: A 8 / 10, RD2 10 / 10 | simple_newtasks_20261129.md:37 | "官方 16 s：A 8 / 10（成功时刻 11.3–12.9 s），RD2 10 / 10" |
| 5.7 BendPickAndPlaceTeleop | no test run; dev only (45 s A 10, RD2 10; official A 3, RD2 1) | simple_newtasks_20261129.md:44, :30 | "官方 16 s A 3、RD2 1" ; "按推荐来，停掉这个任务" |
| 6.1 SONIC XMovePick | 45 s: A 7, AF1 8, UF1 2; official: A 7, AF1 8, UF1 2 | selfmodel_unified_sonic_20261128.md:156, :162 | "XMovePick     : A 7, AL 7, RD 4, U 4, AF 8, UF 2" |
| 6.2 SONIC XMoveBendPick | 45 s: A 4, AF1 3, UF1 6; official: same | selfmodel_unified_sonic_20261128.md:157, :163 | "XMoveBendPick : A 4, AL 4, RD 5, U 5, AF 3, UF 6" |
| 6.3 SONIC BendPick | 45 s: A 10, AF1 9, UF1 17; official: A 0, AF1 0, UF1 0 | selfmodel_unified_sonic_20261128.md:158, :164 | "BendPick      : A 0, AL 0, RD 0, U 0, AF 0, UF 0" |
| 6.4 SONIC TabletopGrasp | 45 s: A 12, AF1 10, UF1 16; official: A 12, AF1 10, UF1 11 | selfmodel_unified_sonic_20261128.md:159, :165 | "TabletopGrasp : A 12, AL 12, RD 5, U 8, AF 10, UF 11" |
| 6.5 SONIC totals | 45 s: A 33, AF1 30, UF1 41; official: A 23, AF1 21, UF1 19 | selfmodel_unified_sonic_20261128.md:160, :166 | "all four      : A 23/120, AL 23/120, RD 14/120, U 17/120, AF 21/120, UF 19/120" |
| 6.6 SONIC main paired, 45 s | UF1 vs AF1: 41 vs 30, +9.2 pp [-4.2, +21.7]; sign test p 0.3269; McNemar p 0.1173 (episodes +26 / -15) | selfmodel_unified_sonic_20261128.md:168 | "MAIN UF vs AF        45 s     all four: 41 / 120 vs 30 / 120 (+9.2 pp [-4.2, +21.7] by layout)" |
| 6.7 SONIC main paired, official | UF1 vs AF1: 19 vs 21, -1.7 pp; sign test p 1; McNemar p 0.8506 | selfmodel_unified_sonic_20261128.md:178 | "MAIN UF vs AF        official all four: 19 / 120 vs 21 / 120 (-1.7 pp [-11.7, +8.3] by layout)" |
| 6.8 SONIC fallback U vs A, 45 s | 42 vs 33, +7.5 pp; sign test p 0.2295; McNemar p 0.1877 | selfmodel_unified_sonic_20261128.md:170 | "U vs A               45 s     all four: 42 / 120 vs 33 / 120 (+7.5 pp [-3.4, +18.3] by layout)" |
| 6.9 SONIC criterion 1 | not proven: +11, 26 wins / 15 losses, p 0.117 | selfmodel_unified_sonic_20261128.md:230 | "判据 1（主判据，45 s UF1 − AF1）不成立：41 对 30，+11 局" |
| 6.10 SONIC criterion 4 (speed) | failed: AF1 30 vs A 33 | selfmodel_unified_sonic_20261128.md:232 | "AF1 30 对 A 33，少 3 局（> 2）→ **提速判失败**" |
| 6.11 SONIC gate, in range | RD 35.4 %, U 36.7 %, UF1 36.7 % (of 240 reaches); gate not triggered | selfmodel_unified_sonic_20261128.md:217-219, :234 | "U: 240 reaches, in range 36.7 % (kept 240), D median 4.149 cm" |
| 6.12 SONIC gate, per task U | XMovePick 40.0, XMoveBendPick 33.3, BendPick 38.3, TabletopGrasp 35.0 % in range (of 60) | selfmodel_unified_sonic_20261128.md:204-207 | "U   TabletopGrasp : in range 35.0 % of 60 reaches; D error at the label median 5.620 cm" |
| 6.13 SONIC blocked/routed | TabletopGrasp blocked 19, routed 19 | selfmodel_unified_sonic_20261128.md:151 | "TabletopGrasp : blocked 19 [3, 4, 5, ...]; U routed 19 [3, 4, 5, ...]" |
| 6.14 SONIC BendPick depth, ORIGINAL | "最深 2.3 cm" (superseded) | selfmodel_unified_sonic_20261128.md:111 | "没有障碍的两个任务上最深 2.3 cm" |
| 6.15 SONIC BendPick depth, CORRECTED | BendPick deepest 4.03 cm (CORRECTED) | selfmodel_unified_sonic_20261128.md:242 | "BendPick 最深 4.03 cm（按 2.5 cm 阈值仍判挡的那 2 局）" |
| 7.1 ScaleBFM val, vastgpu D (used in U / UF1 arm) | SIMPLE val 1.847 cm [1.749, 1.948] (n 3247, 2375 resets) — CONFLICT with 7.2 and 7.3 | selfmodel_simpledata_vastgpu_20261127.md:108 | "SIMPLE val (data3 val, all, kept): D 1.847 cm [1.749, 1.948] (n 3247, 2375 resets)" — CONFLICT |
| 7.2 ScaleBFM val, 4090 D | SIMPLE val 1.886 cm (n 3252) — CONFLICT | selfmodel_simpledata_20261126.md:478 | "all         : n  235 (120 resets) xfer 0.705 cm [0.504, 0.942] / val 1.886 cm (n 3252)" — CONFLICT |
| 7.3 ScaleBFM val, 4090 D (training log) | best val median 1.856 cm (544.9 s) — CONFLICT with 7.2 | selfmodel_simpledata_20261126.md:382 | "E3_ensemble frac 1.0: best val median 1.856 cm (544.9 s)" — CONFLICT |
| 7.4 ScaleBFM val, D2 (used in BendPickTeleop) | SIMPLE val 1.592 cm [1.505, 1.678] (n 3247); new batch 1.621 cm | selfmodel_simpledata2_vastgpu_20261128.md:67, :69 | "SIMPLE val (data3 val, all, kept): D 1.592 cm [1.505, 1.678] (n 3247, 2375 resets)" |
| 7.5 ScaleBFM real-episode error, U arm, XMovePick | D error at label median 0.514 cm; 100.0 % in range of 60 reaches | selfmodel_unified_20261127.md:233 | "U   XMovePick     : in range 100.0 % of 60 reaches; D error at the label median 0.514 cm" |
| 7.6 ScaleBFM real-episode error, U arm, XMoveBendPick | 0.748 cm; 100.0 % in range of 60 reaches | selfmodel_unified_20261127.md:234 | "U   XMoveBendPick : in range 100.0 % of 60 reaches; D error at the label median 0.748 cm" |
| 7.7 ScaleBFM real-episode error, U arm, BendPick | 1.081 cm; 88.3 % in range of 60 reaches | selfmodel_unified_20261127.md:235 | "U   BendPick      : in range 88.3 % of 60 reaches; D error at the label median 1.081 cm" |
| 7.8 ScaleBFM real-episode error, U arm, TabletopGrasp | 1.509 cm; 95.0 % in range of 60 reaches | selfmodel_unified_20261127.md:236 | "U   TabletopGrasp : in range 95.0 % of 60 reaches; D error at the label median 1.509 cm" |
| 7.9 ScaleBFM real-episode error, UF1 arm, all four tasks | XMovePick 0.548, XMoveBendPick 0.756, BendPick 1.070, TabletopGrasp 1.463 cm (60 reaches each) | selfmodel_unified_f1_20261128.md:112-115 | "UF  XMovePick     : in range 100.0 % of 60 reaches; D error at the label median 0.548 cm" |
| 7.10 RD TabletopGrasp (straight, no route) | D error at label median 14.813 cm; 61.7 % in range | selfmodel_unified_20261127.md:232 | "RD  TabletopGrasp : in range 61.7 % of 60 reaches; D error at the label median 14.813 cm" |
| 7.11 4090 real-episode error, XMovePickTeleop | main settled median 0.36 cm (n 60, 10 layouts) | selfmodel_simpledata_20261126.md:634 | "main settled XMovePickTeleop      n 60 (10 layouts) median 0.36 cm; /SIMPLE val 0.19 [0.17, 0.24]" |
| 7.12 4090 real-episode error, XMoveBendPickTeleop | 0.40 cm (n 60) | selfmodel_simpledata_20261126.md:635 | "main settled XMoveBendPickTeleop  n 60 (10 layouts) median 0.40 cm; /SIMPLE val 0.21 [0.15, 0.26]" |
| 7.13 4090 real-episode error, BendPickMP | 1.07 cm (n 60) | selfmodel_simpledata_20261126.md:636 | "main settled BendPickMP           n 60 (10 layouts) median 1.07 cm; /SIMPLE val 0.57 [0.52, 0.62]" |
| 7.14 4090 real-episode error, TabletopGraspMP | 2.26 cm (n 55; SIMPLE val 1.20 [1.04, 16.02]) | selfmodel_simpledata_20261126.md:637 | "main settled TabletopGraspMP      n 55 (10 layouts) median 2.26 cm; /SIMPLE val 1.20 [1.04, 16.02]" |
| 7.15 4090 direct execution error, same reach segments | direct 4.01 cm (main settled, all) | selfmodel_simpledata_20261126.md:481 | "all         : direct 4.01 / 7.48 = 0.536x [0.496, 0.574]" |
| 7.16 4090 direct, first reach | direct 4.01 cm | selfmodel_simpledata_20261126.md:479 | "first reach : direct 4.01 / 6.50 = 0.618x [0.588, 0.650]" |
| 7.17 4090 segment and episode count | 235 kept segments from 120 resets (of 240) | selfmodel_simpledata_20261126.md:475 | "xfer one-hand segments 240: kept 235 from 120 resets" |
| 7.18 vastgpu D direct error on real reach segments | NOT FOUND (only direct on SIMPLE val: 8.006 cm, see :113) | selfmodel_simpledata_vastgpu_20261127.md:113 | "data3: D on its training resets 0.370 cm, on val 1.847 cm, val / train 4.99; no model (direct) 8.006 cm on val" |
| 8.1 SONIC val, D_S | SIMPLE val 3.487 cm [3.349, 3.644] (n 2219, 1658 resets) — CONFLICT with 8.2 and 8.3 | selfmodel_simplesonicdata_vastgpu_20261128.md:62 | "SIMPLE val (data3 val, all, kept): D 3.487 cm [3.349, 3.644] (n 2219, 1658 resets)" — CONFLICT |
| 8.2 SONIC best val, training log | best val median 3.384 cm (320.0 s) — CONFLICT with 8.1 | selfmodel_simplesonicdata_vastgpu_20261128.md:60 | "E3_ensemble frac 1.0: best val median 3.384 cm (320.0 s)" — CONFLICT |
| 8.3 SONIC val quoted from H20b (11-26) | SIMPLE val 3.517 cm — CONFLICT with 8.1 | selfmodel_simplesonicdata_vastgpu_20261128.md:8 | "D_S 的 SIMPLE val 3.517 cm，frac 1.0 对 0.3 是 0.833" |
| 8.4 SONIC raw vs self-model, position, first reach | direct 11.29 cm -> D 2.76 cm (median, first reach, all starts) | selfmodel_simplesonicdata_vastgpu_20261128.md:86 | "position cm, median: direct 11.29 [10.71, 11.81] | D 2.76 [2.61, 2.92] | D_f0.3 3.29" |
| 8.5 SONIC raw vs self-model, position, first reach in place | direct 11.29 cm -> D 2.76 cm | selfmodel_simplesonicdata_vastgpu_20261128.md:91 | "position cm, median: direct 11.29 [10.77, 11.81] | D 2.76 [2.62, 2.92]" |
| 8.6 SONIC raw vs self-model, position, all reaches | direct 11.73 cm -> D 3.49 cm | selfmodel_simplesonicdata_vastgpu_20261128.md:81 | "position cm, median: direct 11.73 [11.22, 12.17] | D 3.49 [3.35, 3.64]" |
| 8.7 SONIC attitude, first reach | direct 29.08 deg -> D 6.89 deg | selfmodel_simplesonicdata_vastgpu_20261128.md:88 | "attitude deg, median: direct 29.08 [27.38, 31.02] | D 6.89 [6.57, 7.14]" |
| 8.8 SONIC attitude, all reaches | direct 31.34 deg -> D 9.05 deg | selfmodel_simplesonicdata_vastgpu_20261128.md:83 | "attitude deg, median: direct 31.34 [30.09, 33.23] | D 9.05 [8.61, 9.43]" |
| 8.9 ScaleBFM comparison (spec figure 6.5 -> 0.65 cm) | direct 6.52 cm -> D2 0.65 cm (in place, first reach, eval on old batch) | selfmodel_simpledata2_vastgpu_20261128.md:93 | "position cm, median: direct 6.52 [6.22, 6.94] | D 0.65 [0.62, 0.67] | D_f0.3 0.80 [0.77, 0.86]" |
| 8.10 SONIC fraction removed | NOT FOUND | (no line) | none |
| 9.1 ScaleBFM 4090 D, resets | data3 30000; data3b 15000 | selfmodel_simpledata_20261126.md:358-359 | "d3 shards 40 resets 30000 falls 33 lost 125 (0.527%)" ; "d3b shards 40 resets 15000 falls 37 lost 108 (0.967%)" |
| 9.2 ScaleBFM 4090 D, segments | data3 one-hand 47 545; data3b one-hand 43 345 (detour 6 058) | selfmodel_simpledata_20261126.md:363-364 | "单手 47 545 段，双手 23 414 段" ; "单手 43 345 段，双手 21 282 段，绕行 6 058 段" |
| 9.3 ScaleBFM 4090 D, processes and machines | 4090b 32 processes (shards 0-31); 4090 8 processes (shards 32-39) | selfmodel_simpledata_20261126.md:185 | "4090b 跑第 0–31 片，32 个进程；4090 跑第 32–39 片，8 个进程" |
| 9.4 ScaleBFM 4090 D, wall, ORIGINAL | "墙钟 4.0 h" (superseded) ; combined 3 h 59 min at collection | selfmodel_simpledata_20261126.md:535 | "墙钟 4.0 h。" (superseded); also :353 "两种合计墙钟 3 h 59 min" |
| 9.5 ScaleBFM 4090 D, wall, CORRECTED | data3 2.37 h (8543 s, slowest shard); data3b 1.69 h (6081 s) | selfmodel_simpledata_20261126.md:613, :772 | "data3 本身用时是最慢分片的 8543 s，约 2.37 h" ; "data3b 是 1.69 h，在区间内" (CORRECTED) |
| 9.6 ScaleBFM 4090 D, settled, ORIGINAL | "末端没停稳约 1.2 %" (superseded; 1.19 % is skipped reaches) | selfmodel_simpledata_20261126.md:535 | "末端没停稳约 1.2 %" (superseded) |
| 9.7 ScaleBFM 4090 D, settled, CORRECTED | data3 single-hand 97.9 %, data3 two-hand 94.7 %, data3b 98.6 % settled | selfmodel_simpledata_20261126.md:771 | "末端停稳的比例：data3 单手 97.9 %，data3 双手 94.7 %，data3b 98.6 %" (CORRECTED) |
| 9.8 ScaleBFM 4090 D, training | best val 1.856 cm, 544.9 s (frac 1.0); 528.6 s (frac 0.3); on 4090b two GPUs | selfmodel_simpledata_20261126.md:382, :381, :331 | "E3_ensemble frac 1.0: best val median 1.856 cm (544.9 s)" ; "训练改到 4090b" |
| 9.9 ScaleBFM vastgpu D, resets | data3 30000; data3b 15000 | selfmodel_simpledata_vastgpu_20261127.md:84, :93 | "30000 resets (9927 walked first, 9927 drew a walk)" ; "15000 resets (4960 walked first)" |
| 9.10 ScaleBFM vastgpu D, wall per reset | data3 median 4.9 s; data3b median 6.4 s | selfmodel_simpledata_vastgpu_20261127.md:84, :93 | "wall 4.9 s/reset median, 5.4 mean" ; "wall 6.4 s/reset median, 6.8 mean" |
| 9.11 ScaleBFM vastgpu D, reaches | data3 reaches all 59965 tried; data3b slots 60000 | selfmodel_simpledata_vastgpu_20261127.md:90, :97 | "reaches all  : 59965 tried, unsettled (skipped) 1.2 %" ; "slots 60000: {'done': 59006, ...}" |
| 9.12 ScaleBFM vastgpu D, segments | data 47533 segments (data3); data3b one-hand kept 42757 | selfmodel_simpledata_vastgpu_20261127.md:91, :103 | "data: 47533 segments (81 fell/lost); settled_end 97.9 %" ; "data (one hand, no detour): 43344 segments, kept (not fell, settled) 42757" |
| 9.13 ScaleBFM vastgpu D, processes, wall hours, training GPU time | NOT FOUND for actuals; planned 12 processes, GPU 1 (plan only) | selfmodel_simpledata_vastgpu_20261127.md:43, :5 | "12 个进程约 6–9 h" (plan) ; "训练用 1 号卡" |
| 9.14 ScaleBFM D2, resets and shards | data3 30000; data3b 15000; 12 shards | selfmodel_simpledata2_vastgpu_20261128.md:37, :41, :48 | "start shards 0-11 of 12 (data3 30000 / data3b 15000 resets, new seeds)" |
| 9.15 ScaleBFM D2, collection time | 06:01–12:02 UTC | selfmodel_simpledata2_vastgpu_20261128.md:35 | "采集 06:01–12:02 UTC（12 片，`NUMPY_MADVISE_HUGEPAGE=0`）" |
| 9.16 ScaleBFM D2, training | best val median 1.618 cm (289.9 s), frac 1.0 | selfmodel_simpledata2_vastgpu_20261128.md:65 | "E3_ensemble frac 1.0: best val median 1.618 cm (289.9 s)" |
| 9.17 SONIC D_S, resets | data3 30000; data3b 15000 | selfmodel_simplesonicdata_vastgpu_20261128.md:69, :73 | "30000 resets (0 walked first, 9950 drew a walk)" ; "15000 resets (0 walked first)" |
| 9.18 SONIC D_S, wall per reset | data3 21.6 s; data3b 28.6 s (medians) | selfmodel_simplesonicdata_vastgpu_20261128.md:69, :73 | "wall 21.6 s/reset median, 22.0 mean" ; "wall 28.6 s/reset median, 29.0 mean" |
| 9.19 SONIC D_S, segments | data 41726; data3b kept 28262 of 33720 | selfmodel_simplesonicdata_vastgpu_20261128.md:71, :76 | "data: 41726 segments (2253 fell/lost); settled_end 81.3 %" ; "data (one hand, no detour): 33720 segments, kept (not fell, settled) 28262" |
| 9.20 SONIC D_S, processes | 12 shards, one process and one thread each | selfmodel_simplesonicdata_vastgpu_20261128.md:13 | "12 片，每片一个进程一个线程" |
| 9.21 SONIC D_S, wall hours | 25.5 h (11-28 15:51 to 11-29 17:23 UTC) | selfmodel_simplesonicdata_vastgpu_20261128.md:101 | "采集用时没猜中：25.5 h（11-28 15:51 到 11-29 17:23）" |
| 9.22 SONIC D_S, training | best val 3.384 cm (320.0 s) frac 1.0; 4.047 cm (325.9 s) frac 0.3; GPU 1 | selfmodel_simplesonicdata_vastgpu_20261128.md:60, :59, :14 | "E3_ensemble frac 1.0: best val median 3.384 cm (320.0 s)" ; "训练...GPU 1" |

## Not found

- Item 4: compute time per episode or per reach (seconds); any success count that counts compute time.
- Item 7: direct-execution error on the vastgpu ScaleBFM D's real SIMPLE reach segments (only the 4090 value, 4.01 cm, was found).
- Item 8: fraction of error removed (no stated percentage; only the medians above).
- Item 9: training steps for every model; actual process count, wall hours and training GPU time for the vastgpu ScaleBFM D (only plans found); training steps for D2 and D_S; reaches-per-reset counts (segment counts are given instead).

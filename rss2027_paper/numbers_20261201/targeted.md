# targeted: numbers extracted verbatim from experiment notes (2026-12-01)

Source directory abbreviations (all files under `/home/yijie/research-notebook/`):

| code | file |
|---|---|
| `btn` | `experiments/targeted_button_20261130.md` |
| `dex1` | `experiments/targeted_dex1_20261130.md` |
| `stance` | `experiments/targeted_stance_20261130.md` |
| `sp` | `experiments/targeted_stancepick_20261130.md` |
| `spS` | `experiments/targeted_stancepick_sonic_20261130.md` |
| `mass` | `experiments/dex1_mass_20261201.md` |
| `ms` | `experiments/targeted_matchstart_20261201.md` |
| `design` | `design/targeted_scenes_20261130.md` (scene definitions only; its round-2 and round-3 dev sections are not extracted) |

`file:line` is the line number in the source file. Quotes are verbatim; where a quote is longer than needed it is cut at a clause boundary. Status column: blank = plain value; CORRECTED = a review in the note changes this number (both values given); CONFLICT = two sources disagree (both given).

## 1. Scene definitions

| id | item | value | file:line | verbatim quote |
|---|---|---|---|---|
| 1.01 | piano model | RoboPianist (Zakka et al., CoRL 2023) | design:34 | "钢琴模型：RoboPianist（Zakka et al., CoRL 2023；google-research/robopianist" |
| 1.02 | piano original key size | white 22.5 × 150 × 22.5 mm, gap 1 mm | design:34 | "白键 22.5 × 150 × 22.5 mm，键缝 1 mm" |
| 1.03 | piano scale factors | 1.5x (white key 34 mm), 2x (white key 45 mm), one per episode | design:35 | "1.5 倍（白键 34 mm，指尖左右约 ±8 mm）、2 倍（白键 45 mm，约 ±13 mm），每局一种" |
| 1.04 | piano spring | stiffness rescaled so press force equals the original piano | design:35 | "弹簧刚度按力矩臂相应换算，使按下所需的力和原琴相同" |
| 1.05 | piano keys shown | 14 white, 10 black (two octaves) | design:36 | "只截两个八度（14 个白键、10 个黑键）" |
| 1.06 | piano key surface height | about 0.75 m | design:36 | "键面高约 0.75 m" |
| 1.07 | piano stroke | white 10 mm, black 8 mm | design:34 | "行程白键 10 mm、黑键 8 mm" |
| 1.08 | piano target | one random white key; press at middle of its front part with no black key | design:37 | "指令随机指定一个白键；按在白键前端没有黑键的那一段的中线上" |
| 1.09 | piano press motion | hand 5 cm above point, press along normal to 1.5 x stroke below key surface, lift | design:37 | "先到按点正上方 5 cm，沿法线压到键面下 1.5 × 行程，再抬起" |
| 1.10 | piano success (design) | target white key depth >= 80 % of stroke; no other key > 80 % | design:38 | "指定白键的按下深度 ≥ 行程的 80 %，并且整个按的过程中其他任何键（白键、黑键）都没有超过行程的 80 %" |
| 1.11 | piano success (experiment) | same rule | dex1:23 | "钢琴——指定白键按下 ≥ 行程 80 %，过程中别的键都没超过 80 %" |
| 1.12 | piano episodes (design) | test 60 = two levels x 30; dev 30 (15 per level) | design:39 | "测试局 60 局 = 两档 × 30；开发局 30 局（每档 15）" |
| 1.13 | piano episodes (executed test) | test 60 = 1.5x 30 and 2x 30 | dex1:20 | "60 局 = RoboPianist 1.5 倍、2 倍各 30" |
| 1.14 | piano episodes (executed dev) | dev 1.5x 15 and 2x 15 | dex1:36 | "钢琴（1.5 倍 / 2 倍各 15）" |
| 1.15 | button board | 3 x 3 buttons, spacing 8 cm, diameter 2 / 3 / 5 cm (one per episode), board centre 0.9–1.2 m; random target | design:43 | "3 × 3 个按钮，间距 8 cm，按钮直径 2 / 3 / 5 cm（每局一种），板中心高 0.9–1.2 m；指令随机指定一个按钮" |
| 1.16 | button press motion (design) | approach 5 cm in front; push to 1.5 cm behind button face; retract | design:44 | "伸到按钮正前方 5 cm，沿法线推到按钮面后 1.5 cm，再收回" — CONFLICT with 1.17 |
| 1.17 | button press motion (experiment) | approach 5 cm in front; push to 1.5 x stroke; hold 1.0 s; retract | btn:13 | "先到按钮正前方 5 cm，沿法线推到按钮面后 1.5 × 行程，停 1.0 s，收回" — CONFLICT with 1.16 |
| 1.18 | button success (design) | target pressed >= 5 mm (stroke 8 mm); others not pressed | design:45 | "成功：指定按钮按下 ≥ 5 mm（行程 8 mm），别的按钮都没有按下" |
| 1.19 | button success (experiment) | target >= 5 mm; no other button >= 5 mm during the press; within 45 s | btn:14 | "整个过程中别的按钮都没有按下 ≥ 5 mm；45 s 内" |
| 1.20 | button episodes (test) | 60 = 20 per diameter | btn:16 | "测试 60 局（每种直径 20）" |
| 1.21 | button episodes (dev) | 30 = 10 per diameter | btn:18 | "开发局（30 局，每种直径 10，只描述）" |
| 1.22 | button episodes (Dex1 test) | 60 = 2 / 3 / 5 cm, 20 each | dex1:21 | "60 局 = 直径 2 / 3 / 5 cm 各 20" |
| 1.23 | button Dex1 test file seed | seed 20261206, newly generated | dex1:21 | "种子 20261206，新生成" |
| 1.24 | shelf layout (design) | 3 layers x 3 columns; back and side panels; grasp heights 0.40 / 0.75 / 1.05 m | design:24 | "3 层 × 3 列格子，带背板和侧板；三层抓取点高度约 0.40（蹲）/ 0.75（站）/ 1.05 m（抬手）" |
| 1.25 | shelf cell (design) | width 28 cm, depth 32 cm; target at 15–22 cm depth | design:25 | "格子宽 28 cm（侧板间距）、深 32 cm；目标放在 15–22 cm 深处" |
| 1.26 | shelf front lip (design) | lip hangs 4 cm | design:26 | "隔板前沿下垂 4 cm" |
| 1.27 | shelf opening (design) | tight = object height + 9 cm; loose = object height + 18 cm | design:27 | "紧（物体高 + 9 cm）、松（物体高 + 18 cm）" — CONFLICT with 1.29 |
| 1.28 | shelf test episodes (design) | 60 = 3 layers x tight/loose x 10; dev 30 (5 per cell) | design:28 | "测试局 60 局 = 3 层 × 紧 / 松 × 10；开发局 30 局（每种 5）" — CONFLICT with 1.29 and 1.30 |
| 1.29 | shelf executed layout | three layers open, no panels, no lip; side grasp | dex1:18 | "书架三层敞开（无隔板、无下垂）、解析侧抓" — CONFLICT with 1.24, 1.25, 1.26, 1.27 |
| 1.30 | shelf test episodes (executed) | 60 = 3 layers x clearance above object 12 / 24 cm x 10 | dex1:22 | "60 局 = 3 层 × 物体上方净空 12 / 24 cm × 10" — CONFLICT with 1.28 |
| 1.31 | shelf dev episodes (executed) | 30 = 10 per layer (lower / middle / upper) | dex1:38 | "书架（下 / 中 / 上 各 10）" — CONFLICT with 1.28 (dev breakdown) |
| 1.32 | shelf test file seed | seed 20261205 | dex1:22 | "种子 20261205" |
| 1.33 | shelf success | 45 s; object at least 5 cm above its settled position | design:29 | "成功 = 45 s 内比放稳的位置高 5 cm" |
| 1.34 | shelf success (experiment) | same rule | dex1:23 | "书架——45 s 内比放稳的位置高 5 cm" |
| 1.35 | shelf objects (design) | 1–2 distractors; target from Dex3-validated SimReady catalog | design:29 | "每局一个目标、1–2 个干扰物，物体从 Dex3 验证过的 SimReady 目录里取" |
| 1.36 | room | ArtVIP living-room shell, furniture hidden; physics in MuJoCo, rendered in Isaac | design:20 | "ArtVIP 客厅外壳（`outputs/selfbench_20261127/clean/livingroom.usd`），家具和摆设全部隐藏" |
| 1.37 | room, button wall | west wall of the shell carries the button board | btn:12 | "客厅外壳（家具隐藏）的西墙上一块按钮板" |
| 1.38 | room, simplicity | simple MuJoCo scene: ground, one wall (button task only); background need not be complex | design:10 | "MuJoCo 简单场景：地面、一面墙（按钮任务用）" |
| 1.39 | robot | G1 + Dex1 (SONIC `g1_29dof_with_dex1.xml`, `TG_HAND=dex1`); Dex3 only for the Dex3 button test | dex1:12 | "G1 + Dex1（SONIC 的 `g1_29dof_with_dex1.xml`，`TG_HAND=dex1`）" |
| 1.40 | start, walk-in | 0.8–1.2 m from object, yaw offset ±20 deg; robot walks to stance first | design:11 | "机器人起点在器物前 0.8–1.2 m、朝向偏 ±20°，先走到站位" |
| 1.41 | start, in place | at stance; per-episode fixed random offset: fore/aft and lateral within ±6 cm, yaw within ±8 deg | stance:15 | "前后、左右各在 ±6 cm 内均匀，朝向 ±8° 内均匀" |
| 1.42 | target source | simulator ground-truth target position ("perfect glance") | design:12 | "目标位置用仿真给的准确值（"完美的一眼"）" |
| 1.43 | dev / test split | dev and test generated separately; pre-registration before test; code frozen; independent review | design:16 | "开发局 / 测试局分开生成，测试前预注册（预测、判据），冻结代码，独立复核。" |

## 2. Arm definitions

| id | item | value | file:line | verbatim quote |
|---|---|---|---|---|
| 2.01 | A (direct) | palm command = tool point − R_cmd · offset | dex1:14 | "A：直接发命令（手掌命令 = 工具点 − R_cmd · 偏移）" |
| 2.02 | RD | D2 corrects the palm point | dex1:15 | "RD：D2 修正手掌点（之前所有实验的做法）" |
| 2.03 | RDT | D2 corrects the tool point; command pose same as A | dex1:16 | "反解命令使预测的工具点落到目标上，命令的姿态和 A 相同" |
| 2.04 | RDT tool point source | D2-predicted 13 cm point plus wrist attitude | dex1:16 | "用 D2 预测的 13 cm 点和手腕姿态算出工具点" |
| 2.05 | tool offset, press | wrist to tool 0.1433 m (closed fingertips) | dex1:16 | "按压：合拢指尖，腕→工具 0.1433 m" |
| 2.06 | tool offset, grasp | gripper centre, 0.11 m | dex1:16 | "抓取：夹爪中心，0.11 m" |
| 2.07 | fingertip distance from palm | 14.3 cm | dex1:8 | "指尖在手掌前 14.3 cm" |
| 2.08 | fingertip distance (restated) | 14 cm (rounded; same file) | dex1:28 | "指尖在手掌前 14 cm" |
| 2.09 | earlier Dex1 correction point (wall / panel press) | gripper centre, 3.3 cm from fingertip | dex1:8 | "夹爪中心（离指尖 3.3 cm）" |
| 2.10 | Dex3 button tool point | thumb tip, 11.4 cm along palm y | btn:13 | "拇指尖沿掌的 y 伸出 11.4 cm" |
| 2.11 | D2 model and data | trained on Dex3 data | dex1:17 | "D2：`selfmodel_simpledata2_vastgpu_20261128/train/models_D2_s0/E3_ensemble_f1`（Dex3 数据训的）" |
| 2.12 | D2 input on Dex1 hand | Dex3 replacement links on the Dex1 hand, massless | dex1:119 | "D2 的输入来自 Dex1 手上挂的 Dex3 替身连杆（无质量" (review text) |
| 2.13 | D_S model (SONIC) | path with REACHWM_WALKED0=1 | stance:14 | "`selfmodel_simplesonicdata_vastgpu_20261128/.../E3_ensemble_f1`，`REACHWM_WALKED0=1`" |
| 2.14 | D_S data | collected on SIMPLE Dex3 | mass:210 | "D_S 也是在 SIMPLE 的 Dex3 上采的数据" |
| 2.15 | Dex3 button model hand | same D2, real Dex3 hand | sp:206 | "同一个 D2、Dex3 真手" |

## 3. ScaleBFM walk-in results (Dex1; Dex3 button)

| id | item | value | file:line | verbatim quote |
|---|---|---|---|---|
| 3.01 | piano test success A / RD / RDT | 0 / 5 / 42 of 60 | dex1:67 | "success: A 0/60, RD 5/60, RDT 42/60" |
| 3.02 | piano RDT vs A | +42, exact McNemar p 4.547e-13 | dex1:68 | "RDT vs A: RDT only 42, A only 0, diff +42, exact McNemar p 4.547e-13" |
| 3.03 | piano RD vs A | +5, p 0.0625 | dex1:69 | "RD vs A: RD only 5, A only 0, diff +5, exact McNemar p 0.0625" |
| 3.04 | piano RDT vs RD | +37, p 1.455e-10 | dex1:70 | "RDT vs RD: RDT only 38, RD only 1, diff +37, exact McNemar p 1.455e-10" |
| 3.05 | piano by level (1.5x; 2x) | A 0 / 0; RD 0 / 5; RDT 20 / 22 | dex1:71–72 | "level 0 (n 30): A 0, RD 0, RDT 20" ; "level 1 (n 30): A 0, RD 5, RDT 22" |
| 3.06 | piano wrong presses | A 8, RD 16, RDT 2 | dex1:73 | "wrong presses: A 8, RD 16, RDT 2" |
| 3.07 | button (Dex1) success | 0 / 3 / 27 of 60 | dex1:76 | "success: A 0/60, RD 3/60, RDT 27/60" |
| 3.08 | button RDT vs A | +27, p 1.49e-08 | dex1:77 | "RDT vs A: RDT only 27, A only 0, diff +27, exact McNemar p 1.49e-08" |
| 3.09 | button RD vs A | +3, p 0.25 | dex1:78 | "RD vs A: RD only 3, A only 0, diff +3, exact McNemar p 0.25" |
| 3.10 | button RDT vs RD | +24, p 1.192e-07 | dex1:79 | "RDT vs RD: RDT only 24, RD only 0, diff +24, exact McNemar p 1.192e-07" |
| 3.11 | button by diameter (2 / 3 / 5 cm), A / RD / RDT | 0/0/5; 0/0/6; 0/3/16 | dex1:80–82 | "level 0 (n 20): A 0, RD 0, RDT 5" ; "level 1 (n 20): A 0, RD 0, RDT 6" ; "level 2 (n 20): A 0, RD 3, RDT 16" |
| 3.12 | button wrong presses | A 1, RD 1, RDT 0 | dex1:83 | "wrong presses: A 1, RD 1, RDT 0" |
| 3.13 | shelf success A / RD / RDT | 21 / 41 / 48 of 60 | dex1:86 | "success: A 21/60, RD 41/60, RDT 48/60" |
| 3.14 | shelf RDT vs A | +27, p 4.629e-07 | dex1:87 | "RDT vs A: RDT only 29, A only 2, diff +27, exact McNemar p 4.629e-07" |
| 3.15 | shelf RD vs A | +20, p 8.798e-05 | dex1:88 | "RD vs A: RD only 23, A only 3, diff +20, exact McNemar p 8.798e-05" |
| 3.16 | shelf RDT vs RD | +7, p 0.03906 | dex1:89 | "RDT vs RD: RDT only 8, RD only 1, diff +7, exact McNemar p 0.03906" |
| 3.17 | shelf by layer (lower / middle / upper), A / RD / RDT | 4/12/11; 11/18/20; 6/11/17 | dex1:90–92 | "level 0 (n 20): A 4, RD 12, RDT 11" ; "level 1 (n 20): A 11, RD 18, RDT 20" ; "level 2 (n 20): A 6, RD 11, RDT 17" |
| 3.18 | shelf by clearance | 12 cm: 13 / 18 / 21; 24 cm: 8 / 23 / 27 | dex1:95–96 | "extra_m 0.12 (n 30): A 13, RD 18, RDT 21" ; "extra_m 0.24 (n 30): A 8, RD 23, RDT 27" |
| 3.19 | Dex3 button RD vs A (expected 33 vs 7) | A 7, RD 33 of 60; diff +26; p 8.68e-07 | btn:49 | "all: A 7/60, RD 33/60, diff +26; RD only 28, A only 2, exact McNemar p 8.68e-07" |
| 3.20 | Dex3 button by diameter (2 / 3 / 5 cm), A / RD | 1 / 7; 1 / 10; 5 / 16 | btn:50–52 | "diameter/level 0: n 20  A 1  RD 7" ; "diameter/level 1: n 20  A 1  RD 10" ; "diameter/level 2: n 20  A 5  RD 16" |
| 3.21 | Dex3 button wrong presses | A 1, RD 0 (no RDT arm in Dex3 test) | btn:55 | "按错别的按钮：A 1 局，RD 0 局" |
| 3.22 | Dex1 dev success A / RD / RDT | piano 0 / 2 / 24 (30); button 0 / 1 / 11 (30); shelf 10 / 18 / 18 (30; see 3.23) | dex1:36–38 | "24（11 / 13）" (piano row); "11（0 / 2 / 9）" (button row) |
| 3.23 | Dex1 dev shelf RD success | 18 (table, end-state) changed to 19 (45 s) | dex1:38 and dex1:119 | "18（3 / 8 / 7）" (table) ; "开发局表里书架 RD 的 18 是"结束时"的成功数，45 s 的成功数是 19" — CORRECTED |

## 4. Error measurements

| id | item | value | file:line | verbatim quote |
|---|---|---|---|---|
| 4.01 | D2 label error on Dex1 dev, wrist attitude | 3.5–5.5 deg | dex1:17 | "手腕姿态 3.5–5.5°" |
| 4.02 | D2 label error on Dex1 dev, position | 1.5–2.2 cm (caller expected 1.5–2 cm; recorded as written) | dex1:17 | "位置 1.5–2.2 cm，数据范围内 100 %" |
| 4.03 | in-place dev label errors, D2 (piano / button / shelf) | 2.6 / 1.3 / 1.2 cm | stance:36 | "标签误差 D2 2.6 / 1.3 / 1.2 cm，D_S 1.2 / 2.6 / 3.8 cm" |
| 4.04 | in-place dev label errors, D_S (piano / button / shelf) | 1.2 / 2.6 / 3.8 cm; shelf 3.8 cm confirmed | stance:36 ; stance:140 | "D_S 在书架上的标签误差 3.8 cm（开发局）" |
| 4.05 | walk-in dev fingertip lateral median | piano A 3.0–5.1, RD 3.2–3.3, RDT 1.2–1.5 cm; button A 3.1–4.5, RD 3.0–3.6, RDT 1.9–2.1 cm | dex1:40 | "指尖横向误差中位数：钢琴 A 3.0–5.1、RD 3.2–3.3、RDT 1.2–1.5 cm；按钮 A 3.1–4.5、RD 3.0–3.6、RDT 1.9–2.1 cm" |
| 4.06 | walk-in dev, A fingertip offset (A 0 / 30 both presses) | lateral 3–5 cm, depth 2–6 cm | dex1:28 | "指尖在手掌前 14 cm，横向偏 3–5 cm、深度差 2–6 cm" |
| 4.07 | walk-in test palm median, piano (level 0 / 1), A / RD / RDT | 2.83 / 1.35 / 3.36 ; 3.08 / 1.79 / 3.18 | dex1:71–72 | "palm median A 2.83, RD 1.35, RDT 3.36" ; "palm median A 3.08, RD 1.79, RDT 3.18" |
| 4.08 | walk-in test palm median, button (2 / 3 / 5 cm), A / RD / RDT | 4.15 / 1.56 / 2.38 ; 4.86 / 1.44 / 2.65 ; 3.50 / 1.56 / 2.45 | dex1:80–82 | "palm median A 4.15, RD 1.56, RDT 2.38" ; "palm median A 4.86, RD 1.44, RDT 2.65" ; "palm median A 3.50, RD 1.56, RDT 2.45" |
| 4.09 | walk-in test palm median, shelf (lower / middle / upper), A / RD / RDT | 8.38 / 6.08 / 6.80 ; 4.82 / 0.85 / 2.17 ; 8.18 / 1.57 / 1.81 | dex1:90–92 | "palm median A 8.38, RD 6.08, RDT 6.80" ; "palm median A 4.82, RD 0.85, RDT 2.17" ; "palm median A 8.18, RD 1.57, RDT 1.81" |
| 4.10 | Dex3 button dev palm median A / RD (2 / 3 / 5 cm) | A 4.2 / 4.6 / 4.9; RD 3.1 / 2.9 / 3.1 cm | btn:21 | "手掌误差中位数 A 4.2 / 4.6 / 4.9 cm，RD 3.1 / 2.9 / 3.1" |
| 4.11 | Dex3 button dev thumb-tip lateral | A 1.5–1.8, RD 2.5–2.7 cm | btn:21 | "拇指尖左右误差 A 1.5–1.8 cm、RD 2.5–2.7 cm" |
| 4.12 | Dex3 button test palm median (level 0 / 1 / 2 cm), A / RD | 4.43 / 2.75 ; 4.07 / 2.88 ; 4.60 / 3.01 cm | btn:50–52 | "palm median A 4.43 RD 2.75 cm" ; "palm median A 4.07 RD 2.88 cm" ; "palm median A 4.60 RD 3.01 cm" |
| 4.13 | Dex3 button review, depth and lateral | A depth median −2.5 cm; RD −0.3 cm; lateral A 1.9, RD 2.1 cm | btn:71 (review text) | "深度误差中位数 −2.5 cm，RD −0.3 cm，左右 RD 略差（2.1 对 1.9 cm）" |
| 4.14 | walk vs match, RDT tip z landed minus predicted (piano / button / shelf) | walk 1.51 / 1.69 / 1.32; match 1.90 / 1.96 / 1.93 cm | ms:109 | "1.90 / 1.96 / 1.93 cm，走过去 1.51 / 1.69 / 1.32 cm" |
| 4.15 | walk-in RDT piano entry tip depth; target key fraction | walk −1.51 cm, frac 1.03; match −1.90 cm, frac 0.65 | ms:71 ; ms:73 | "entry tip depth med -1.51 cm, target key frac med 1.03" ; "entry tip depth med -1.90 cm, target key frac med 0.65" |
| 4.16 | mass run, RDT tip 3-D miss median, pregrasp (piano / button / shelf) off → on | piano 1.91 → 1.51; button 2.33 → 2.20; shelf 1.84 → 1.50 cm | mass:121 ; mass:130 ; mass:139 | "tip miss 3-D median off 1.91, on 1.51 cm" ; "tip miss 3-D median off 2.33, on 2.20 cm" ; "tip miss 3-D median off 1.84, on 1.50 cm" |
| 4.17 | mass run, RDT tip 3-D miss median, entry (piano / button / shelf) off → on | piano 1.97 → 2.31; button 2.11 → 1.64; shelf 2.73 → 1.63 cm | mass:122 ; mass:131 ; mass:140 | "tip miss 3-D median off 1.97, on 2.31 cm" ; "tip miss 3-D median off 2.11, on 1.64 cm" ; "tip miss 3-D median off 2.73, on 1.63 cm" |
| 4.18 | mass run, A tip depth along push, piano (pregrasp / entry) off → on | pregrasp −2.21 → −1.37; entry −2.10 → −1.59 cm | mass:118 ; mass:119 | "tip depth along the push median off -2.21, on -1.37 cm" ; "tip depth along the push median off -2.10, on -1.59 cm" |
| 4.19 | mass run, A tip depth along push, button (pregrasp / entry) off → on | pregrasp −5.69 → −5.79; entry −4.92 → −4.45 cm | mass:127 ; mass:128 | "tip depth along the push median off -5.69, on -5.79 cm" ; "tip depth along the push median off -4.92, on -4.45 cm" |
| 4.20 | mass run, A tip depth along push, shelf | not computed (n 0) | mass:136–137 | "(per-episode on - off median -, n 0)" — NOT FOUND as a value |
| 4.21 | mass run, A palm median, piano (pregrasp / entry) off → on | 3.09 → 3.55; 2.66 → 3.71 cm | mass:118 ; mass:119 | "palm err median off 3.09, on 3.55 cm" ; "palm err median off 2.66, on 3.71 cm" |
| 4.22 | mass run, A palm median, button (pregrasp / entry) off → on | 5.56 → 5.54; 4.65 → 4.62 cm | mass:127 ; mass:128 | "palm err median off 5.56, on 5.54 cm" ; "palm err median off 4.65, on 4.62 cm" |
| 4.23 | mass run, A palm median, shelf (pregrasp / entry) off → on | 5.82 → 6.48; 6.82 → 7.43 cm | mass:136 ; mass:137 | "palm err median off 5.82, on 6.48 cm" ; "palm err median off 6.82, on 7.43 cm" |
| 4.24 | ScaleBFM signed model bias (landed minus predicted), hand, pregrasp; fingertip; press | hand +0.56 to +0.89; fingertip +1.0 to +1.55; press fingertip +1.1 to +1.9 cm | sp:203 | "手掌 +0.56–0.89、指尖 +1.0–1.55；按下时指尖 +1.1–1.9" |
| 4.25 | same D2 on Dex3 button, palm bias before contact | +1.4 to +1.6 cm (sp:203); +0.90 cm (sp:206) | sp:203 ; sp:206 | "同一个 D2 在 Dex3 按按钮（`targeted_button_20261130`）手掌也高 +1.4–1.6" ; "碰按钮之前手掌也高 +0.90 cm" |
| 4.26 | piano press bias median (walk / in-place new / in-place old) | 1.51 / 1.78 / 1.84 cm | sp:204 | "偏差中位数走过去 1.51、原地新站位 1.78、旧站位 1.84 cm" |
| 4.27 | command-time heading error, shelf (robot base) | match 2.3 deg; walk 6.8 deg | ms:253 (review text) | "书架命令时朝向偏差中位数 match 2.3°，walk 6.8°" |
| 4.28 | wrist attitude error per arm (A / RD / RDT, deg) | not reported per arm; only the D2 label value 3.5–5.5 deg (4.01) | — | NOT FOUND |
| 4.29 | D_S attitude error | not reported | — | NOT FOUND |
| 4.30 | lateral error on test set, per arm | only dev values (4.05, 4.10, 4.11) | — | NOT FOUND |
| 4.31 | depth error along push, walk-in test, A and RD (piano, button, shelf) | only RDT entry depth (4.15) and mass-run A depth (4.18, 4.19) | — | NOT FOUND |

## 5. In-place stance-picked results (ScaleBFM; SONIC)

### 5a. ScaleBFM, targeted_stancepick_20261130

| id | item | value | file:line | verbatim quote |
|---|---|---|---|---|
| 5.01 | current (old) stance, ScaleBFM | piano (0.28, −0.05); button and shelf (0.30, −0.20) | sp:17 | "现用值钢琴 0.28 / −0.05，按钮、书架 0.30 / −0.20" |
| 5.02 | scan grid | 12 stances per scene x 30 dev episodes; stand = current + {−0.04, 0, +0.04, +0.08} m; side = current + {−0.06, 0, +0.06} m | sp:17 | "站距 = 现用值 + {−0.04, 0, +0.04, +0.08} m，左右偏移 = 现用值 + {−0.06, 0, +0.06} m" |
| 5.03 | chosen stance, piano | (0.36, −0.11); fingertip miss median 3.80 cm (A, dev 0 / 30) | sp:64 | "stand 0.36 side -0.11: A 45 s  0/30, fingertip miss median 3.80 cm" |
| 5.04 | chosen stance, button | (0.38, −0.26); fingertip miss median 2.77 cm (A, dev 4 / 30) | sp:77 | "stand 0.38 side -0.26: A 45 s  4/30, fingertip miss median 2.77 cm" |
| 5.05 | chosen stance, shelf | (0.38, −0.26); A 45 s 21 / 30, palm median 1.99 cm | sp:90 | "stand 0.38 side -0.26: A 45 s 21/30, fingertip miss median - cm, palm median 1.99 cm" |
| 5.06 | chosen.json | piano (0.36, −0.11); button (0.38, −0.26); shelf (0.38, −0.26) | sp:93 | "{"PianoPress": {"stand": 0.36, "side": -0.11}, "ButtonPress": {"stand": 0.38, "side": -0.26}, "ShelfPick": {"stand": 0.38, "side": -0.26}}" |
| 5.07 | how picked | piano: smallest fingertip-to-target median on A; shelf: most A 45 s successes; no RD / RDT used | sp:18 | "按压场景选指尖离目标点（伸进结束时的 3 维距离）中位数最小的站位；书架选 45 s 成功最多的站位" |
| 5.08 | dev success A / RD / RDT (chosen stance, 30 episodes) | piano 0 / 0 / 21; button 4 / 10 / 14; shelf 21 / 27 / 28 | sp:96 | "开发局成功 A / RD / RDT：钢琴 0 / 0 / 21，按钮 4 / 10 / 14，书架 21 / 27 / 28（30 局）" |
| 5.09 | new stance test, piano A / RD / RDT | 5 / 0 / 31 of 60 | sp:100–101 | "success: A 5/60, RD 0/60, RDT 31/60" |
| 5.10 | piano RDT vs A | +26, p 2.98e-08 | sp:102 | "RDT vs A: RDT only 26, A only 0, diff +26, exact McNemar p 2.98e-08" |
| 5.11 | piano RD vs A | −5, p 0.0625 | sp:103 | "RD vs A: RD only 0, A only 5, diff -5, exact McNemar p 0.0625" |
| 5.12 | piano RDT vs RD | +31, p 9.313e-10 | sp:104 | "RDT vs RD: RDT only 31, RD only 0, diff +31, exact McNemar p 9.313e-10" |
| 5.13 | piano by level (1.5x; 2x) | A 0 / 5; RD 0 / 0; RDT 12 / 19 | sp:105–106 | "level 0 (n 30): A 0, RD 0, RDT 12" ; "level 1 (n 30): A 5, RD 0, RDT 19" |
| 5.14 | piano wrong presses | A 5, RD 0, RDT 1 | sp:107 | "wrong presses: A 5, RD 0, RDT 1" |
| 5.15 | button A / RD / RDT | 6 / 15 / 25 of 60 | sp:113 | "success: A 6/60, RD 15/60, RDT 25/60" |
| 5.16 | button RDT vs A | +19, p 6.604e-05 | sp:114 | "RDT vs A: RDT only 21, A only 2, diff +19, exact McNemar p 6.604e-05" |
| 5.17 | button RD vs A | +9, p 0.01172 | sp:115 | "RD vs A: RD only 10, A only 1, diff +9, exact McNemar p 0.01172" |
| 5.18 | button RDT vs RD | +10, p 0.03088 | sp:116 | "RDT vs RD: RDT only 14, RD only 4, diff +10, exact McNemar p 0.03088" |
| 5.19 | button by diameter, A / RD / RDT | 0/0/0; 1/5/8; 5/10/17 | sp:117–119 | "level 0 (n 20): A 0, RD 0, RDT 0" ; "level 1 (n 20): A 1, RD 5, RDT 8" ; "level 2 (n 20): A 5, RD 10, RDT 17" |
| 5.20 | shelf A / RD / RDT | 31 / 43 / 46 of 60 | sp:126 | "success: A 31/60, RD 43/60, RDT 46/60" |
| 5.21 | shelf RDT vs A | +15, p 6.104e-05 | sp:127 | "RDT vs A: RDT only 15, A only 0, diff +15, exact McNemar p 6.104e-05" |
| 5.22 | shelf RD vs A | +12, p 0.001831 | sp:128 | "RD vs A: RD only 13, A only 1, diff +12, exact McNemar p 0.001831" |
| 5.23 | shelf RDT vs RD | +3, p 0.4531 | sp:129 | "RDT vs RD: RDT only 5, RD only 2, diff +3, exact McNemar p 0.4531" |
| 5.24 | shelf by layer, A / RD / RDT | 1/10/13; 19/19/20; 11/14/13 | sp:130–132 | "level 0 (n 20): A 1, RD 10, RDT 13" ; "level 1 (n 20): A 19, RD 19, RDT 20" ; "level 2 (n 20): A 11, RD 14, RDT 13" |
| 5.25 | prior (old stance) ScaleBFM, piano A / RD / RDT | 0 / 0 / 22 of 60; RDT vs A p 4.768e-07 (+22) | stance:65–66 | "success: A 0/60, RD 0/60, RDT 22/60" ; "RDT vs A: RDT only 22, A only 0, diff +22, exact McNemar p 4.768e-07" |
| 5.26 | prior (old stance) ScaleBFM, button A / RD / RDT | 2 / 5 / 31 of 60; RDT vs A +29, p 3.725e-09 | stance:74–75 | "success: A 2/60, RD 5/60, RDT 31/60" ; "RDT vs A: RDT only 29, A only 0, diff +29, exact McNemar p 3.725e-09" |
| 5.27 | prior (old stance) ScaleBFM, shelf A / RD / RDT | 23 / 35 / 34 of 60; RDT vs A +11, p 0.007385 | stance:84–85 | "success: A 23/60, RD 35/60, RDT 34/60" ; "RDT vs A: RDT only 13, A only 2, diff +11, exact McNemar p 0.007385" |
| 5.28 | new vs old stance, ScaleBFM, paired (count only) | shelf 13 : 1 (significant); piano 23 : 14 (p ≈ 0.19); button 7 : 13 (p ≈ 0.26) | sp:157 ; sp:178 | "书架多 13、少 1（显著）；钢琴多 23、少 14（p ≈ 0.19，不显著）；按钮多 7、少 13（p ≈ 0.26，不显著）" ; "书架 13:1（p 约 0.002，显著）" (review) |
| 5.29 | ScaleBFM new-stance prior vs walk-in, piano RDT | new 31; old in-place 22; walk-in 42 | sp:109–110 | "earlier, start-at-stance (targeted_stance): A 0/60, RD 0/60, RDT 22/60" ; "earlier, walk-in (targeted_dex1): A 0/60, RD 5/60, RDT 42/60" |
| 5.30 | caveat: all three chosen stances on one grid corner | stand +0.08, side −0.06 | sp:143 | "三个场景选中的站位都落在扫描网格的同一个角上（站距 +0.08 m，左右 −0.06 m）" |
| 5.31 | caveat: piano selection weak | fingertip median 3.80 vs 4.10 cm; dev A 0 / 30 | sp:158 | "钢琴的选点依据很弱：指尖误差中位数 3.80 对 4.10 cm，开发局直接发命令 0 / 30，接近噪声" |
| 5.32 | caveat: button RDT fell after stance change | 31 → 25 | sp:145 | "按钮上修正指尖反而变差（旧站位 31 → 新站位 25）" |
| 5.33 | review verdict | evidence insufficient (partly supported); conclusions narrowed | sp:166 | "判定：证据不足（部分支持；结论已收窄）" |

### 5b. SONIC, targeted_stancepick_sonic_20261130

| id | item | value | file:line | verbatim quote |
|---|---|---|---|---|
| 5.34 | current (old) stance, SONIC | piano (0.28, −0.05); button and shelf (0.30, −0.20) | spS:49 ; spS:70 ; spS:91 | "== PianoPress (current (0.28, -0.05))" ; "== ButtonPress (current (0.3, -0.2))" |
| 5.35 | scan grid | 20 stances per scene; stand offsets {−0.04, 0, +0.04, +0.08, +0.12} m; side offsets {−0.12, −0.06, 0, +0.06} m | spS:18 | "站距 = 现用值 + {−0.04, 0, +0.04, +0.08, +0.12} m，左右 = 现用值 + {−0.12, −0.06, 0, +0.06} m" |
| 5.36 | chosen stance, piano | (0.28, −0.11); fingertip miss median 2.37 cm (A, dev 10 / 30) | spS:55 | "stand 0.28 side -0.11: A 45 s 10/30, fingertip miss median 2.37 cm, palm median 1.78 cm, fell 0 <- chosen" |
| 5.37 | chosen stance, button | (0.42, −0.26); fingertip miss median 3.33 cm (A, dev 1 / 30) | spS:88 | "stand 0.42 side -0.26: A 45 s  1/30, fingertip miss median 3.33 cm" |
| 5.38 | chosen stance, shelf | (0.42, −0.20); A 45 s 23 / 30 | spS:110 | "stand 0.42 side -0.20: A 45 s 23/30" |
| 5.39 | chosen.json | piano (0.28, −0.11); button (0.42, −0.26); shelf (0.42, −0.2) | spS:112 | "{"PianoPress": {"stand": 0.28, "side": -0.11}, "ButtonPress": {"stand": 0.42, "side": -0.26}, "ShelfPick": {"stand": 0.42, "side": -0.2}}" |
| 5.40 | how picked | direct-command only (A): piano and button by fingertip median; shelf by most A successes | spS:19 | "按压看直接发命令指尖误差中位数最小，书架看直接发命令成功最多；只看直接发命令" |
| 5.41 | dev success A / RD / RDT (chosen stance, 30 episodes) | piano 10 / 26 / 28; button 1 / 14 / 12; shelf 23 / 22 / 22 | spS:115 | "开发局成功 A / RD / RDT：钢琴 10 / 26 / 28，按钮 1 / 14 / 12，书架 23 / 22 / 22（30 局）" |
| 5.42 | new stance test, piano A / RD / RDT | 14 / 55 / 57 of 60 | spS:119–120 | "success: A 14/60, RD 55/60, RDT 57/60" |
| 5.43 | piano RDT vs A | +43, p 2.274e-13 | spS:121 | "RDT vs A: RDT only 43, A only 0, diff +43, exact McNemar p 2.274e-13" |
| 5.44 | piano RD vs A | +41, p 9.095e-13 | spS:122 | "RD vs A: RD only 41, A only 0, diff +41, exact McNemar p 9.095e-13" |
| 5.45 | piano RDT vs RD | +2, p 0.7266 | spS:123 | "RDT vs RD: RDT only 5, RD only 3, diff +2, exact McNemar p 0.7266" |
| 5.46 | piano by level (1.5x; 2x), A / RD / RDT | 3/25/27; 11/30/30 | spS:124–125 | "level 0 (n 30): A 3, RD 25, RDT 27" ; "level 1 (n 30): A 11, RD 30, RDT 30" |
| 5.47 | piano wrong presses | A 0, RD 5, RDT 3 | spS:126 | "wrong presses: A 0, RD 5, RDT 3" |
| 5.48 | button A / RD / RDT | 5 / 27 / 23 of 60 | spS:133 | "success: A 5/60, RD 27/60, RDT 23/60" |
| 5.49 | button RDT vs A | +18, p 7.629e-06 | spS:134 | "RDT vs A: RDT only 18, A only 0, diff +18, exact McNemar p 7.629e-06" |
| 5.50 | button RD vs A | +22, p 4.768e-07 | spS:135 | "RD vs A: RD only 22, A only 0, diff +22, exact McNemar p 4.768e-07" |
| 5.51 | button RDT vs RD | −4, p 0.4545 | spS:136 | "RDT vs RD: RDT only 6, RD only 10, diff -4, exact McNemar p 0.4545" |
| 5.52 | button by diameter (2 / 3 / 5 cm), A / RD / RDT | 0/4/3; 0/10/6; 5/13/14 | spS:137–139 | "level 0 (n 20): A 0, RD 4, RDT 3" ; "level 1 (n 20): A 0, RD 10, RDT 6" ; "level 2 (n 20): A 5, RD 13, RDT 14" |
| 5.53 | shelf A / RD / RDT | 40 / 42 / 39 of 60 | spS:147 | "success: A 40/60, RD 42/60, RDT 39/60" |
| 5.54 | shelf RDT vs A | −1 (7 : 8), p 1 | spS:148 | "RDT vs A: RDT only 7, A only 8, diff -1, exact McNemar p 1" |
| 5.55 | shelf RD vs A | +2, p 0.7266 | spS:149 | "RD vs A: RD only 5, A only 3, diff +2, exact McNemar p 0.7266" |
| 5.56 | shelf RDT vs RD | −3, p 0.6072 | spS:150 | "RDT vs RD: RDT only 6, RD only 9, diff -3, exact McNemar p 0.6072" |
| 5.57 | shelf by layer, A / RD / RDT | 7/7/8; 18/20/18; 15/15/13 | spS:151–153 | "level 0 (n 20): A 7, RD 7, RDT 8" ; "level 1 (n 20): A 18, RD 20, RDT 18" ; "level 2 (n 20): A 15, RD 15, RDT 13" |
| 5.58 | criterion (RDT − A >= +10 and p < 0.05) | piano True; button True; shelf False | spS:131 ; spS:145 ; spS:158 | "criterion (RDT - A >= +10 and p < 0.05): True" (piano and button) ; "criterion (RDT - A >= +10 and p < 0.05): False" (shelf) |
| 5.59 | old-stance SONIC, piano A / RD / RDT (for comparison) | 6 / 49 / 60; RDT vs A +54, p 1.11e-16 | stance:93–94 | "success: A 6/60, RD 49/60, RDT 60/60" ; "RDT vs A: RDT only 54, A only 0, diff +54, exact McNemar p 1.11e-16" |
| 5.60 | old-stance SONIC, button A / RD / RDT | 7 / 11 / 24; RDT vs A +17, p 1.526e-05 | stance:102–103 | "success: A 7/60, RD 11/60, RDT 24/60" ; "RDT vs A: RDT only 17, A only 0, diff +17, exact McNemar p 1.526e-05" |
| 5.61 | old-stance SONIC, shelf A / RD / RDT | 39 / 29 / 31; RDT vs A −8, p 0.09625 | stance:112–113 | "success: A 39/60, RD 29/60, RDT 31/60" ; "RDT vs A: RDT only 5, A only 13, diff -8, exact McNemar p 0.09625" |
| 5.62 | paired old vs new, SONIC A | piano 12 : 4 (p 0.07681); button 4 : 6 (p 0.7539); shelf 11 : 10 (p 1) | spS:129 ; spS:143 ; spS:156 | "paired A this stance vs start-at-stance (targeted_stance): this only 12, earlier only 4, exact McNemar p 0.07681" ; "this only 4, earlier only 6, exact McNemar p 0.7539" ; "this only 11, earlier only 10, exact McNemar p 1" |
| 5.63 | paired old vs new, SONIC RDT | piano 0 : 3 (p 0.25); button 15 : 16 (p 1); shelf 13 : 5 (p 0.09625) | spS:130 ; spS:144 ; spS:157 | "this only 0, earlier only 3, exact McNemar p 0.25" ; "this only 15, earlier only 16, exact McNemar p 1" ; "this only 13, earlier only 5, exact McNemar p 0.09625" |
| 5.64 | caveat: SONIC piano chosen stance has weak direct-command base | chosen A 10 / 30; neighbour (0.28, −0.17) has 18 / 30; estimate (review) RDT − A about +25 if moved | spS:181 ; spS:201 (review) | "选中一个对基线偏弱的站位会抬高 RDT − A（按开发局比例估，换到 −0.17 时差值可能从 +43 降到 +25 左右，仍显著，没跑）" |
| 5.65 | caveat: button and shelf chosen at outer edge of grid | 0.42 m stand is the outermost | spS:168 | "按钮、书架的选点仍在站距的最外圈（0.42 m）" |
| 5.66 | caveat: shelf chosen by max A on 20 stances; dev 23 / 30 → test 40 / 60 | winner's curse (note) | spS:182 | "书架是在 20 个站位里取直接发命令最多的，开发局 23 / 30 到测试局回落到 40 / 60（赢家诅咒）" |
| 5.67 | caveat: SONIC start heading differs from seed | −7.4 deg; position up to 5.7 cm (ScaleBFM < 0.1 deg) | stance:147 (review) | "SONIC 实际的起始朝向比种子给的偏约 −7.4°，位置最多偏 5.7 cm" |
| 5.68 | caveat: SONIC has no closed-loop real-hand check | none | stance:25 | "SONIC 没有真实手位置的闭环对照" |
| 5.69 | review verdict | evidence insufficient (criterion 1 holds; two sentences narrowed) | spS:218 | "判决：证据不足" |

### 5c. In-place dev (old stance) table, both controllers

| id | item | value | file:line | verbatim quote |
|---|---|---|---|---|
| 5.70 | in-place dev success A / RD / RDT, ScaleBFM and SONIC (old stance, 30 episodes) | ScaleBFM piano 0 / 0 / 9, button 0 / 5 / 17, shelf 11 / 18 / 17; SONIC piano 2 / 23 / 30, button 2 / 6 / 12, shelf 16 / 11 / 12 | stance:32–34 | table row at stance:32 ("钢琴（1.5 / 2 倍各 15）", "0 / 0 / 9", "2 / 23 / 30"); table cells not quoted with pipes |
| 5.71 | CORRECTED: SONIC shelf dev A | table 16 (end-state) → 18 (45 s) | stance:34 and stance:147 | table cell "16 / 11 / 12" (stance:34) ; "开发局表里 SONIC 书架 A 的 16 是结束时的成功数，45 s 的是 18" (stance:147) — CORRECTED |
| 5.72 | in-place design: start pattern and rationale | fixed stance + random offset chosen after dev results | stance:22 | "原地开始、随机偏移、钢琴 0.28 m 都是在开发局上看过结果才定的" |
| 5.73 | in-place predicted in-range counts | D2 piano 30/30, button 30/30, shelf 26/30; D_S 30/30, 30/30, 25/30 | stance:36 | "在范围内：D2 钢琴 30 / 30、按钮 30 / 30、书架 26 / 30；D_S 30 / 30、30 / 30、25 / 30" |

## 6. Dex1 hand-mass bias (dex1_mass_20261201)

| id | item | value | file:line | verbatim quote |
|---|---|---|---|---|
| 6.01 | Dex3 whole-hand mass and CoM | Dex3 0.7811 kg, CoM x 0.0988 m | mass:26 | "Dex3 0.7811 kg，重心在腕系 x 0.0988 m" |
| 6.02 | Dex1 whole-hand mass and CoM | Dex1 0.6310 kg, CoM x 0.0958 m | mass:26 | "Dex1 0.6310 kg，重心 x 0.0958 m" |
| 6.03 | mass difference | 150 g (stated); 150.1 g added as point mass per hand | mass:27 ; mass:32 | "手轻 150 g，是两台机器人在手臂负载上唯一的差别" ; "每只手缺的 150.1 g 作为点质量" |
| 6.04 | mass-match check | hand mass difference < 0.1 g; CoM < 0.1 mm; whole robot 36.165 kg | mass:33 | "整机质量 36.165 kg，和 Dex3 版相同" |
| 6.05 | inertia not matched | second moment not aligned term by term | mass:34 | "手的二阶矩（惯量）没有逐项对齐" |
| 6.06 | mechanism check (log lines) | off 0 lines; on 60 lines (piano, button, shelf each) | mass:115–116 | "'TG_DEX1_MASS_MATCH: right hand' lines in the logs 0" ; "'TG_DEX1_MASS_MATCH: right hand' lines in the logs 60" |
| 6.07 | piano RDT pregrasp tip z landed − predicted, mass off → on | 1.25 → 0.38 cm; per-episode on − off median −0.92 cm; lower in 29/30 | mass:121 | "tip z landed - predicted median off 1.25, on 0.38 cm; per-episode on - off median -0.92 cm, lower in 29/30" |
| 6.08 | button RDT pregrasp tip z, mass off → on | 0.82 → −0.36 cm; per-episode −1.21 cm; lower in 30/30 | mass:130 | "tip z landed - predicted median off 0.82, on -0.36 cm; per-episode on - off median -1.21 cm, lower in 30/30" |
| 6.09 | shelf RDT pregrasp tip z, mass off → on | 0.98 → −0.13 cm; per-episode −0.93 cm; lower in 27/30 | mass:139 | "tip z landed - predicted median off 0.98, on -0.13 cm; per-episode on - off median -0.93 cm, lower in 27/30" |
| 6.10 | piano RDT entry tip z, mass off → on | 1.48 → 1.15 cm; per-episode −0.14 cm; lower in 29/30 | mass:122 | "tip z landed - predicted median off 1.48, on 1.15 cm; per-episode on - off median -0.14 cm, lower in 29/30" |
| 6.11 | button RDT entry tip z, mass off → on | 1.63 → 0.28 cm; per-episode −1.36 cm; lower in 30/30 | mass:131 | "tip z landed - predicted median off 1.63, on 0.28 cm; per-episode on - off median -1.36 cm, lower in 30/30" |
| 6.12 | shelf RDT entry tip z, mass off → on | 1.14 → −0.23 cm; per-episode −1.08 cm; lower in 29/30 | mass:140 | "tip z landed - predicted median off 1.14, on -0.23 cm; per-episode on - off median -1.08 cm, lower in 29/30" |
| 6.13 | summary, pregrasp drop (off → on; drop; %) | piano 1.25 → 0.38, drop 0.87 (70%); button 0.82 → −0.36, drop 1.18 (144%); shelf 0.98 → −0.13, drop 1.11 (113%) | mass:162–166 | "三个场景降幅都 ≥ 60%，逐局下降中位数都 ≥ 0.6 cm" (conclusion line, mass:166) |
| 6.14 | RDT success, mass off → on | piano 24 → 24 (3 : 3); button 11 → 17 (7 : 1, p 0.07031); shelf 18 → 21 (4 : 1, p 0.375) | mass:120 ; mass:129 ; mass:138 | "RDT: success off 24/30, on 24/30; on only : off only = 3:3 (diff +0, p 1, n 30)" ; "RDT: success off 11/30, on 17/30; on only : off only = 7:1 (diff +6, p 0.07031, n 30)" ; "RDT: success off 18/30, on 21/30; on only : off only = 4:1 (diff +3, p 0.375, n 30)" |
| 6.15 | A success, mass off → on | piano 0 → 2 (p 0.5); button 0 → 0; shelf 10 → 12 (p 0.625) | mass:117 ; mass:126 ; mass:135 | "A: success off 0/30, on 2/30; on only : off only = 2:0 (diff +2, p 0.5, n 30)" ; "A: success off 0/30, on 0/30" ; "A: success off 10/30, on 12/30; on only : off only = 3:1 (diff +2, p 0.625, n 30)" |
| 6.16 | effect on success (author statement) | not significant | mass:186 | "都不显著。" |
| 6.17 | walk-stop shift from mass match (median) | piano 0.88; button 1.39; shelf 1.05 cm | mass:117 ; mass:126 ; mass:135 | "walk stop on - off median 0.88 cm" ; "walk stop on - off median 1.39 cm" ; "walk stop on - off median 1.05 cm" |
| 6.18 | correlation, walk-stop shift vs per-episode z drop | +0.22 / −0.43 / −0.12 (piano / button / shelf) | mass:272 (review) | "停步位移和逐局降幅的相关系数是 +0.22 / −0.43 / −0.12" |
| 6.19 | prior (pre-registered) hypothesis basis: walk-in matchstart z medians | pregrasp 1.55 / 1.28 / 1.21; entry 1.51 / 1.69 / 1.32 cm | mass:20–22 | "第一下（悬空）：钢琴 1.55、按钮 1.28、书架 1.21 cm" ; "入键：1.51、1.69、1.32 cm" |

## 7. targeted_matchstart_20261201 (ScaleBFM, in-place at the walk-in stop pose)

| id | item | value | file:line | verbatim quote |
|---|---|---|---|---|
| 7.01 | alignment, match vs walk source pose (all scenes) | pelvis xy median 0.91 cm (max 0.91); yaw median 0.08 deg | ms:66 ; ms:77 ; ms:88 | "alignment match A: pelvis xy median 0.91 cm, max 0.91; yaw median 0.08 deg, max 0.13" |
| 7.02 | walk reproduction vs source | 0 of 60 differ (A and RDT, all scenes) | ms:67 | "reproduction walk A vs source: 60 common, success differs 0, stage errors differ 0" |
| 7.03 | piano A / RDT, walk and match | walk A 0/60, walk RDT 42/60; match A 0/60, match RDT 14/60 | ms:70–73 | "walk  A  : success 0/60" ; "walk  RDT: success 42/60" ; "match A  : success 0/60" ; "match RDT: success 14/60" |
| 7.04 | piano paired, match vs walk (A; RDT) | A 0:0 (p 1); RDT 2:30 (diff −28, p 2.463e-07) | ms:74–75 | "A: match only : walk only = 0:0 (diff +0, p 1, n 60)" ; "RDT: match only : walk only = 2:30 (diff -28, p 2.463e-07, n 60)" |
| 7.05 | button A / RDT, walk and match | walk A 0, walk RDT 27; match A 3, match RDT 30 | ms:81–84 | "walk  A  : success 0/60" ; "walk  RDT: success 27/60" ; "match A  : success 3/60" ; "match RDT: success 30/60" |
| 7.06 | button paired, match vs walk | A 3:0 (p 0.25); RDT 10:7 (diff +3, p 0.6291) | ms:85–86 | "A: match only : walk only = 3:0 (diff +3, p 0.25, n 60)" ; "RDT: match only : walk only = 10:7 (diff +3, p 0.6291, n 60)" |
| 7.07 | shelf A / RDT, walk and match | walk A 21, walk RDT 48; match A 26, match RDT 39 | ms:92–95 | "walk  A  : success 21/60" ; "walk  RDT: success 48/60" ; "match A  : success 26/60" ; "match RDT: success 39/60" |
| 7.08 | shelf paired, match vs walk | A 12:7 (diff +5, p 0.3593); RDT 3:12 (diff −9, p 0.03516) | ms:96–97 | "A: match only : walk only = 12:7 (diff +5, p 0.3593, n 60)" ; "RDT: match only : walk only = 3:12 (diff -9, p 0.03516, n 60)" |
| 7.09 | piano tip z landed − predicted, RDT, walk vs match | 1.51 vs 1.90 cm (entry tip depth −1.51 vs −1.90) | ms:71 ; ms:73 | "tip z landed - predicted med 1.51 cm" ; "tip z landed - predicted med 1.90 cm" |
| 7.10 | piano target key fraction, walk vs match | 1.03 vs 0.65 | ms:71 ; ms:73 | "target key frac med 1.03" ; "target key frac med 0.65" |
| 7.11 | piano press / touch counts (match vs walk) | pressed 12 vs 24; touched 26 vs 28 | ms:135 | "按下的局 12 对 24，碰到的局 26 对 28，进入段指尖深度 −1.90 对 −1.51 cm" |
| 7.12 | author judgement (piano, button, shelf) | piano 14 vs 42 (criterion 2 in form); button 30 vs 27 (criterion 1); shelf 39 vs 48 (criterion 2 in form) | ms:115–117 | "钢琴：14 对 42，多 2、少 30（p 2.5e-7）→ 形式上落在判据 2" ; "按钮：30 对 27，多 10、少 7（p 0.63）→ 判据 1" ; "书架：39 对 48，多 3、少 12（p 0.035）→ 形式上落在判据 2" |
| 7.13 | A-only direct command, description | piano 0 vs 0; button 3 vs 0; shelf 26 vs 21 (p 0.36) | ms:120 | "钢琴 0 对 0，按钮 3 对 0，书架 26 对 21（p 0.36）" |
| 7.14 | command-time distance, shelf (median) | match 5.35 cm forward drift; walk 0.38 cm (review) | ms:253 | "书架 match 在命令前向前漂了中位数 5.35 cm，walk 是 0.38 cm" |
| 7.15 | command-frame index, piano and shelf | piano walk 283 vs match 64; shelf 564 vs 325 (review) | ms:250 | "钢琴中位数 walk 283 帧，match 64 帧。书架 564 对 325" |
| 7.16 | review paired Wilcoxon on tip z (piano / button / shelf) | p 0.009 / 0.31 / 0.105 | ms:179 (review) | "逐局配对 Wilcoxon 检验：钢琴 p=0.009（中位差 +0.43 cm），按钮 p=0.31（+0.12 cm），书架 p=0.105（+0.59 cm）" |
| 7.17 | review, offset along heading | +0.885 / +0.89 / +0.887 cm forward; lateral −0.20 cm | ms:186 (review) | "沿朝向 +0.885 / +0.89 / +0.887 cm（钢琴 / 按钮 / 书架）" |
| 7.18 | review, piano success vs failure tip error | walk 1.50 / 1.52; match 1.82 / 1.91 cm | ms:180 (review) | "walk 内成功局 1.50、失败局 1.52 cm。match 内成功 1.82、失败 1.91 cm" |
| 7.19 | review, mean tip z (walk / match, shelf) | 2.54 / 2.60 cm | ms:178 (review) | "walk 2.54，match 2.60 cm" |
| 7.20 | per-level results (lower / middle / upper; 2 / 3 / 5 cm; 1.5x / 2x) | not reported | — | NOT FOUND |

## Not found

- 4.28 wrist attitude error per arm (A / RD / RDT, deg): not reported per arm anywhere in the 7 experiment files; only the D2 label value 3.5–5.5 deg on the Dex1 dev set (4.01).
- 4.29 D_S (SONIC) attitude error: not reported.
- 4.30 lateral error on the test set, per arm: only dev values exist (4.05, 4.10, 4.11).
- 4.31 depth error along the push, walk-in test, A and RD (piano, button, shelf): not reported; only RDT entry depth (4.15) and mass-run A depth (4.18, 4.19) exist.
- 4.20 mass-run A tip depth for shelf: not computed (n 0 in mass:136–137).
- 7.20 matchstart per-level (layer / diameter / 1.5x-2x) results: not reported.
- 3.21 Dex3 button RDT arm: not run (Dex3 test has A and RD only).
- Piano dev palm median per arm: not in the 7 experiment files (the round-2 numbers are in design and were excluded by scope).

## Corrections and conflicts (summary)

- CORRECTED rows (2): 3.23 (Dex1 dev shelf RD, 18 → 19), 5.71 (SONIC shelf dev A, 16 → 18).
- CONFLICT rows (7, four disagreements):
  - C1 button push depth: 1.16 (design, 1.5 cm behind face) vs 1.17 (experiment, 1.5 × stroke).
  - C2 shelf layout: 1.27 (design, tight/loose opening) vs 1.29 (executed, open three layers, no panels or lip; design rows 1.24–1.26 also describe panels and lip).
  - C3 shelf test partition: 1.28 (design, 3 layers × tight/loose × 10) vs 1.30 (executed, 3 layers × clearance 12 / 24 cm × 10).
  - C4 shelf dev partition: 1.28 (design, 30 = 5 per cell) vs 1.31 (executed, 30 = 10 per layer).
- Recorded as written, not conflicts: 2.07 vs 2.08 (14.3 cm vs 14 cm, same file, rounding); 4.02 (recorded 1.5–2.2 cm; caller expected 1.5–2 cm); 4.02 (walk-in dev, D2 on Dex1, "数据范围内 100 %") and 5.73 (in-place dev, "书架 26 / 30") are different start conditions, so the in-range counts are not compared.

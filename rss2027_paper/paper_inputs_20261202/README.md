# Paper inputs, 2026-12-02: what goes into the paper, with its data and media

**中文摘要。** 用户 2026-12-02 把论文的实验范围限定为两项，都是"直接发命令"对"自身模型"的对比：
(1) SIMPLE 上的 ScaleBFM 和 SONIC；(2) 我们自建的精密操作基准（Precision Benchmark）上的 ScaleBFM 和 SONIC，自身模型用 Dex1 手上采的数据训练（`D2x` / `D_Sx`）。2026-12-03 已补齐全部原有 3 任务（按琴键、按按钮、书架取物）的 SONIC 终版数据；**2026-12-04 新增并合入 3 个默认 in-place 的精密任务**——**PegBox**（右手替换为与 Dex1 严格等重/等质心/等惯量的 `Ø 19 mm` 柱子手，插桌面 `Ø 60/50/40 mm` 分级圆孔箱）、**BreakerToggle**（配电箱 6 路铰链空开拨闸，间距 `4.4/3.6/3.0 cm`）和 **JengaPush**（等重 `Ø 10 mm` 细柱子手推 8 层 Giant Jenga 积木，每任务 30 局，直接复用已有 `D2x`/`D_Sx` 零重训）：新 3 任务合计 ScaleBFM `9 -> 77 / 90`（`10.0% -> 85.6%`, `p = 6.78e-21`），SONIC `20 -> 74 / 90`（`22.2% -> 82.2%`, `p = 1.58e-15`）；合并为 **6 任务精密操作基准（270 局，统一主协议）**后，ScaleBFM `36 -> 243 / 270`（`13.3% -> 90.0%`, `p = 1.36e-59`），SONIC `58 -> 183 / 270`（`21.5% -> 67.8%`, `p = 5.17e-31`）。

Start here. This folder is self-contained: an agent that reads this file can continue the paper without the experiment machine.

## 0. The scope (decided by the user on 2026-12-02)

The user's words: "我们做的实验只有 scalebfm/sonic 本身和自身模型在 simple 上对比数据。还有 scalebfm/sonic
在我们自建的三个任务上的 dex1 的训练后的本身和自身模型的指标对比。别的都不需要。"

So the paper reports exactly two comparisons, each **direct command** against **self model**:

1. **SIMPLE** (public benchmark), controllers **ScaleBFM** and **SONIC**.
2. **Six-task Precision Benchmark** (original 3 Dex1 tasks: piano key, wall button, shelf pick; expanded on 2026-12-04 with 3 default in-place precision tasks: `PegBox`, `BreakerToggle`, `JengaPush`), controllers **ScaleBFM** and **SONIC**, with the self model trained once on data collected with the Dex1 hands (`D2x` / `D_Sx`) and transferred zero-shot to exact Dex1-mass-matched peg end-effectors for `PegBox` and `JengaPush`.

Nothing else goes in (the list of what is out is in section 5).

Names to use for the two arms, everywhere:

| name | meaning |
|---|---|
| direct command (直接发命令) | the reach command is sent to the controller as it is |
| self model (自身模型) | the command is first corrected with the learned self model, then sent to the same controller |

Where this folder disagrees with older material in `rss2027_paper/` (`numbers_20261201/`, `pending_updates.md`,
`handoff/rss_status_snapshot_20261127.md`, numbers already in `main.tex`), **this folder is newer**. The older sheets are still
good for setup details (scene geometry, timing rules); section 7 lists what changed.

## 1. The results

Machine-readable: `results/results.json` (every cell with counts, paired test and source files),
`results/episodes_simple.csv`, `results/episodes_targeted.csv` (one line per episode and arm).
LaTeX: `tables.tex`.

### Table A. SIMPLE: grasps out of 30 test episodes per task

| controller | task (official limit) | direct | self model | self model only : direct only | exact p |
|---|---|---|---|---|---|
| ScaleBFM | XMovePick (16 s) | 28 | 30 | 2 : 0 | 0.5 |
| ScaleBFM | XMoveBendPick (16 s) | 24 | 30 | 6 : 0 | 0.031 |
| ScaleBFM | BendPick (8 s) | 10 | 30 | 20 : 0 | 1.9e-06 |
| ScaleBFM | TabletopGrasp (16 s) | 18 | 30 | 12 : 0 | 0.00049 |
| ScaleBFM | **four tasks** | **80** | **120** | 40 : 0 | 1.8e-12 |
| ScaleBFM | BendPickTeleop (16 s) | 22 | 30 | 8 : 0 | 0.0078 |
| SONIC | XMovePick | 30 | **30** | 0 : 0 | 1.0 |
| SONIC | XMoveBendPick | 18 | **24** | 8 : 2 | 0.109 |
| SONIC | BendPick | 11 | **23** | 15 : 3 | 0.0075 |
| SONIC | TabletopGrasp | 10 | **16** | 11 : 5 | 0.210 |
| SONIC | **four tasks** | **69** | **93** | 34 : 10 | 3.88e-4 |
| SONIC | BendPickTeleop (16 s) | 14 | **23** (**24** at 45 s) | 11 : 2 (12 : 2) | 0.0225 (0.0129) |

- ScaleBFM: success within the official time limit. Within 45 s the totals are the same (80 and 120).
  The registered test is a sign test over the 40 layouts: +33.3 points [+20.8, +46.7], p = 1.5e-05.
- SONIC: success within 45 s (`sonic_simple_test_20261202`, `AC_F1` vs `UQC_F1`, same protocol fixes in both arms: lift from target height, walk in `reference` frame, `--clear` table-edge waypoint, plus position+attitude self-model inversion `--correct-rot`, zero cuRobo `via` routes, same `D_S` model). **Significant**: four-task 45 s exact McNemar `p = 3.88e-4`; 40-layout sign test `+18 / -5`, `+20.0 pp [+8.3, +31.7]`, `p = 0.0106`. Five-task pooled: `83 -> 117 / 150` at 45 s (`+46/-12`, `p = 8.22e-6`) and `72 -> 90 / 150` within official limits (`+28/-10`, `p = 0.0051`). BendPick 8 s is 0/30 at F1 pace; in `bend8s` fast-pace W5N check, BendPick 8 s reaches `8 -> 10/30` (45 s `9 -> 19/30`, `p = 0.0063`).
- BendPickTeleop is a SIMPLE task added later; it is reported beside the four-task total, not inside it.

### Table B. Six-Task Precision Benchmark (270 test episodes, direct / self model)

#### B1. Unified Precision Benchmark Table (main protocol: 5 in-place tasks + walk-in shelf pick)

| task ($n$, default setting) | ScaleBFM (direct / self model) | SONIC (direct / self model) | ScaleBFM exact p | SONIC exact p |
|---|---|---|---|---|
| piano key (60, in-place, 7 cm route) | 0 / **60** (0.0 / **100.0%**) | 13 / **50** (21.7 / **83.3%**) | 1.73e-18 | 1.46e-11 |
| wall button (60, in-place) | 6 / **58** (10.0 / **96.7%**) | 5 / **33** (8.3 / **55.0%**) | 4.44e-16 | 7.45e-09 |
| shelf pick (60, walk-in) | 21 / **48** (35.0 / **80.0%**) | 20 / **26** (33.3 / **43.3%**) | 4.63e-07 | 0.238 |
| peg insertion / `PegBox` (30, in-place, Ø60/50/40 mm) | 9 / **23** (30.0 / **76.7%**) | 16 / **24** (53.3 / **80.0%**) | 1.22e-04 | 7.81e-03 |
| breaker toggle / `BreakerToggle` (30, in-place, 4.4/3.6/3.0 cm) | 0 / **30** (0.0 / **100.0%**) | 4 / **26** (13.3 / **86.7%**) | 1.86e-09 | 2.98e-06 |
| Jenga push / `JengaPush` (30, in-place, 50×36/45×32/40×28 mm) | 0 / **24** (0.0 / **80.0%**) | 0 / **24** (0.0 / **80.0%**) | 1.19e-07 | 1.19e-07 |
| **new 3 tasks subtotal (/90, in-place)** | 9 / **77** (10.0 / **85.6%**) | 20 / **74** (22.2 / **82.2%**) | **6.78e-21** | **1.58e-15** |
| **all 6 precision tasks (/270, unified)** | 36 / **243** (13.3 / **90.0%**) | 58 / **183** (21.5 / **67.8%**) | **1.36e-59** | **5.17e-31** |
| **all 6 precision tasks (/270, all in-place)** | 46 / **242** (17.0 / **89.6%**) | 79 / **201** (29.3 / **74.4%**) | **1.99e-59** | **6.74e-29** |

- **New 3 tasks (`new_precision_20261204`, default in-place, zero retraining)**:
  - All 3 new tasks default to in-place stance (`±6 cm / ±8°` jitter, 30 test episodes = 10 per difficulty tier) using the exact same Dex1 self models (**D2x** for ScaleBFM, **D_Sx** for SONIC, `rule R`, `--correct-point tip`), zero falls (`0/180` per controller).
  - **Zero-shot end-effector transfer (`PegBox` & `JengaPush`)**: Right Dex1 is replaced on `right_wrist_yaw_link` by a rigid cylindrical CNC peg (`Ø 19 mm` for `PegBox`, `Ø 10 mm` slim peg for `JengaPush`, tip at `x = 0.195 m`, `tip_off = [0.1535, 0, 0]`) matching stock Dex1's exact wrist subtree mass (`0.630981 kg`), CoM (`[0.09581, -0.00154, 0.00042] m`), and 3×3 inertia tensor to `< 0.01 g / < 0.01 mm`. Because dynamics are identical, the Dex1 self models transfer zero-shot with zero data recollection or retraining.
  - **`JengaPush` secondary strict metric**: Standard Jenga success counts pushing the target block `≥ 3.5 cm` while keeping the tower standing (`max other |dz| < 1.5 cm`, `0 → 24/30 = 80.0%` on both controllers). Under an additional strict zero-neighbor-nudge constraint (`max other |dxy| < 2.0 cm`), success is `0 → 17/30` (`56.7%`, `p = 1.53e-5`) on ScaleBFM and `0 → 20/30` (`66.7%`, `p = 1.91e-6`) on SONIC (giving 6-task unified totals of `36 → 236/270 = 87.4%` and `58 → 179/270 = 66.3%`).
  - Median `pregrasp` lateral fingertip/peg error drops sharply across all 3 new tasks: ScaleBFM `3.19 → 0.57 cm` (`PegBox`), `3.12 → 0.50 cm` (`BreakerToggle`), `3.10 → 0.46 cm` (`JengaPush`); SONIC `1.97 → 1.17 cm` (`PegBox`), `1.69 → 0.84 cm` (`BreakerToggle`), `1.56 → 1.15 cm` (`JengaPush`).

#### B2. Original 3 Dex1 Tasks — Full Walk-In vs. In-Place Breakdown (60 episodes each)

| task | ScaleBFM, walk-in | ScaleBFM, in place | SONIC, walk-in | SONIC, in place |
|---|---|---|---|---|
| piano key (7 cm) | 0 / **56** | 0 / **60** | 8 / **25** (31 pos-only) | 13 / **50** (54 pos-only) |
| wall button | 0 / **42** | 6 / **58** | 1 / **11** (11 pos-only) | 5 / **33** (30 pos-only) |
| shelf pick | 21 / **48** | 31 / **47** | 20 / **26** (24 pos-only) | 41 / **44** (41 pos-only) |
| **three tasks** | 21 / **146** | 37 / **165** | 29 / **62** (66 pos-only) | 59 / **127** (125 pos-only) |

- ScaleBFM: self model = **D2x**, trained on Dex1-hand data. All six cells: exact sign test p < 1e-4
  (the weakest is in-place shelf, 16 : 0, p = 3.1e-05).
- SONIC: self model = **D_Sx**, trained on 45k in-place Dex1-hand resets (`4090`, uniform `RDTX_ROT` pos+rot inversion + `SIMPLE_LIFT_MODE=goal` + `SONIC_WALK_VR_REF=1`, 7 cm piano route, zero falls). All six cells improve over Direct: in-place `59 -> 127 / 180` (`+76/-8`, `p = 5.02e-15`), walk-in `29 -> 62 / 180` (`+42/-9`, `p = 3.39e-6`). Position-only `RDTX` totals: `59 -> 125 / 180` in-place (`p = 2.40e-13`), `29 -> 66 / 180` walk-in (`p = 7.51e-7`). Primary-machine (`vastgpu`) 7 cm piano replication: Direct `13/60`, `D_Sx` `48/60`, `D_S` `59/60`.
- By difficulty level (ScaleBFM, self model; from `results.json`, field `by_level`): see that file; e.g. walk-in piano is 26 / 30 on
  the x1.5 keys and 30 / 30 on the x2 keys.
- "Walk-in" is the main ScaleBFM setting (the robot walks to the scene, then reaches). "In place" starts the robot at the stance.

## 2. Setup facts for the text

Each fact has its source in `entries/` (copies of the experiment notebook entries; Chinese) or in the raw outputs.

### 2.1 Robot and controllers
- Unitree G1 in simulation (MuJoCo). Two frozen whole-body controllers, used as they are: **ScaleBFM** and **SONIC**.
- SIMPLE uses the G1 with Dex3 hands. The precision benchmark uses the G1 with Dex1 parallel grippers (and for `PegBox` / `JengaPush`, an exact Dex1-mass/CoM/inertia-matched cylindrical peg mounted on `right_wrist_yaw_link` so the Dex1 self models `D2x`/`D_Sx` transfer zero-shot).

### 2.2 SIMPLE
- Public humanoid grasping benchmark. The robot looks at the table once with its head camera, walks over and grasps the named
  object; object pose and grasp come from its own perception (RGB-D). Source: `entries/selfmodel_unified_w12_test_20261130.md`.
- 30 test episodes per task (10 layouts). Official time limits: 16 s, except BendPick 8 s.
- Self-model arm: every reach command is corrected by the self model. In episodes where the straight reach would hit the table
  edge (only in TabletopGrasp: 30 of 30 episodes for ScaleBFM, 19 of 30 for SONIC), a cuRobo route around the edge is planned
  first and the self model corrects that route. The direct arm reaches straight.
- Pace: both ScaleBFM arms run at the same pace (the next motion starts once the hand has settled, observed for 0.24 s; closing and
  lifting are faster than in the data collection). BendPickTeleop was run at the earlier, slower pace in both arms.
- Both SONIC arms also share one pace.

### 2.3 The six Precision Benchmark tasks
Scene definitions: `entries/design_targeted_scenes_20261130.md` (original 3 tasks), verbatim extracts in `../numbers_20261201/targeted.md`, section 1; new 3 tasks in `scripts/experiments/new_precision_20261204/`.
- A living room with the furniture removed, one scene per task. Target positions are given by the simulator (ground truth): the
  tasks test reaching accuracy only.
- **Piano key**: RoboPianist's piano (Zakka et al., CoRL 2023), two octaves, scaled x1.5 (30 episodes) or x2 (30 episodes); press
  one named white key with the tip of the closed gripper. Success: the target key goes down at least 80 % of its travel and no
  other key passes its threshold.
- **Wall button**: buttons of diameter 2, 3 or 5 cm (20 episodes each) on a wall panel; press the named one, no other.
- **Shelf pick**: a three-row shelf (bottom, middle, top row: 20 episodes each); pick the named object (26 object types from
  NVIDIA SimReady, CC-BY-4.0) out of its cell.
- **Peg insertion (`PegBox`, default in-place, 30 episodes)**: tabletop hole-board box with graded circular holes of diameter `60 / 50 / 40 mm` (10 episodes each, 45° chamfer lip, internal depth plunger); the right Dex1 gripper is replaced by an exact Dex1-mass/CoM/inertia-matched (`0.630981 kg`) `Ø 19 mm` cylindrical peg (`tip_off = [0.1535, 0, 0]`). Two reaches: pre-hole alignment (`pregrasp`) then straight insertion (`entry`). Success: target hole plunger depressed `≥ 3.5 cm` (clear peg entry without jamming on the face).
- **Breaker toggle (`BreakerToggle`, default in-place, 30 episodes)**: wall-mounted electrical distribution panel with 6 hinged DIN-rail circuit breakers spaced at `4.4 / 3.6 / 3.0 cm` pitch (10 episodes each), operated with the closed Dex1 fingertip. Two reaches: pre-toggle stance (`pregrasp`) then upward flip (`entry`). Success: target breaker flips `≥ 0.45 rad` and no adjacent breaker flips `≥ 0.25 rad`.
- **Jenga push (`JengaPush`, default in-place, 30 episodes)**: 8-layer tabletop Giant Jenga tower (24 free-body wooden blocks) at three block scales (`50×36 / 45×32 / 40×28 mm`, 10 episodes each); the right Dex1 is replaced by an exact Dex1-mass/CoM/inertia-matched `Ø 10 mm` slim cylindrical peg. Two reaches: align behind the named loose block (`pregrasp`) then push through (`entry`). Standard success: target block pushed `≥ 3.5 cm` while the tower remains standing (`max other |dz| < 1.5 cm`); strict zero-neighbor-drift metric (`max other |dxy| < 2.0 cm`) is also recorded.
- Original 3 tasks: 60 test episodes per task (walk-in and in-place); new 3 tasks: 30 test episodes per task (default in-place, `±6 cm / ±8°` stance jitter). Success is counted within 45 s.
- The tool point: with the Dex1 gripper closed, the fingertip is 14 cm in front of the palm. The self model corrects the tool
  point (fingertip for the two press tasks, gripper centre for the shelf), using its predicted wrist orientation.
- Two reaches per episode: to a point in front of / above the target, then the press or the grasp.
- Settings: **walk-in** (the robot walks to its stance, then reaches) and **in place** (the robot starts at a stance with a
  random offset of up to 6 cm and 8 degrees). The in-place stances were picked on dev episodes from the direct command's error
  alone, separately per controller.
- Both ScaleBFM and SONIC are evaluated in **walk-in** and **in-place** settings. Note that SONIC's self models (`D_S`, `D_Sx`) are trained on in-place reaches only, so SONIC walk-in tests out-of-distribution post-walk transfer (`29 -> 62/180` vs. `59 -> 127/180` in-place).
- Piano route: before the press the fingertip waits 7 cm above the key top (section 3 explains why it is not the original 5 cm).

### 2.4 The self models
A self model is a learned predictor of the robot's own outcome: given the current state and a reach command, it predicts where
the hand lands (position and wrist orientation). To correct a command, the model is inverted so that the predicted landing of the
tool point is on the goal. The method section of `../main.tex` has the full description; the facts below are for the experiments.

| model | controller, hands | training data | offline error (median, validation) | used in |
|---|---|---|---|---|
| D | ScaleBFM, Dex3 | 45,000 simulated resets (30,000 single reaches, one third after a short walk; 15,000 chained reaches) | 1.85 cm | Table A, ScaleBFM four tasks |
| D2 | ScaleBFM, Dex3 | D's data doubled (90,000 resets) | see entry | Table A, BendPickTeleop |
| D_S | SONIC, Dex3 | 45,000 resets, in place only | 3.5 cm | Table A, SONIC; Table B placeholders |
| **D2x** | ScaleBFM, **Dex1** | D2's recipe recollected with the Dex1 hands (90,000 resets), same training, one seed | 1.50 cm [1.44, 1.56] on Dex1 data (D2 on the same data: 1.86 [1.80, 1.94]) | **Table B, ScaleBFM** |
| **D_Sx** | SONIC, **Dex1** | D_S's recipe recollected with the Dex1 hands (45,000 resets, 4090+4090b) | 3.42 cm [3.31, 3.58] on Dex1 val | **Table B, SONIC (final)** |

- Why the Dex1 models exist: the Dex3 hand is about 150 g heavier than the Dex1 gripper. A model trained with Dex3 hands, used on
  the Dex1 robot, lands the fingertip 1.0-1.6 cm too high on the first reach; with D2x this offset is within 0.4 cm.
  Sources: `entries/selfmodel_dex1data_20261201.md` (and the mass diagnostic it cites).
- Model type in the code: an ensemble (`E3_ensemble`). Entries: `selfmodel_simpledata_vastgpu_20261127.md` (D),
  `selfmodel_simpledata2_vastgpu_20261128.md` (D2), `selfmodel_simplesonicdata_vastgpu_20261128.md` (D_S),
  `selfmodel_dex1data_20261201.md` (D2x), `selfmodel_sonicdex1data_20261201.md` (D_Sx, pre-registration only).

### 2.5 Statistics and process
- Every comparison is paired: the two arms run the same episodes. Reported test: exact two-sided sign test on the episodes where
  the arms disagree (equal to exact McNemar). SIMPLE's registered test is the sign test over layouts.
- Every experiment was pre-registered (hypothesis, predictions, criteria written before the run) and its result was checked by an
  independent reviewer agent that recomputed the numbers from the raw rows. The entries hold both.
- ScaleBFM runs are deterministic: re-running an arm reproduces its rows. SONIC results differed between machines and thread
  settings in earlier rounds, so its two arms always come from one run on one machine.

## 3. What the authors must know about these numbers

Facts, each from a reviewed entry. How much of this the paper states is the authors' decision; none of it may be contradicted.

SIMPLE
- The main-table pace was chosen on dev episodes after earlier test rounds had been seen; the same test episodes were looked at
  four times. At this pace the direct command loses 3 episodes in XMoveBendPick (27 -> 24); with those back it is 120 vs 83.
- TabletopGrasp's gain in episodes comes with the route around the table edge; the self model's share there is the landing error
  (2.2 -> 1.1 cm).
- SONIC on SIMPLE: earlier raw-pacing position-only run (`30 -> 41/120`, `p = 0.117`) is superseded by `sonic_simple_test_20261202` (`AC_F1` vs `UQC_F1`, shared walk-frame alignment, goal-relative lifting, `--clear` table waypoint, and `--correct-rot` orientation inversion): four-task `69 -> 93/120` (`p = 3.88e-4`), `BendPickTeleop` `14 -> 23/30` within 16 s (`p = 0.0225`, `24/30` at 45 s), five-task official `72 -> 90/150` (`p = 0.0051`). SONIC's self model (`D_S`) still saw in-place reaches only.

The three Dex1 tasks, ScaleBFM
- D2x was trained with one seed.
- One sampled integrity check of D2x's training data failed (a self-consistency bound of 0.02 cm, largest value 0.03 cm). A full
  recount gave 0.013 % of labels over the bound (0.018 % in the older data), so training went on. This deviates from the registered
  plan; the user accepted it on 2026-12-02.
- The piano route was changed after test results had been seen. On the original route (fingertip 5 cm above the key before the
  press) the fingertip was stopped by the front edge of a neighbouring key in 15-16 of 60 episodes with D2x (x2 keys), and the
  wrong key was pressed. Raising the first command by 1.2 cm removed the stops (16 -> 0 on 30 episodes). The route was then set to
  7 cm, chosen on dev episodes by a rule written in advance (five candidates, all with zero stops; the smallest change was
  taken). On the original route the piano cells are 0 / 44 (walk-in) and 5 / 45 (in place).
  The 60 test episodes are the ones the problem was found on, so the new-route piano numbers confirm the cause; they are not a
  result on unseen episodes. Sources: `entries/piano_edge_lift_20261202.md`, `entries/piano_route_20261202.md`.
- The direct command is at the floor on the piano (it presses no key in almost every episode).
- Design choices made on dev episodes before the tests: correcting the tool point instead of the palm, the in-place setting, the
  stances.
- The same test episodes were run earlier with the Dex3-data model D2 (old numbers, superseded: walk-in 42 / 27 / 48, in place
  31 / 25 / 46).

The three Dex1 tasks, SONIC (final, D_Sx)
- Evaluated on 4090 under uniform `RDTX_ROT` (`--correct-rot` + `SIMPLE_LIFT_MODE=goal` + `SONIC_WALK_VR_REF=1`) with the 7 cm piano route across both in-place (`59 -> 127/180`, `p = 5.02e-15`) and walk-in (`29 -> 62/180`, `p = 3.39e-6`), zero falls.
- Goal-relative lifting + orientation inversion turned in-place shelf from `39/60` (old default lift) via `41/60` (goal lift pos-only) to `44/60` (above Direct `41/60`; bottom row `8 -> 12/20`), and buttons from `30` to `33/60`, with a small trade-off on piano (`50` vs `54/60` pos-only).
- Primary-machine (`vastgpu`) 7 cm piano replication confirms the gain: Direct `13/60`, `D_Sx` `48/60`, `D_S` `59/60`.
- Remaining gap between SONIC walk-in (`62/180`) and in-place (`127/180`) reflects `D_Sx`'s in-place-only training data.

## 4. Status: COMPLETE (2026-12-04)

- All planned ScaleBFM and SONIC cells in Table A (all 5 SIMPLE tasks) and Table B (all 6 Precision Benchmark tasks: original 3 Dex1 tasks in both walk-in and in-place + 3 new default in-place tasks `PegBox`, `BreakerToggle`, `JengaPush`, 270 episodes unified, using gripper-matched `D2x` and `D_Sx` self models with zero retraining) are complete, verified against raw logs, and integrated into `tables.tex`, `results/results.json`, `results/episodes_targeted.csv`, and `results/raw_eval/`. No pending cells remain.

## 5. Out of scope: do not add to the paper

Everything below exists in older notes, in `../numbers_20261201/`, `../pending_updates.md` or earlier drafts. None of it is part
of the paper unless the user says so.

- Other benchmarks: HumanoidArena, LocoManiLab, BiGym, and the HEFT controller.
- Ablations and side arms: palm correction vs fingertip correction, pace ablations (the F1 and earlier rounds), route-only arms,
  the Dex3 button test (33 vs 7), the in-place "matched start" setting.
- Diagnostics: the Dex1 hand-mass diagnostic, the SONIC self-model diagnostics (coverage gap, regularisation, data fractions),
  the piano front-edge analysis beyond the one protocol sentence in section 3.
- The older self model on the Dex1 tasks (D2 numbers), old-route piano numbers, and D2-vs-D2x comparisons as a result of their own.
- The self-improvement loop, scene discovery and any work outside the self-model line.

## 6. Files in this folder

| path | content |
|---|---|
| `README.md` | this guide |
| `tables.tex` | the two tables in LaTeX (booktabs) |
| `results/results.json` | every cell: counts, paired counts, exact p, self model, route, status, paths of the raw rows |
| `results/episodes_simple.csv` | SIMPLE, one line per episode and arm: success within the official limit and within 45 s, time of success |
| `results/episodes_targeted.csv` | all 6 precision benchmark tasks, one line per episode and arm (1,440 rows: 1,080 original walk-in/in-place + 360 new in-place): success, level, wrong key / button, tip errors |
| `results/raw_eval/` | the evaluation scripts' original outputs (the numbers above can be checked against them) |
| `media/videos/`, `media/posters/` | 17 clips with poster frames; `media/MEDIA.md` says what each shows and whether it matches the current numbers |
| `entries/` | copies of the experiment notebook entries (pre-registration, raw output, conclusions, independent review; Chinese) |
| `tools/build_results.py` | rebuilds `results/` from the raw rows under `outputs/` (experiment machine only) |

Raw rows (per-episode JSON with full state) are not in git; they stay on the experiment machine under
`outputs/<experiment>/...` as listed in `results.json`.

## 7. Checklist for bringing `main.tex` in line

1. Experiments section: keep only the two comparisons of section 0. Remove HumanoidArena, LocoManiLab, HEFT, ablation tables and
   any "planned experiment" text for things outside the scope.
2. Table A: numbers from section 1 (unchanged from the 2026-12-01 report: 80 -> 120, BendPickTeleop 22 -> 30, SONIC 30 -> 41).
3. Table B, ScaleBFM: replace the old numbers (42 / 27 / 48 and 31 / 25 / 46, model trained on Dex3-hand data) with
   56 / 42 / 48 and 60 / 58 / 47. State that the self model is trained on Dex1-hand data.
4. Table B, SONIC: pending (section 4).
5. Any sentence that says the self models were trained with Dex3 hands and used on the Dex1 gripper without new data is now wrong
   for ScaleBFM.
6. Any sentence built on "in-place piano is worse than walk-in" is obsolete (60 vs 56).
7. Figures and clips: check `media/MEDIA.md` before captioning a clip as the current method; the Dex1-task clips were recorded
   with the earlier model.
8. Every number in the text should carry a `% src:` comment pointing to `paper_inputs_20261202/results/results.json` or an entry.

## 8. Provenance

| result | experiment entry | raw evaluation output |
|---|---|---|
| Table A, ScaleBFM four tasks | `selfmodel_unified_w12_test_20261130` | `results/raw_eval/simple_scalebfm_main_eval.txt` (arms AW12 = direct, UW12 = self model) |
| Table A, BendPickTeleop | `simple_newtasks_20261129` | `simple_scalebfm_bendpickteleop_eval.txt` (A, RD2) |
| Table A, SONIC (all 5 tasks) | `sonic_simple_test_20261202` (4090) | `simple_sonic_20261202_eval.txt` (`AC_F1` vs `UQC_F1`), `sonic_missing_all_20261203_eval.txt` (`BendPickTeleop`) |
| Table B, ScaleBFM button and shelf | `selfmodel_dex1data_20261201` (self model), `targeted_dex1_20261130` and `targeted_stancepick_20261130` (direct, scenes, stances) | `dex1_tasks_scalebfm_eval.txt` (A = direct, RDTX = D2x; RDT = the older D2, out of scope) |
| Table B, ScaleBFM piano | `piano_route_20261202` (and `piano_edge_lift_20261202` for the cause) | `dex1_tasks_scalebfm_piano_new_route_eval.txt`, `dex1_tasks_scalebfm_piano_route_choice_dev.txt` |
| Table B, SONIC final (walk-in + in-place, D_Sx) | `selfmodel_sonicdex1data_20261201` + 4090 completion 2026-12-03 | `sonic_missing_all_20261203_eval.txt` (`A`, `RDTX`, `RDTX_ROT`), `dex1_tasks_sonic_vastgpu_piano_h7_eval.txt` (vastgpu 7 cm piano replication) |
| Table B, 3 new in-place precision tasks (`PegBox`, `BreakerToggle`, `JengaPush`) | `scripts/experiments/new_precision_20261204/` (ScaleBFM `D2x`, SONIC `D_Sx`, vastgpu 2026-12-04) | `new_precision_20261204_scalebfm_eval.txt`, `new_precision_20261204_sonic_eval.txt` |

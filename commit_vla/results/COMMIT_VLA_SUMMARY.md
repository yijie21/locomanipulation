# Commit-VLA: Learning Motion Continuation vs. Correction from Physical Execution Feedback

> Teacher-free, primitive-free closed-loop motion continuation and correction for humanoid flow-matching VLAs (`GR00T-N1.7` + 50 Hz SONIC) on Unitree G1 36-task LocoMan.

All diagnostics, model selection, and Step A paired-branching harvests were strictly restricted to `train_raw` (`harvest80` / `dev20` disjoint by `rec_name`, `pert_seed ∈ {-1, 0, 1}`). All final evaluations on `eval_official` (`standard30`, fresh unseen `extra_ood` [`pert_seed=3`], and `official_cal40`) were executed strictly blind on frozen checkpoints. Every-tick independent physical fall auditing confirmed **0 physical falls** across all runs below.

---

## 1. Mechanistic Finding: Replanning-Induced Motion Stalling & Action-History Causal Confusion

1. **Replanning-Induced Motion Stalling**: Pretrained `GR00T-N1.7` observes only single-frame 46-D static proprioception (`43` joint positions + `3` projected gravity), without joint velocity, angular velocity, or plan-progress state. Under fast 5 Hz closed-loop replanning (`exec=10`), freshly sampled chunks repeatedly re-initiate whole-body motions from phase 0 (`reset_frac = 44.1%` on blind `eval_official`).
   - On `train_raw` (`N = 360`), failing episodes exhibit `+11.0 pp` higher reset rates already within the early pre-stall window `t <= 150` (`37.6%` vs. `26.6%`).
   - Across `240` bit-exact MuJoCo+SONIC paired `Continue-30` vs. `Replace-10` decisions (`720` rollouts, `0` falls, matched absolute-tick flow noise, 8-sample noise-floor median `SNR = 5.37`), continuing yields **`+12.5 pp` (`W/L = 22/10`)** when the fresh plan resets (`alpha < 0.5, step_norm > 0.08, n = 96`), but **`-0.8 pp` (`W/L = 12/13`)** when it advances (`alpha >= 0.5, n = 129`). `Continue-Wins (n = 34)` and `Replace-Wins (n = 26)` separate cleanly on physical velocity (`qvel_norm`, `ang_vel_norm`, `pelvis_disp10`) and plan projection (`alpha`).
2. **Action-History Causal Confusion**: Conditioning the adapter directly on past raw action tokens (`action[t-10..t-1]`) caused the history projection norm to reach `2.2×` the entire `state_encoder` norm (`11.13` vs. `5.03`), exploiting 50 Hz `action[t] ≈ action[t-1]` autocorrelation and collapsing blind `eval_official` success from `52.3%` to `35.6%` (`-16.7 pp`). Replacing raw action history with pure 92-D proprioceptive velocity (`dq1`, `dq5`, root angular velocity `omega`, projected-gravity delta; no binary `track_err` domain flag) paired with scale-matched plan-suffix conditioning (`suffix_scale = 20.0`, trained with self-consistent noisy suffixes plus 20% stale-override negatives across all 36 base tasks) eliminates causal confusion cleanly.

---

## 2. Step A Harvest (`commit_vla_harvest_r1`, Strictly `train_raw / harvest80`)

- **Protocol**: 8 target tasks × 15 `harvest80` scenes × `pert_seeds ∈ {-1, 0, 1}`, dense branch candidates (`10..260`, min spacing 30 ticks, up to 3 branches/spine), `--use-cont30 --downstream-mode pr_gate_r1`.
- **Yield**: `1,025` paired decisions (`2,050` rollouts, `0/2,050` falls) → **`600` verified LeRobot v2.1 episodes (`308,154` frames)** across all 8 target tasks with balanced supervision: **`+1 Continue-Wins = 102`**, **`-1 Replace-Wins = 119`**, **`0 Both-OK = 379`** (faster-winner deduplicated: `282 cont / 318 repl`).

---

## 3. Held-Out `dev20` 2×2 Ablation (`train_raw`, 105 Unseen `rec_name` × 2 = `210` eps/row)

| Method (`dev20`, 0 falls) | Step A | `vel_suffix` | `ALL` | `RET_nom` | `RET_pert` | `TGT_nom` | `TGT_pert` | `rst%` |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| `70k @ fixed5` (official 0.1 s) | ✗ | ✗ | 44.8% | 89.2% | 64.9% | 35.3% | 19.1% | — |
| `70k @ fixed10` (5 Hz baseline) | ✗ | ✗ | 49.0% | 91.9% | 64.9% | 48.5% | 17.6% | — |
| `CoEvo-P1-LoRA @ fixed10` (privileged teacher) | — | ✗ | 50.5% | 89.2% | 62.2% | 51.5% | 22.1% | — |
| `Base-FT Control (wise) @ fixed10` | ✗ | ✗ | 47.6% | 89.2% | 56.8% | 44.1% | 23.5% | 42.2% |
| `Naive Action-Hist (W1 wise) @ fixed10` | ✓ | hist | 35.2% | 59.5% | 43.2% | 32.4% | 20.6% | 58.0% |
| `BaseOnly + vel_suffix` (Training-Time RTC only) | ✗ | ✓ | 46.7% | 91.9% | 62.2% | 41.2% | 19.1% | 43.2% |
| `Step A + Markov-2B (L16)` (no adapter) | ✓ | ✗ | 53.3% | 89.2% | 67.6% | 47.1% | 32.4% | 36.8% |
| **`Commit-VLA (Step A + vel_suffix L16) @ fixed10`** | **✓** | **✓** | **57.6%** | **91.9%** | **73.0%** | **51.5%** | **36.8%** | **34.3%** |
| **`Commit-VLA @ learned_gate (τ=0.0)`** | **✓** | **✓** | **65.2%** | 89.2% | 75.7% | **66.2%** | 45.6% | 30.0% |
| **`Commit-VLA @ pr_gate_r1`** | **✓** | **✓** | **65.7%** | 89.2% | **81.1%** | 61.8% | **48.5%** | **26.8%** |

---

## 4. Final Strictly Blind `eval_official` Benchmark (`0` Falls Everywhere)

### 4.1 Primary Benchmark (`standard30`, 12 Tasks × 20 Official Scenes × `pert_seed2 & nom` = `480` eps/row)

Paired 95% bootstrap CIs (`5,000` resamples) are computed on identical H20 hardware; `CoEvo` and `70k fixed5` reference rows ran on 4090 under the identical evaluator and seeds.

| Method (`480` eps/row) | Teacher | `ALL` | `Δ vs 70k e10` (`95% CI`) | `TGT_p` | `TGT_n` | `RET_p` | `RET_n` | Worst-Task `Δ` | Calls | ms/call | `rst%` |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `70k @ fixed5` (4090, official default) | None | 41.7% | — | 18.8% | 32.2% | 63.8% | 96.7% | — | — | — | — |
| `70k @ fixed10` (H20 ref) | None | 52.3% | `0.0` | 30.6% | 41.9% | 70.0% | 98.8% | `0.0%` | 81.5 | 184.1 | 44.1% |
| `Abl: Naive Action-Hist @ fixed10` (H20) | None | 35.6% | `-16.7 [-21.9, -11.5]` | 15.0% | 36.9% | 45.0% | 65.0% | `-50.0%` | 93.0 | 148.4 | 57.9% |
| `Abl: BaseOnly + vel_suffix @ fixed10` (H20) | None | 51.0% | `-1.2 [-5.0, +2.5]` | 29.4% | 40.0% | 68.8% | 98.8% | `-15.0%` | 80.9 | 167.7 | 42.2% |
| `CoEvo-R2-FullBase @ fixed10` (4090) | Priv. | 54.8% | — | 31.2% | 51.9% | 66.2% | 96.2% | — | — | — | — |
| `Abl: Step A + Markov-2B L16 @ fixed10` (H20) | None | 57.7% | `+5.4* [+1.2, +9.8]` | 29.4% | 60.6% | 68.8% | 97.5% | `-10.0%` | 80.8 | 176.9 | 37.1% |
| `CoEvo-P1-LoRA @ fixed10` (4090) | Priv. | 58.3% | — | 33.1% | 56.9% | 76.2% | 93.8% | — | — | — | — |
| **`Commit-VLA @ fixed10` [OURS, 0 gate]** (H20) | **None** | **60.0%** | **`+7.7* [+3.3, +12.1]`** | **36.9%** | **56.9%** | **75.0%** | **97.5%** | `-7.5%` | **77.3** | **183.3** | **33.7%** |
| `70k @ fixed30` (H20) | None | 64.2% | `+11.9* [+7.3, +16.5]` | 45.0% | 60.6% | 77.5% | 96.2% | `-5.0%` | 24.9 | 182.5 | 36.4% |
| `70k @ fixed40` (H20) | None | 65.4% | `+13.1* [+8.3, +17.9]` | 50.0% | 58.1% | 77.5% | 98.8% | `-7.5%` | 18.3 | 189.3 | — |
| `70k @ pr_gate_r1` (H20) | None | 67.1% | `+14.8* [+10.4, +19.2]` | 50.0% | 61.9% | 82.5% | 96.2% | `-5.0%` | 70.6 | 177.7 | 27.4% |
| **`Commit-VLA @ learned_gate (τ=0.0)` [OURS]** (H20) | **None** | **64.6%** | **`+12.3* [+7.5, +17.3]`** | **52.5%** | 55.0% | 77.5% | 95.0% | `-5.0%` | 71.9 | 186.1 | 31.0% |
| **`Commit-VLA @ pr_gate_r1` [OURS]** (H20) | **None** | **67.9%** | **`+15.6* [+10.8, +20.0]`** | 46.2% | **66.9%** | **83.8%** | **97.5%** | **`+0.0%`** | **70.0** | **182.6** | **24.7%** |
| *Orthogonal: `CoEvo-P1-LoRA @ fixed30`* (4090) | *Priv.* | *67.5%* | — | *48.8%* | *70.6%* | *71.2%* | *95.0%* | — | — | — | — |
| *Orthogonal: `CoEvo-P1-LoRA + pr_gate_r1`* (4090) | *Priv.* | *70.4%* | — | *54.4%* | *67.5%* | *80.0%* | *98.8%* | — | — | — | — |

Key paired H20 contrasts:
- `Commit-VLA fixed10` vs. `BaseOnly-RTC fixed10` (`480` eps): **`+9.0 pp*`, 95% CI `[+4.4, +13.8]`**.
- `Commit-VLA fixed10` vs. `StepA-Markov fixed10` on perturbed splits (`240` eps): **`+7.1 pp*`, 95% CI `[+0.8, +13.8]`**.
- `Commit-VLA learned_gate` vs. `70k fixed10` on `TGT_pert` (`160` eps): **`+21.9 pp*`, 95% CI `[+13.8, +30.0]`**; incremental gain over `Commit-VLA fixed10` (`480` eps): **`+4.6 pp*`, 95% CI `[+0.4, +8.8]`**.

### 4.2 Fresh Unseen `extra_ood` (`pert_seed=3`) & `official_cal40` (`240` eps/row)

| Method (`240` eps/row) | `extra_ood` `ALL` (`Δ`, 95% CI) | `extra_ood` `TGT / RET` | `official_cal40` `ALL` (`Δ`, 95% CI) | `official_cal40` `TGT / RET` |
|---|---:|---:|---:|---:|
| `70k @ fixed10` (H20 ref) | 49.6% (`0.0`) | 36.2% / 76.2% | 50.4% (`0.0`) | 38.8% / 73.8% |
| `CoEvo-P1-LoRA @ fixed10` (4090) | 47.9% | 34.4% / 75.0% | 58.3% | 52.5% / 70.0% |
| **`Commit-VLA @ fixed10` [OURS, 0 gate]** (H20) | **52.1%** (`+2.5 [-3.3, +8.3]`) | 38.8% / 78.8% | **62.9%** (**`+12.5* [+5.4, +19.6]`**) | **53.1% / 82.5%** |
| `70k @ fixed30` (H20) | 58.3% (`+8.8* [+2.1, +15.4]`) | 51.2% / 72.5% | — | — |
| **`Commit-VLA @ learned_gate (τ=0.0)` [OURS]** (H20) | **59.6%** (**`+10.0* [+2.5, +17.1]`**) | 46.9% / **85.0%** | **72.9%** (**`+22.5* [+15.0, +30.0]`**) | **69.4%** / 80.0% |
| **`Commit-VLA @ pr_gate_r1` [OURS]** (H20) | **60.4%** (**`+10.8* [+4.6, +17.5]`**) | 50.0% / 81.2% | **71.7%** (**`+21.2* [+13.8, +28.7]`**) | 64.4% / 86.2% |
| `70k @ pr_gate_r1` (H20) | 61.3% (`+11.7* [+5.4, +17.9]`) | 53.1% / 77.5% | 74.2% (`+23.8* [+17.1, +30.4]`) | 63.7% / 95.0% |
| *Orthogonal: `CoEvo-P1 @ fixed30`* (4090) | *61.2%* | *53.1% / 77.5%* | *72.5%* | *64.4% / 88.8%* |
| *Orthogonal: `CoEvo-P1 + pr_gate_r1`* (4090) | *67.5%* | *57.5% / 87.5%* | *77.1%* | *68.8% / 93.8%* |

---

## 5. Offline Motion-Token Learnability & FSQ Grid Occupancy (`learnability.py`)

To quantify why teacher-free paired branching generalizes cleanly without retention degradation while external teacher corrections introduce off-manifold drift, we evaluated all harvested 64-D SONIC motion-token sources against the official `sonic_six_mujoco_left` demonstrations (`max_frames=30000`, `seed=0`, FSQ grid step `1/16 = 0.0625`, `21` nominal levels `[-0.625, +0.625]`).

### 5.1 Matched 8 Target Tasks (`chunk_len=10` and `chunk_len=40`)

| Token Source | Episodes / Chunks | Frames | Frame NN→Demo (`med / mean / p90`) | 10-tick Win NN (`med / p90`) | 40-tick Win NN (`med / p90`) | FSQ `on_grid` | OOR (`\|x\|>0.625`) | `unseen_lvl` | Mean Levels (`/21`) |
|---|---:|---:| :---: | :---: | :---: |---:|---:|---:|---:|
| `demo` (8tgt leave-one-out) | 905 | 673,135 | `0.2795 / 0.2888 / 0.4593` | `1.0789 / 1.5750` | `2.8111 / 4.0127` | `1.000` | `0.23%` | `0.00%` | `20.67` |
| **`commit_vla_r1` (all)** | 600 | 308,154 | **`0.2799`** (`+0.1%`) / `0.2909` / `0.4131` | **`0.8881`** / `1.3003` | **`2.1752`** / `3.2086` | `0.012` | `0.04%` | `0.00%` | `14.20` |
| **`commit_vla_branch` (`\|Δ\|=1`)** | 221 | 6,616 | **`0.2582`** (`-7.6%`) / `0.2733` / `0.3940` | **`0.8083`** / `1.2303` | — | `0.007` | `0.00%` | `0.00%` | `13.09` |
| `coevo_p1_all` (all) | 246 | 101,297 | `0.3088` (`+10.5%`) / `0.3227` / `0.4641` | `0.9823` / `1.4693` | `2.4066` / `3.4303` | `0.110` | `0.07%` | `0.00%` | `14.67` |
| **`coevo_p1_teacher` (`cid=1`, 9.9%)** | 237 | 9,981 | **`0.4507` (`+61.2%`)** / `0.4542` / `0.5762` | **`1.4497`** / `1.8243` | — | `1.000` | `0.00%` | `0.00%` | `13.39` |
| `coevo_r2_all` (all) | 192 | 84,574 | `0.2987` (`+6.9%`) / `0.3169` / `0.4588` | `0.9500` / `1.4127` | `2.3460` / `3.4613` | `0.093` | `0.04%` | `0.00%` | `14.72` |
| **`coevo_r2_teacher` (`cid=1`, 16.7%)** | 354 | 14,091 | **`0.3407` (`+21.9%`)** / `0.3569` / `0.5303` | **`1.1302`** / `1.6358` | — | `0.482` | `0.03%` | `0.00%` | `14.61` |

### 5.2 Full 36-Task Reference Pool (`chunk_len=10`, `demo`: `4,549` eps / `2,574,111` frames)

| Token Source | Frame NN→Demo `med` (`vs demo`) | 10-tick Win NN `med` (`vs demo`) |
|---| :---: | :---: |
| `demo` (36-task leave-one-out) | `0.3644` (ref) | `1.2453` (ref) |
| **`commit_vla_r1` (all)** | **`0.3502` (`-3.9%`)** | **`1.1396` (`-8.5%`)** |
| **`commit_vla_branch` (`\|Δ\|=1`)** | **`0.3218` (`-11.7%`)** | **`1.0639` (`-14.6%`)** |
| `coevo_p1_all` / `coevo_p1_teacher` | `0.3845` (`+5.5%`) / **`0.4760` (`+30.6%`)** | `1.2546` (`+0.7%`) / **`1.5687` (`+26.0%`)** |
| `coevo_r2_all` / `coevo_r2_teacher` | `0.3678` (`+0.9%`) / **`0.3856` (`+5.8%`)** | `1.2088` (`-2.9%`) / **`1.2942` (`+3.9%`)** |

**Key Learnability Findings**:
1. **In-Manifold vs. Off-Manifold Supervision**: `commit_vla_r1` matches the 8-task demo leave-one-out frame NN (`0.2799` vs. `0.2795`, `+0.1%`), and its `|Δ|=1` branch supervision windows sit even tighter in the demo core (`0.2582`, 10-tick `0.8083`). By contrast, external teacher interventions drift substantially off-manifold (`coevo_p1_teacher`: `+61.2%` frame / `+34.4%` 10-tick; `coevo_r2_teacher`: `+21.9%` frame), pulling even the full mixed CoEvo datasets `+7.9%` to `+10.6%` farther from the demo manifold than `commit_vla_r1` at the 40-tick GR00T horizon (`2.3460–2.4066` vs. `2.1752`).
2. **Marginal FSQ Validity ≠ Joint Learnability**: `coevo_p1_teacher` is `100%` on the `1/16` FSQ grid (`on_grid = 1.000`, `0%` unseen levels) yet exhibits the worst 64-D joint and temporal-window NN distance (`0.4507` / `1.4497`), showing that coordinate-wise FSQ snapping alone cannot guarantee student-learnable motion dynamics.
3. **Target Discretization Note**: Official demos are FSQ-quantized (`on_grid = 1.000`, with `0.23%` on-grid values slightly beyond `±0.625`), whereas `GR00T-N1.7` rollouts (`apply_fsq=False`) save continuous float tokens (`on_grid ≈ 0.01`). Quantizing harvested rollout targets onto the `1/16` FSQ grid is an inexpensive hygiene candidate for future multi-round harvesting.

---

> **后续阶段全量实验与总复盘归档**：P0 因果分解、P1 Round-2 `K=8` 回溯与 `dev20` A0/A1/A2 三臂对照、无偏残余失败可救回性诊断（`3,963` 试验）、Phase 0 Basin-Bridging 7-Arm 双执行器验证、已证伪假设清单与完整可复用资产全景请见 [RESEARCH_ARCHIVE_AND_LESSONS.md](RESEARCH_ARCHIVE_AND_LESSONS.md)。

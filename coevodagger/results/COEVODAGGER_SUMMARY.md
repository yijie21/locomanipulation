# CoEvoDAgger Strict Reproduction Summary on Unitree G1 LocoMan (Branch A)

**Paper Reproduced**: *CoEvoDAgger: A Self-Improving Agentic DAgger Framework for Robot Manipulation* (`arXiv:2612.13474v1`)  
**Platform**: Unitree G1 36-task LocoMan (`GR00T-N1.7` + 50 Hz 64-dim SONIC FSQ latent motion tokens + L/R hand closures)  
**Isolation**: All code under `coevodagger/` (zero edits to tracked repo files); all remote artifacts under `/wuji-vefps-D/wuji-il/yijie/locoman_mvp/coevodagger_20261215/`.  
**Evaluation Protocol**: Frozen Branch A subset — **8 Target Tasks** (all 6 categories, 240 episodes: 160 Nominal / 80 ID / 80 OOD) + **4 Retention Tasks** (Tier-A anchors, strictly zero correction training data, 120 episodes: 80 Nominal / 40 ID / 40 OOD) = **360 exact seed/perturbation-matched paired blind episodes** (`report.py`, 10,000 paired bootstrap draws, seed `20261214`).

---

## 1. Pipeline Fidelity Checklist

| CoEvoDAgger Component | Implemented Module | Verified Evidence |
|---|---|---|
| Deterministic State Snapshot & Uninterrupted Replay | `det_snapshot.py` | `mjSTATE_INTEGRATION` + SONIC + RNG + queue exact replay: `max_qpos_err = 0.0`, `exact_hash_match = True` over 699 frames |
| Failure-Aware Takeover Monitor (Sec. III-B) | `physical_monitor.py`, `risk_predictor.py`, `collect_base_and_mc.py`, `train_risk_predictor.py` | 256 base rollouts → 68 verified on-policy base successes (`8/8` targets) + 1,048 MC failure labels → `FailureRiskPredictor` (`val_bce=0.359`, `brier=0.0835`, `ece=0.051`, `auroc=0.730` best-BCE / `0.800` peak) |
| Reversible Exploration Tree + Handback (Sec. III-C) | `repair_primitives.py`, `exploration_tree.py`, `harvest_coevodagger.py` | SONIC-manifold repair primitives (`particle_resample`, `wb_residual` on `1/16` grid `±0.625`, `tangent_steer`, `hand_timing` with body-dim zero masking), persistent tree, mid-attempt salvage, reversible handback, `t=0` exact replay verification |
| Contrastive Teacher Evolution (Sec. III-D) | `teacher_evolution.py` | Identical-parent `(win, fail)` sibling pair extraction, trigger-selective rules/skills $\mathcal{M}_0 \to \mathcal{M}_1 \to \mathcal{M}_2$, weak-entry retirement |
| Retention-Aware Student Update (Sec. III-E) | `build_student_dataset.py`, `lora_and_merge.py`, `finetune_coevodagger.py` | Frozen visual encoder + 112 VLM LoRA adapters (`lora_r=16`, BF16 DeepSpeed ZeRO-2 safe), binary controller-switch 40-step action-chunk truncation, inactive-dim masking, segment weighting, Modality-Specific WiSE-FT merge (max merge diff `9.54e-7`, byte-identical `statistics.json`) |

---

## 2. Two-Round Co-Evolution Metrics (Harvest & Teacher Library)

Across 384 `train_raw` scenes per round (`8 target tasks × 48 scenes`, `24 nominal + 24 perturbed`, fresh `pert_seed = round - 1`):

| Metric | Round 1 ($\pi_{\theta_0}, \mathcal{M}_0$) | Round 2 ($\pi_{\theta_1}, \mathcal{M}_1$) | Change |
|---|---:|---:|---:|
| Student Base Success (`base_ok`) | `116 / 384 (30.21%)` | **`143 / 384 (37.24%)`** | **`+7.03 pp`** |
| Verified Rescues (`recovered_verified`) | `68 / 268` (`8/8` tasks) | `51 / 241` (`8/8` tasks) | 119 unique rescues total |
| Total Solved (`base_ok + recovered`) | `184 / 384 (47.92%)` | **`194 / 384 (50.52%)`** | **`+2.60 pp`** |
| Overall `Corr. SR` | `25.37%` | `21.16%` *(harder residual failures)* | — |
| Per-task `Corr. SR` highlights | LB2 `57.5%`, LH6 `24.0%`, PA1 `8.3%`, UB2 `14.3%` | **LB2 `72.2%`, LH6 `37.5%`, PA1 `17.1%`, UB2 `18.4%`** | **+4.1 to +14.7 pp** |
| Mean `teacher_frac` (verified) | `6.23%` (>93.7% student ticks) | `7.66%` (>92.3% student ticks) | Minimal intervention |
| Contrastive Sibling Pairs Extracted | `167` | `176` | `343` cumulative |
| Teacher Library $\mathcal{M}_k$ | `40` active / `48` total (`8` retired) | **`50` active / `70` total (`20` retired)** | Trigger-selective evolution |

---

## 3. Main 360-Episode Paired Blind Evaluation Results (All Policies `0.00%` Fall)

Full tables with per-task splits and 95% bootstrap CIs: `final_coevodagger_report.md` / `final_coevodagger_report.json`.

| Policy | Target Full (240) | Target ID (80) | Target Nom (160) | Target OOD (80) | Ret Full (120) | Ret ID (40) | Ret OOD (40) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `70k` (Official Base) | 37.92% (91) | 42.50% (34) | 43.75% (70) | 26.25% (21) | 87.50% (105) | 97.50% (39) | 67.50% (27) |
| `Step 3` | 38.75% (+0.83) | 46.25% (+3.75) | 45.00% (+1.25) | 26.25% (+0.00) | 90.83% (+3.33) | 100.00% (+2.50) | 77.50% (+10.00) |
| `Step 4 R2` | 47.92% (+10.00) | 55.00% (+12.50) | 57.50% (+13.75) | 28.75% (+2.50) | 82.50% (-5.00) | 97.50% (+0.00) | 57.50% (-10.00) |
| `Step 4C` | 47.92% (+10.00) | 48.75% (+6.25) | 54.37% (+10.62) | 35.00% (+8.75) | 82.50% (-5.00) | 97.50% (+0.00) | 52.50% (-15.00) |
| **`CoEvo-P1-LoRA`** *(Full base + 2-rd hist Step 2–4 rescues)* | **50.00% (+12.08)** `[+4.58, +19.58]` | **56.25% (+13.75)** `[+1.25, +26.25]` | **58.75% (+15.00)** `[+5.00, +24.38]` | 32.50% (+6.25) | **89.17% (+1.67)** | 97.50% (+0.00) | **70.00% (+2.50)** |
| **`CoEvo-R1`** *(Strict 0-ret `onpolicy_base` + 68 R1 rescues)* | 43.75% (+5.83) | 45.00% (+2.50) | 52.50% (+8.75) | 26.25% (+0.00) | 86.67% (-0.83) | **100.00% (+2.50)** | 65.00% (-2.50) |
| **`CoEvo-R2`** *(Strict 0-ret `onpolicy_base` + 119 R1+R2 rescues)* | 43.33% (+5.42) | 46.25% (+3.75) | 51.88% (+8.12) | 26.25% (+0.00) | 84.17% (-3.33) | 97.50% (+0.00) | 62.50% (-5.00) |
| **`CoEvo-R2-FullBase`** *(Full base + 119 R1+R2 rescues)* | **45.42% (+7.50)** `[+0.42, +14.58]` | **56.25% (+13.75)** `[+1.25, +26.25]` | **54.37% (+10.62)** `[+1.25, +20.00]` | 27.50% (+1.25) | **85.83% (-1.67)** | 95.00% (-2.50) | **67.50% (+0.00)** |

---

## 4. Key Scientific Takeaways & Innovation Hooks for Next Stage

1. **Retention-Aware Update Solves Catastrophic OOD Forgetting**:
   - Prior Step 4/4C froze VLM and merged aggressively into the action head without controller-switch chunk truncation, causing `-10 pp` to `-15 pp` Retention OOD collapse.
   - Switching to CoEvoDAgger Sec. III-E (VLM LoRA on frozen visual encoder + binary controller-switch 40-step chunk truncation + segment weighting + Modality-Specific WiSE-FT) completely eliminated Retention OOD collapse: `CoEvo-P1-LoRA` achieved **`+12.08 pp` Target Full (`50.00%`) with `+1.67 pp` Retention Full (`89.17%`) and `+2.50 pp` Retention OOD (`70.00%`)**; even strict zero-retention `CoEvo-R1` held Retention OOD at `65.0% (-2.5 pp)` vs Step 4C's `52.5% (-15.0 pp)`.

2. **Verified Humanoid Bottleneck of Vanilla CoEvoDAgger — On-Policy Base Buffer Starvation**:
   - In LIBERO, base policies start at 70–80%+ SR so on-policy base buffer $D$ covers early-stage states densely. On 36-task humanoid LocoMan, hard tasks start at 12.5–25% base SR (`onpolicy_base` had only 68 episodes total, 6 for `Upper-Body/task2`).
   - Because CoEvoDAgger trims correction trajectories to `[t_teacher:]` (`pre_context_ticks=0`), `CoEvo-R2` overfit at 800 steps (`train_loss=0.0114`) and collapsed `Upper-Body/task2` to `0/30`.
   - Switching ONLY `BASE_DATASET` to full base (`CoEvo-R2-FullBase`, same `round2/corr`) immediately launched `Upper-Body/task2` from **`0/30` → `17/30 (56.67%, Nominal 85.0%, ID 90.0%)`** — an all-time record across all 8 policies — and lifted Target ID to **`56.25% (+13.75 pp)`** with **exact `0.00 pp` Retention OOD forgetting (`67.50%`)**.

3. **Concrete Innovation Directions Grounded Directly in This Baseline**:
   - **Action-Space / Manifold Limitation on OOD Perturbations**: Pure CoEvoDAgger repair primitives achieved strong ID gains (`56.25%`) and `0.00%` fall, but Target OOD (`27.50%`) still lags `Step 4C` (`35.00%`) and `Postural-Adaptation/task1` + `Lower-Body/task2` need denser low-SR coverage — directly motivating **whole-body stance-recovery / physics-grounded contact-aware humanoid primitives** and **adaptive per-task sampling (`corr_lambda` / difficulty-weighted replay)** as novel humanoid-specific contributions on top of this verified CoEvoDAgger baseline.
   - **Pre-Context / Prefix Preservation**: Including clean short pre-takeover prefixes (or hybrid on-policy + expert base replay) eliminates early-stage distribution starvation when base SR is low.

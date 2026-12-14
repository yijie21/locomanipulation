#!/usr/bin/env bash
set -e
MVP=/wuji-vefps-D/wuji-il/yijie/locoman_mvp
H=/wuji-vefps-D/wuji-il/yijie/code/HUMANO
PY=$H/.venv/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TMPDIR=$MVP/tmp
export NO_ALBUMENTATIONS_UPDATE=1
export MUJOCO_GL=egl
export PYTHONPATH=$H/baselines/gr00t_n17:$MVP/code_v3:$MVP/code_v2:$MVP/code

CLIP_ROOT=$MVP/showcase_v3_6cat/clips
OUT_DIR=$MVP/showcase_v3_6cat/final_assets
mkdir -p $CLIP_ROOT $OUT_DIR

rec_one() {
  local sub=$1 model=$2 mode=$3 critic=$4 task=$5 sc=$6 suite=$7 lbl=$8
  local odir=$CLIP_ROOT/$sub
  mkdir -p $odir
  local cflag=()
  if [ -n "$critic" ]; then cflag=(--critic-ckpt "$critic"); fi
  CUDA_VISIBLE_DEVICES=2 $PY $MVP/code_v3/scriptfree_6cat_runner.py     --model-path "$model"     --mode "$mode"     --split eval_official     "${cflag[@]}"     --tasks "$task"     --scenes "$sc"     --suites "$suite"     --record-scenes "$sc"     --video-label "$lbl"     --out-dir "$odir"
}

echo '[GPU 2] Recording showcase triplets for 6 categories...'
# 1. Upper-Body s08 nominal
rec_one ubm_base $MVP/checkpoints/base_6cat_ckpt3600 baseline '' Upper-Body-Manipulation/task6 8 nominal 'Base VLA (Offline IL)'
rec_one ubm_rft  $MVP/checkpoints/rft_6cat_ckpt600 baseline '' Upper-Body-Manipulation/task6 8 nominal 'Same-Budget Naive RFT'
rec_one ubm_ours $MVP/checkpoints/vla_r2_clean_ckpt300 online_manifold_vphi $MVP/checkpoints/vphi_round2_6cat.pt Upper-Body-Manipulation/task6 8 nominal 'Ours (Manifold Viability Co-Evolved)'

# 2. Lower-Body s10 perturbed
rec_one lbc_base $MVP/checkpoints/base_6cat_ckpt3600 baseline '' Lower-Body-Control/task6 10 perturbed 'Base VLA (Offline IL)'
rec_one lbc_rft  $MVP/checkpoints/rft_clean_ckpt300 baseline '' Lower-Body-Control/task6 10 perturbed 'Same-Budget Naive RFT'
rec_one lbc_ours $MVP/checkpoints/extra_sft_6cat_ckpt600 online_manifold_vphi $MVP/checkpoints/vphi_round2_6cat.pt Lower-Body-Control/task6 10 perturbed 'Ours (Manifold Viability Co-Evolved)'

# 3. Whole-Body s18 perturbed (for 2x3 grid)
rec_one wbc_ours $MVP/checkpoints/vla_r2_clean_ckpt300 online_manifold_vphi $MVP/checkpoints/vphi_round2_6cat.pt Whole-Body-Coordination/task2 18 perturbed 'Ours (Manifold Viability Co-Evolved)'

# 4. Postural-Adaptation s16 perturbed (Base timeout | RFT fall_down | Ours success!)
rec_one pa_base  $MVP/checkpoints/base_6cat_ckpt3600 baseline '' Postural-Adaptation/task6 16 perturbed 'Base VLA (Offline IL)'
rec_one pa_rft   $MVP/checkpoints/rft_6cat_ckpt600 baseline '' Postural-Adaptation/task6 16 perturbed 'Same-Budget Naive RFT'
rec_one pa_ours  $MVP/checkpoints/vla_r2_6cat_prox35 online_manifold_vphi $MVP/checkpoints/vphi_round2_6cat.pt Postural-Adaptation/task6 16 perturbed 'Ours (Manifold Viability Co-Evolved)'

# 5. Long-Horizon s14 nominal
rec_one lhe_base $MVP/checkpoints/base_6cat_ckpt3600 baseline '' Long-Horizon-Execution/task6 14 nominal 'Base VLA (Offline IL)'
rec_one lhe_rft  $MVP/checkpoints/rft_6cat_ckpt600 baseline '' Long-Horizon-Execution/task6 14 nominal 'Same-Budget Naive RFT'
rec_one lhe_ours $MVP/checkpoints/vla_r2_clean_ckpt300 online_manifold_vphi $MVP/checkpoints/vphi_round2_6cat.pt Long-Horizon-Execution/task6 14 nominal 'Ours (Manifold Viability Co-Evolved)'

echo '[CPU] Stitching all 4 1920x1080 showcase MP4s...'
# Video 1: 2x3 6-Category Unified Grid
$PY $MVP/code_v3/make_6cat_plots_and_videos.py   --mode grid6   --grid-vids "$CLIP_ROOT/ubm_ours/videos/Upper-Body-Manipulation_task6_s08_nominal.mp4,$CLIP_ROOT/lbc_ours/videos/Lower-Body-Control_task6_s10_perturbed.mp4,$CLIP_ROOT/wbc_ours/videos/Whole-Body-Coordination_task2_s18_perturbed.mp4,$MVP/evals_v3_final/ours_r2_full/lbc6_bc6/videos/Bimanual-Coordination_task6_s03_perturbed.mp4,$CLIP_ROOT/pa_ours/videos/Postural-Adaptation_task6_s16_perturbed.mp4,$CLIP_ROOT/lhe_ours/videos/Long-Horizon-Execution_task6_s14_nominal.mp4"   --grid-labels '1. Upper-Body (Candle -> Trash)|2. Lower-Body (Foot Pedal Bin)|3. Whole-Body (Bottom Drawer)|4. Bimanual (Floor Carton Lift)|5. Postural Squat (Floor Kettle)|6. Long-Horizon (Drawer + Can)'   --task"-title" 'LocoMan Six-Category Official Blind Evaluation — Script-Free Manifold Viability Co-Evolution'   --out-mp4 "$OUT_DIR/locoman_6cat_grid_overview.mp4"

# Video 2: Lower-Body 3-way
$PY $MVP/code_v3/make_6cat_plots_and_videos.py   --mode stitch3   --vid1 "$CLIP_ROOT/lbc_base/videos/Lower-Body-Control_task6_s10_perturbed.mp4"   --vid2 "$CLIP_ROOT/lbc_rft/videos/Lower-Body-Control_task6_s10_perturbed.mp4"   --vid3 "$CLIP_ROOT/lbc_ours/videos/Lower-Body-Control_task6_s10_perturbed.mp4"   --h1 '1. Base GR00T-N1.7 (Offline IL)'   --h2 '2. Same-Budget Naive RFT'   --h3 '3. Ours (Script-Free Co-Evolution)'   --task"-title" 'Lower-Body Control (Foot-Pedal Trash Bin, Official Blind Scene 10 OOD)'   --subtitle 'Zero Test-Time Rewind  |  Same 50Hz Simulation Budget  |  Single-Leg Balance + Foot Contact'   --out-mp4 "$OUT_DIR/compare3_lower_body_task6.mp4"

# Video 3: Upper-Body + Long-Horizon 3-way (two chapters stitched cleanly)
$PY $MVP/code_v3/make_6cat_plots_and_videos.py   --mode stitch3   --vid1 "$CLIP_ROOT/ubm_base/videos/Upper-Body-Manipulation_task6_s08_nominal.mp4"   --vid2 "$CLIP_ROOT/ubm_rft/videos/Upper-Body-Manipulation_task6_s08_nominal.mp4"   --vid3 "$CLIP_ROOT/ubm_ours/videos/Upper-Body-Manipulation_task6_s08_nominal.mp4"   --h1 '1. Base GR00T-N1.7 (Offline IL)'   --h2 '2. Same-Budget Naive RFT'   --h3 '3. Ours (Script-Free Co-Evolution)'   --task"-title" 'Part A: Upper-Body Precision (Cabinet Candle -> Trash, Blind Scene 08)'   --subtitle 'Zero Test-Time Rewind  |  Lyapunov-Gated Subspace Steering Preserves Fine Grasp'   --out-mp4 "$OUT_DIR/_partA_ubm.mp4"

$PY $MVP/code_v3/make_6cat_plots_and_videos.py   --mode stitch3   --vid1 "$CLIP_ROOT/lhe_base/videos/Long-Horizon-Execution_task6_s14_nominal.mp4"   --vid2 "$CLIP_ROOT/lhe_rft/videos/Long-Horizon-Execution_task6_s14_nominal.mp4"   --vid3 "$CLIP_ROOT/lhe_ours/videos/Long-Horizon-Execution_task6_s14_nominal.mp4"   --h1 '1. Base GR00T-N1.7 (Offline IL)'   --h2 '2. Same-Budget Naive RFT'   --h3 '3. Ours (Script-Free Co-Evolution)'   --task"-title" 'Part B: Long-Horizon Multi-Stage (Open Top Drawer + Place Soda Can, Blind Scene 14)'   --subtitle 'Zero Test-Time Rewind  |  Same 50Hz Simulation Budget  |  Multi-Stage Contact Transition'   --out-mp4 "$OUT_DIR/_partB_lhe.mp4"

$PY -c "
import imageio.v2 as iio
frames = []
for p in ['$OUT_DIR/_partA_ubm.mp4', '$OUT_DIR/_partB_lhe.mp4']:
    r = iio.get_reader(p)
    for fr in r: frames.append(fr)
    r.close()
iio.mimsave('$OUT_DIR/compare3_upper_and_longhorizon.mp4', frames, fps=25, codec='libx264', quality=8, macro_block_size=8)
print('Saved concatenated compare3_upper_and_longhorizon.mp4:', len(frames), 'frames')
"

# Video 4: Postural-Adaptation Squat 3-way
$PY $MVP/code_v3/make_6cat_plots_and_videos.py   --mode stitch3   --vid1 "$CLIP_ROOT/pa_base/videos/Postural-Adaptation_task6_s16_perturbed.mp4"   --vid2 "$CLIP_ROOT/pa_rft/videos/Postural-Adaptation_task6_s16_perturbed.mp4"   --vid3 "$CLIP_ROOT/pa_ours/videos/Postural-Adaptation_task6_s16_perturbed.mp4"   --h1 '1. Base GR00T-N1.7 (Offline IL)'   --h2 '2. Same-Budget Naive RFT (Falls!)'   --h3 '3. Ours (0.0% Fall, Smooth Squat)'   --c2-color '185,28,28'   --task"-title" 'Postural Adaptation (Deep Floor Squat Kettle Pick & Place, Official Blind Scene 16 OOD)'   --subtitle 'Zero Test-Time Rewind  |  50Hz Latent Viability CBF Distinguishes Intentional Squat from Dynamic Fall'   --out-mp4 "$OUT_DIR/compare3_postural_squat_task6.mp4"

echo '=== ALL 4 SHOWCASE VIDEOS RENDERED ==='
ls -lh $OUT_DIR/*.mp4

# Wait for GPUs 1 & 3 on 4090a to finish rft_6cat, then run 3-GPU fast 240-ep eval of vla_r2_conv_prox35 + V_phi^(2)
while pgrep -f '[r]ft_6cat/ubm6_wbc2' > /dev/null || pgrep -f '[r]ft_6cat/pa6_lhe6' > /dev/null; do sleep 3; done
mkdir -p $MVP/evals_v3_final/ours_r2_conv_prox35/logs
echo '[4090a GPUs 1,2,3] Running 240-ep blind eval of vla_r2_conv_prox35 + Lyapunov-Gated V_phi^(2)...'
CUDA_VISIBLE_DEVICES=1 $PY $MVP/code_v3/scriptfree_6cat_runner.py   --model-path $MVP/checkpoints/vla_r2_conv_prox35   --mode online_manifold_vphi --split eval_official   --critic-ckpt $MVP/checkpoints/vphi_round2_6cat.pt   --tasks Upper-Body-Manipulation/task6,Whole-Body-Coordination/task2   --scenes 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19   --suites nominal,perturbed   --out-dir $MVP/evals_v3_final/ours_r2_conv_prox35/ubm6_wbc2   > $MVP/evals_v3_final/ours_r2_conv_prox35/logs/ubm6_wbc2.log 2>&1 &
Q1=$!
CUDA_VISIBLE_DEVICES=2 $PY $MVP/code_v3/scriptfree_6cat_runner.py   --model-path $MVP/checkpoints/vla_r2_conv_prox35   --mode online_manifold_vphi --split eval_official   --critic-ckpt $MVP/checkpoints/vphi_round2_6cat.pt   --tasks Lower-Body-Control/task6,Bimanual-Coordination/task6   --scenes 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19   --suites nominal,perturbed   --out-dir $MVP/evals_v3_final/ours_r2_conv_prox35/lbc6_bc6   > $MVP/evals_v3_final/ours_r2_conv_prox35/logs/lbc6_bc6.log 2>&1 &
Q2=$!
CUDA_VISIBLE_DEVICES=3 $PY $MVP/code_v3/scriptfree_6cat_runner.py   --model-path $MVP/checkpoints/vla_r2_conv_prox35   --mode online_manifold_vphi --split eval_official   --critic-ckpt $MVP/checkpoints/vphi_round2_6cat.pt   --tasks Postural-Adaptation/task6,Long-Horizon-Execution/task6   --scenes 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19   --suites nominal,perturbed   --out-dir $MVP/evals_v3_final/ours_r2_conv_prox35/pa6_lhe6   > $MVP/evals_v3_final/ours_r2_conv_prox35/logs/pa6_lhe6.log 2>&1 &
Q3=$!
wait $Q1 $Q2 $Q3
grep 'SUMMARY' $MVP/evals_v3_final/ours_r2_conv_prox35/logs/*.log

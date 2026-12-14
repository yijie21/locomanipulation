#!/usr/bin/env bash
set -e
MVP=/wuji-vefps-D/wuji-il/yijie/locoman_mvp
H=/wuji-vefps-D/wuji-il/yijie/code/HUMANO
PY=$H/.venv/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TMPDIR=$MVP/tmp
export NO_ALBUMENTATIONS_UPDATE=1
export MUJOCO_GL=egl
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export PYTHONPATH=$H/baselines/gr00t_n17:$MVP/code_v3:$MVP/code_v2:$MVP/code

VLA_ONLY_DIR=$MVP/evals_v3_final/ours_r2_conv_prox35_vla_only
mkdir -p $VLA_ONLY_DIR/logs

run_fast_base() {
  local gpu=$1 tasks=$2 sub=$3
  CUDA_VISIBLE_DEVICES=$gpu $PY -c "
import sys, onnxruntime as ort
_orig = ort.InferenceSession
def _fast(p, sess_options=None, **kw):
    if sess_options is None: sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 2
    sess_options.inter_op_num_threads = 1
    return _orig(p, sess_options=sess_options, **kw)
ort.InferenceSession = _fast
import scriptfree_6cat_runner as r
sys.argv = ['scriptfree_6cat_runner.py', '--model-path', '$MVP/checkpoints/vla_r2_conv_prox35', '--mode', 'baseline', '--split', 'eval_official', '--tasks', '$tasks', '--scenes', '0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19', '--suites', 'nominal,perturbed', '--out-dir', '$VLA_ONLY_DIR/$sub']
r.main()
" > $VLA_ONLY_DIR/logs/$sub.log 2>&1
}

echo '[4090a GPUs 1,2,3] Running fast 240-ep VLA-only ablation for vla_r2_conv_prox35...'
run_fast_base 1 'Upper-Body-Manipulation/task6,Whole-Body-Coordination/task2' ubm6_wbc2 &
P1=$!
run_fast_base 2 'Lower-Body-Control/task6,Bimanual-Coordination/task6' lbc6_bc6 &
P2=$!
run_fast_base 3 'Postural-Adaptation/task6,Long-Horizon-Execution/task6' pa6_lhe6 &
P3=$!
wait $P1 $P2 $P3
grep 'SUMMARY' $VLA_ONLY_DIR/logs/*.log

# Wait for ours_r1_full/half_b/metrics.json to finish on 4090b (last few episodes)
while [ ! -s "$MVP/evals_v3_final/ours_r1_full/half_b/metrics.json" ]; do sleep 3; done

PLOT_ROOT=$MVP/evals_v3_plot_ready
rm -rf $PLOT_ROOT
mkdir -p $PLOT_ROOT
ln -s $MVP/evals_v3_6cat/base_6cat              $PLOT_ROOT/base_6cat
ln -s $MVP/evals_v3_6cat/extra_sft_6cat         $PLOT_ROOT/extra_sft_6cat
ln -s $MVP/evals_v3_6cat/rft_6cat               $PLOT_ROOT/rft_6cat
ln -s $MVP/evals_v3_6cat/conv_base_plus_vphi_r2 $PLOT_ROOT/base_plus_vphi_r2
ln -s $MVP/evals_v3_final/ours_r1_full          $PLOT_ROOT/ours_r1_full
ln -s $VLA_ONLY_DIR                             $PLOT_ROOT/ours_r2_vla_only
ln -s $MVP/evals_v3_final/ours_r2_conv_prox35   $PLOT_ROOT/ours_r2_full

$PY $MVP/code_v3/make_6cat_plots_and_videos.py   --mode plot   --eval-root $PLOT_ROOT   --out-dir $MVP/showcase_v3_6cat/final_assets

ls -lh $MVP/showcase_v3_6cat/final_assets/locoman_6cat_fair_benchmark_summary.png $MVP/showcase_v3_6cat/final_assets/summary_6cat_table.json

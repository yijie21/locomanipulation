#!/usr/bin/env bash
# Full 180-episode SONIC In-Place Stance (±6cm / ±8deg jitter) Direct (A) vs SelfAim D_Sx (RDTX)
# on the exact same finalized episode suite:
#   - PegBox        (3 tiers: Ø 60/50/40 mm, 30 eps, exact Dex1-mass-matched Ø 19 mm peg hand)
#   - BreakerToggle (3 tiers: 4.4/3.6/3.0 cm pitch, 30 eps, closed Dex1)
#   - JengaPush     (3 tiers: 50x36/45x32/40x28 mm Giant Jenga, 30 eps, exact Dex1-mass-matched Ø 10 mm slim peg)
# 18 sharded workers (10 eps each) -> ~3-4 min wall clock!
set -uo pipefail
R=/workspace/code/locomanipulation-selfwm
PY=$R/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
EPDIR=$R/outputs/new_precision_20261204/v2_inplace/episodes
OUT=$R/outputs/new_precision_20261204/v2_sonic_inplace
rm -rf "$OUT" && mkdir -p "$OUT/stance/logs"
cd "$R" || exit 2

DSX=$R/outputs/selfmodel_sonicdex1data_20261201/train/models_DSx_s0/E3_ensemble_f1
TPL=$R/outputs/selfmodel_sonicdex1data_20261201/data3/data/all.npz

run_shard() {
  local GPU=$1 TASK=$2 ARM=$3 EPS=$4 STAND=$5 SIDE=$6 SHARD=$7
  local DIR="$OUT/stance"
  local CORR="" ENVC=""
  if [ "$ARM" = RDTX ]; then
    ENVC="REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1"
    CORR="--correct $DSX --correct-template $TPL --correct-rule R --correct-point tip --correct-arm-id 7 --correct-out $DIR/corr_${TASK}_${ARM}_${SHARD}"
  fi
  env -i PATH="$PATH" HOME="$HOME" \
    TG_EPFILE="$EPDIR/test_${TASK}.jsonl" TG_BENCH_OUT="$DIR/bench_${TASK}_${ARM}_${SHARD}" \
    TG_HAND=dex1 NP_JENGA_PEG=1 TG_START_AT_STANCE=1 TG_START_JITTER=0.06,8 TG_HOLD_S=0.8 \
    REACH_SONIC_NETS=allcpu REACH_SONIC_THREADS=1 REACHWM_WALKED0=1 \
    NUMPY_MADVISE_HUGEPAGE=0 REACH_HAND_OFF=0.0415,0,0 REACHWM_GOAL_REF=1 PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="$GPU" CUDA_VISIBLE_DEVICES="$GPU" \
    SIMPLE_ROOT=$R/third_party/SIMPLE LML_G1_BACKEND=/workspace/third_party_downloads/g1_backend_25d262a $ENVC \
    nice -n 10 "$PY" scripts/experiments/new_precision_20261204/np_run_one.py "$TASK" --method direct \
    --bench-set controller=sonic --bench-set sensor=rgbd --episodes "$EPS" --stand "$STAND" --side-off "$SIDE" \
    $CORR --out "$DIR/${TASK}_${ARM}__${SHARD}.jsonl" > "$DIR/logs/${TASK}_${ARM}_${SHARD}.log" 2>&1
  echo "[$(date +%H:%M:%S)] DONE SONIC $TASK $ARM $SHARD rc=$?"
}

echo "[$(date +%H:%M:%S)] Launching 18 SONIC In-Place workers (180 episodes)..."
for ARM in A RDTX; do
  run_shard 0 PegBox        "$ARM" 0-9   0.38 -0.22 s0 &
  run_shard 0 PegBox        "$ARM" 10-19 0.38 -0.22 s1 &
  run_shard 0 PegBox        "$ARM" 20-29 0.38 -0.22 s2 &
  run_shard 0 BreakerToggle "$ARM" 0-9   0.42 -0.26 s0 &
  run_shard 0 BreakerToggle "$ARM" 10-19 0.42 -0.26 s1 &
  run_shard 0 BreakerToggle "$ARM" 20-29 0.42 -0.26 s2 &
  run_shard 1 JengaPush     "$ARM" 0-9   0.38 -0.22 s0 &
  run_shard 1 JengaPush     "$ARM" 10-19 0.38 -0.22 s1 &
  run_shard 1 JengaPush     "$ARM" 20-29 0.38 -0.22 s2 &
done
wait

echo "[$(date +%H:%M:%S)] Merging SONIC shards..."
python3 - "$OUT" "$EPDIR" <<'PY'
import glob, json, sys
out, epdir = sys.argv[1], sys.argv[2]
for task in ("PegBox", "BreakerToggle", "JengaPush"):
    ep_rows = [json.loads(l) for l in open(f"{epdir}/test_{task}.jsonl")]
    ep_map = {(str(r["level"]), int(r["index"])): idx for idx, r in enumerate(ep_rows)}
    for arm in ("A", "RDTX"):
        merged = {}
        for fp in sorted(glob.glob(f"{out}/stance/{task}_{arm}__*.jsonl")):
            for line in open(fp):
                if line.strip():
                    r = json.loads(line)
                    merged[ep_map[(str(r["level"]), int(r["index"]))]] = r
        base = f"{out}/stance/{task}_{arm}.jsonl"
        with open(base, "w") as f:
            for k in sorted(merged):
                f.write(json.dumps(merged[k]) + "\n")
        print(f"MERGED SONIC {task:13s} {arm:4s}: {len(merged)} rows")
PY

python3 scripts/experiments/new_precision_20261204/np_eval.py "$OUT" | tee "$OUT/summary.txt"
python3 - "$OUT" <<'PY' | tee -a "$OUT/summary.txt"
import json, sys
out = sys.argv[1]
print("\n=== SONIC GIANT JENGA BREAKDOWN BY CRITERION & LEVEL (IN-PLACE) ===")
for arm in ("A", "RDTX"):
    rows = [json.loads(l) for l in open(f"{out}/stance/JengaPush_{arm}.jsonl")]
    p_ok = [r for r in rows if r["jenga"]["max_push_cm"] >= 3.5]
    n_std = sum(1 for r in p_ok if r["jenga"]["worst_other_dz_cm"] < 1.5)
    n_dxy3 = sum(1 for r in p_ok if r["jenga"]["worst_other_dz_cm"] < 1.5 and r["jenga"]["worst_other_dxy_cm"] < 3.0)
    n_dxy2 = sum(1 for r in p_ok if r["jenga"]["worst_other_dz_cm"] < 1.5 and r["jenga"]["worst_other_dxy_cm"] < 2.0)
    by_lv_std, by_lv_strict = {}, {}
    for lv in ("0", "1", "2"):
        lrs = [r for r in rows if str(r["level"]) == lv]
        by_lv_std[lv] = sum(1 for r in lrs if r["jenga"]["max_push_cm"] >= 3.5 and r["jenga"]["worst_other_dz_cm"] < 1.5)
        by_lv_strict[lv] = sum(1 for r in lrs if r["success_end"])
    print(f"sonic stance {arm:4s}: push>=3.5={len(p_ok):2d}/30 | std(no_collapse)={n_std:2d}/30 ({100*n_std/30:5.1f}%) [L0:{by_lv_std['0']}/10 L1:{by_lv_std['1']}/10 L2:{by_lv_std['2']}/10] | dxy<3cm={n_dxy3:2d}/30 | strict(dxy<2cm)={n_dxy2:2d}/30 ({100*n_dxy2/30:5.1f}%) [L0:{by_lv_strict['0']}/10 L1:{by_lv_strict['1']}/10 L2:{by_lv_strict['2']}/10]")
PY
touch "$OUT/ALL_DONE"
echo "[$(date +%H:%M:%S)] ALL_DONE"

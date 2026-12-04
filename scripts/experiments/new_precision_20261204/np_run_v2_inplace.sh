#!/usr/bin/env bash
# In-Place Stance (±6cm / ±8deg jitter) ScaleBFM Direct (A) vs SelfAim D2x (RDTX)
# for updated PegBox (3 tiers: Ø 60/50/40 mm, 30 eps) and larger Giant JengaPush (50x36/45x32/40x28 mm, Ø 10 mm slim peg, 30 eps).
# 12 sharded workers (10 eps each, 6 on GPU 0 + 6 on GPU 1) -> ~2 min wall clock!
set -uo pipefail
R=/workspace/code/locomanipulation-selfwm
PY=$R/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
OUT=$R/outputs/new_precision_20261204/v2_inplace
EPDIR=$OUT/episodes
rm -rf "$OUT" && mkdir -p "$OUT/stance/logs" "$EPDIR"
cd "$R" || exit 2

PYTHONPATH=src "$PY" scripts/experiments/new_precision_20261204/np_generate.py --out "$EPDIR"

D2X=$R/outputs/selfmodel_dex1data_20261201/train/models_D2x_s0/E3_ensemble_f1
TPL=$R/outputs/selfmodel_dex1data_20261201/b1/data3/data/all.npz

run_shard() {
  local GPU=$1 TASK=$2 ARM=$3 EPS=$4 SHARD=$5
  local DIR="$OUT/stance"
  local CORR="" ENVC=""
  if [ "$ARM" = RDTX ]; then
    ENVC="REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1"
    CORR="--correct $D2X --correct-template $TPL --correct-rule R --correct-point tip --correct-arm-id 6 --correct-out $DIR/corr_${TASK}_${ARM}_${SHARD}"
  fi
  env -i PATH="$PATH" HOME="$HOME" \
    TG_EPFILE="$EPDIR/test_${TASK}.jsonl" TG_BENCH_OUT="$DIR/bench_${TASK}_${ARM}_${SHARD}" \
    TG_HAND=dex1 NP_JENGA_PEG=1 TG_START_AT_STANCE=1 TG_START_JITTER=0.06,8 TG_HOLD_S=0.8 \
    NUMPY_MADVISE_HUGEPAGE=0 REACH_HAND_OFF=0.0415,0,0 REACHWM_GOAL_REF=1 PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID="$GPU" CUDA_VISIBLE_DEVICES="$GPU" \
    SIMPLE_ROOT=$R/third_party/SIMPLE LML_G1_BACKEND=/workspace/third_party_downloads/g1_backend_25d262a $ENVC \
    nice -n 10 "$PY" scripts/experiments/new_precision_20261204/np_run_one.py "$TASK" --method direct \
    --bench-set controller=scalebfm --bench-set sensor=rgbd --episodes "$EPS" --stand 0.34 --side-off -0.18 \
    $CORR --out "$DIR/${TASK}_${ARM}__${SHARD}.jsonl" > "$DIR/logs/${TASK}_${ARM}_${SHARD}.log" 2>&1
  echo "[$(date +%H:%M:%S)] DONE stance $TASK $ARM $SHARD rc=$?"
}

echo "[$(date +%H:%M:%S)] Launching 12 In-Place v2 workers (PegBox 60/50/40 + Giant JengaPush)..."
for ARM in A RDTX; do
  run_shard 0 PegBox    "$ARM" 0-9   s0 &
  run_shard 0 PegBox    "$ARM" 10-19 s1 &
  run_shard 0 PegBox    "$ARM" 20-29 s2 &
  run_shard 1 JengaPush "$ARM" 0-9   s0 &
  run_shard 1 JengaPush "$ARM" 10-19 s1 &
  run_shard 1 JengaPush "$ARM" 20-29 s2 &
done
wait

echo "[$(date +%H:%M:%S)] Merging shards..."
python3 - "$OUT" "$EPDIR" <<'PY'
import glob, json, sys
out, epdir = sys.argv[1], sys.argv[2]
for task in ("PegBox", "JengaPush"):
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
        print(f"MERGED stance {task:10s} {arm:4s}: {len(merged)} rows")
PY

python3 scripts/experiments/new_precision_20261204/np_eval.py "$OUT" | tee "$OUT/summary.txt"
python3 - "$OUT" <<'PY' | tee -a "$OUT/summary.txt"
import json, sys
out = sys.argv[1]
print("\n=== GIANT JENGA BREAKDOWN BY CRITERION & LEVEL (IN-PLACE) ===")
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
    print(f"stance {arm:4s}: push>=3.5={len(p_ok):2d}/30 | std(no_collapse)={n_std:2d}/30 ({100*n_std/30:5.1f}%) [L0:{by_lv_std['0']}/10 L1:{by_lv_std['1']}/10 L2:{by_lv_std['2']}/10] | dxy<3cm={n_dxy3:2d}/30 | strict(dxy<2cm)={n_dxy2:2d}/30 ({100*n_dxy2/30:5.1f}%) [L0:{by_lv_strict['0']}/10 L1:{by_lv_strict['1']}/10 L2:{by_lv_strict['2']}/10]")
PY
touch "$OUT/ALL_DONE"
echo "[$(date +%H:%M:%S)] ALL_DONE"

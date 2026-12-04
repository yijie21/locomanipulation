#!/usr/bin/env bash
# Full 360-episode SONIC In-Place Stance (±6cm / ±8deg jitter) Direct (A) vs SelfAim D_Sx (RDTX)
# across all 3 new precision tasks (60 eps/task = 20 per tier, Ø 30 mm grey-white peg hand):
#   - PegBox        (3 tiers: Ø 60/50/40 mm, 60 eps, exact Dex1-mass-matched Ø 30 mm peg)
#   - BreakerToggle (3 tiers: 4.4/3.6/3.0 cm pitch, 60 eps, closed Dex1)
#   - JengaPush     (3 tiers: 66x54/60x50/54x46 mm Giant Jenga, 60 eps, exact Dex1-mass-matched Ø 30 mm peg)
set -uo pipefail
R=/workspace/code/locomanipulation-selfwm
PY=$R/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
ROOT=$R/outputs/new_precision_20261204/v3_60ep_peg30
EPDIR=$ROOT/episodes
OUT=$ROOT/sonic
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

echo "[$(date +%H:%M:%S)] Launching 18 SONIC In-Place workers (360 episodes, 60/task)..."
for ARM in A RDTX; do
  run_shard 0 PegBox        "$ARM" 0-19  0.38 -0.22 s0 &
  run_shard 0 PegBox        "$ARM" 20-39 0.38 -0.22 s1 &
  run_shard 0 PegBox        "$ARM" 40-59 0.38 -0.22 s2 &
  run_shard 0 BreakerToggle "$ARM" 0-19  0.42 -0.26 s0 &
  run_shard 0 BreakerToggle "$ARM" 20-39 0.42 -0.26 s1 &
  run_shard 0 BreakerToggle "$ARM" 40-59 0.42 -0.26 s2 &
  run_shard 1 JengaPush     "$ARM" 0-19  0.38 -0.22 s0 &
  run_shard 1 JengaPush     "$ARM" 20-39 0.38 -0.22 s1 &
  run_shard 1 JengaPush     "$ARM" 40-59 0.38 -0.22 s2 &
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
import json, math, sys
out = sys.argv[1]

def exact_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))

print("\n=== SONIC 60-EP PAIRED SUMMARY ===")
tot_a = tot_r = tot_w = tot_l = tot_n = 0
for task in ("PegBox", "BreakerToggle", "JengaPush"):
    ra = [json.loads(l) for l in open(f"{out}/stance/{task}_A.jsonl")]
    rr = [json.loads(l) for l in open(f"{out}/stance/{task}_RDTX.jsonl")]
    if task == "JengaPush":
        ok_a = [r["jenga"]["max_push_cm"] >= 3.5 and r["jenga"]["worst_other_dz_cm"] < 1.5 and r.get("fell") is None for r in ra]
        ok_r = [r["jenga"]["max_push_cm"] >= 3.5 and r["jenga"]["worst_other_dz_cm"] < 1.5 and r.get("fell") is None for r in rr]
        st_a = [bool(r["success_end"]) for r in ra]
        st_r = [bool(r["success_end"]) for r in rr]
        sw = sum(1 for a, b in zip(st_a, st_r) if b and not a)
        sl = sum(1 for a, b in zip(st_a, st_r) if a and not b)
        print(f"  {task:13s} [STRICT dxy<2cm]: {sum(st_a):2d} -> {sum(st_r):2d}/{len(ra)} ({100*sum(st_a)/len(ra):5.1f}% -> {100*sum(st_r)/len(ra):5.1f}%) | +{sw}/-{sl} p={exact_p(sw,sl):.3e}")
    else:
        ok_a = [bool(r["success_end"]) for r in ra]
        ok_r = [bool(r["success_end"]) for r in rr]
    w = sum(1 for a, b in zip(ok_a, ok_r) if b and not a)
    l = sum(1 for a, b in zip(ok_a, ok_r) if a and not b)
    tot_a += sum(ok_a); tot_r += sum(ok_r); tot_w += w; tot_l += l; tot_n += len(ra)
    lv_bits = []
    for lv in ("0", "1", "2"):
        la = sum(ok_a[i] for i, r in enumerate(ra) if str(r["level"]) == lv)
        lr = sum(ok_r[i] for i, r in enumerate(rr) if str(r["level"]) == lv)
        lv_bits.append(f"L{lv}:{la}->{lr}/20")
    print(f"  {task:13s}: {sum(ok_a):2d} -> {sum(ok_r):2d}/{len(ra)} ({100*sum(ok_a)/len(ra):5.1f}% -> {100*sum(ok_r)/len(ra):5.1f}%) | +{w}/-{l} p={exact_p(w,l):.3e} | {' '.join(lv_bits)}")
print(f"  POOLED (/{tot_n}): {tot_a:2d} -> {tot_r:3d}/{tot_n} ({100*tot_a/tot_n:5.1f}% -> {100*tot_r/tot_n:5.1f}%) | +{tot_w}/-{tot_l} p={exact_p(tot_w,tot_l):.3e}")
PY
touch "$OUT/ALL_DONE"
echo "[$(date +%H:%M:%S)] SONIC ALL_DONE"

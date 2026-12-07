# selfmodel_gpucollect_20261205

GPU-parallel self-model data collection for Unitree G1 + Dex1 on a single GPU using `mujoco_warp`, fused Warp forward kinematics (`WarpG1FK`), batched PyTorch whole-body IK (`BatchedWholeBodyIK`), and GPU-native policy runners for both **ScaleBFM** and **SONIC v1.1**.

Produces the exact `all.npz` format expected by `reachwm_20261030/data.py`, `sd_mid.py`, `sd_split_check.py`, and `t3b_train.py`.

Full experimental logs, parity checks, offline/online validation numbers, and forensic notes are recorded in [docs/handoff/notebook-20261120/selfmodel_gpucollect_20261205.md](../../../docs/handoff/notebook-20261120/selfmodel_gpucollect_20261205.md).

## Files

- `gpu_kinematics.py`: Batched GPU `BatchedG1FK` (analytical FK, Jacobians, CoM) and `BatchedWholeBodyIK` (multi-waypoint Levenberg-Marquardt IK matching `locomani.primitives.whole_body_ik.WholeBodyIK`).
- `warp_fk.py`: Fused single-launch Warp CUDA kernels (`WarpG1FK`) for 30-link G1 FK across `B × F` poses.
- `gpu_env.py`: Batched GPU `BatchedScaleBFM` policy wrapper, `BatchedOdoRoot` (leg odometry matching `leg_odo.py`), `BatchedWalkRef` (Mode 2 walk + Mode 4 pinned-ankle stand/blend), and CUDA-graphed `BatchedWarpSim` (`mujoco_warp` 4-substep PD stepping).
- `gpu_sonic.py`: Pure PyTorch GPU implementation of SONIC v1.1 loaded directly from shipped ONNX weights via a lightweight protobuf wire parser (`SonicEncDecGPU`, constant-folded `vmap` + `torch.compile` `SonicPlannerGPU`, `BatchedSonicPolicy`, `SonicSimMeta`).
- `gpu_stream_collect.py`: Zero-tail-waste streaming ScaleBFM collector (`B=8192` per-env auto-reset, periodic batched IK).
- `gpu_stream_sonic.py`: Zero-tail-waste streaming SONIC v1.1 collector (`B=8192`, `kPlanner` FP16 compiled at `cs=512`, CUDA-event timing).
- `gpu_collect_scalebfm.py`: Earlier synchronous-batch ScaleBFM collector and shared plan generation / NPZ packing utilities (`generate_all_plans`, `parse_parts`, `save_part_npz`).
- `test_gpu_ik_parity.py`: Numerical parity & speed test of `BatchedG1FK` + `BatchedWholeBodyIK` against CPU `WholeBodyIK`.
- `test_gpu_sim_parity.py`: 16-reset closed-loop parity test (8 in-place + 8 walk-first) against CPU `sc_collect.py`.
- `bench_mjwarp_scalebfm.py`: Initial `mujoco_warp` + `BatchedScaleBFM` closed-loop parity & throughput spike benchmark.

## Environment

Requires a CUDA Python environment with `torch`, `warp-lang`, `mujoco`, `mujoco_warp`, `numpy`, and `scipy` (on `vastgpu`: `PY=/workspace/envs/mjwarp/bin/python`).

All scripts auto-detect the repository root from `__file__` (override via `LOCOMANI_ROOT`).

## Usage

### 1. ScaleBFM 90,000-Reset Collection (`60k data3 + 30k data3b`)

```bash
PY=/workspace/envs/mjwarp/bin/python
CUDA_VISIBLE_DEVICES=0 $PY scripts/experiments/selfmodel_gpucollect_20261205/gpu_stream_collect.py \
    --out outputs/gpu_collect_20261205 \
    --batch-size 8192
```

- Measured on 1× RTX 5090 (`bf16`): **10.06 min (603.4 s)** vs 12.1 h on 12 CPU workers (**72× speedup**).
- Output: 181,783 segments (178,772 kept), 7,800,070 rows (2.69 GB uncompressed), `fell=0.16%`, `lost=0.22%`.
- Trained `D2x_gpu` (`E3_ensemble`, 30k steps, 285.9 s): CPU `dex1_b1` `data3 val` 1.72 cm (vs CPU `D2x` 1.50 cm, +2.2 mm); online 6-task FineReach (360 CPU MuJoCo episodes) **298/360 (82.8%, 0 falls)** vs Direct 80/360 (22.2%) and CPU `D2x` 317/360 (88.1%).

### 2. SONIC v1.1 90,000-Reset Collection (`60k data3 + 30k data3b`, in-place)

```bash
PY=/workspace/envs/mjwarp/bin/python
CUDA_VISIBLE_DEVICES=0 $PY scripts/experiments/selfmodel_gpucollect_20261205/gpu_stream_sonic.py \
    --out outputs/gpu_collect_sonic_20261205 \
    --batch-size 8192 \
    --planner-chunk 512
```

- Measured on 1× RTX 5090 (`fp16` decoder & `kPlanner`, `fp32` encoder): **22.10 min (1,325.9 s)** (pure loop 21.53 min) vs 26.6 h for 45k resets on 12 CPU workers (~53.2 h for 90k, **~144× speedup**).
- Output: 152,852 segments (124,808 kept), 10,361,176 rows (3.46 GB uncompressed), `fell=0.21%`, `lost=10.40%`.
- `b1` distribution closely matches CPU `selfmodel_sonicdex1data_20261201` on identical seeds (`data3`: 41,828 vs 42,028 segs, `jaw_err` 12.00 vs 12.65 cm; `data3b`: 34,656 vs 34,027 segs, `jaw_err` 8.01 vs 8.20 cm).

### 3. Parity Checks

```bash
CUDA_VISIBLE_DEVICES=0 $PY scripts/experiments/selfmodel_gpucollect_20261205/test_gpu_ik_parity.py
CUDA_VISIBLE_DEVICES=0 $PY scripts/experiments/selfmodel_gpucollect_20261205/test_gpu_sim_parity.py
```

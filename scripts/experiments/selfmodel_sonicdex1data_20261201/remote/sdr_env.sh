# Sourced by sdr_setup.sh and sdr_run.sh: the paths and the launcher of selfmodel_sonicdex1data_20261201's run on another
# machine (docs/handoff/selfmodel-sonicdex1-remote-20261201.md).
#   SDR_PROFILE=vepfs (default): the 4090 / 4090b / H20 / H20b, which share /wuji-vefps-D. The launcher and the environment are
#       selfmodel_simplesonicdata_20261126's ssd_collect.sh / ssd_train.sh (H20b, 11-26): python3.10 -S py4090b.py,
#       LOCOMANI_WORKSPACE, SONIC_POLICY, SX_REPO = the frozen tree.
#   SDR_PROFILE=vastgpu: the machine these scripts were tried on (SDR_O must be given); the sim venv's own python.
SDR_PROFILE=${SDR_PROFILE:-vepfs}
case $SDR_PROFILE in
  vepfs)
    Y=${SDR_Y:-/wuji-vefps-D/wuji-il/yijie}
    WS=$Y/ws
    O=${SDR_O:-$Y/loco_outputs/selfmodel_sonicdex1data_20261201}
    R=$O/asrun/code
    PY="/usr/bin/python3.10 -S $R/scripts/experiments/selfmodel_simplecollect_20261126/py4090b.py"
    export LOCOMANI_WORKSPACE=$WS SONIC_POLICY=$WS/sonic_models/sonic_v1_1
    G1_MESHES=$WS/code/locomanipulation/third_party/GR00T-WholeBodyControl/gear_sonic/data/robot_model/model_data/g1/meshes
    ;;
  vastgpu)
    W=/workspace/code/locomanipulation-selfwm
    O=${SDR_O:?on vastgpu SDR_O (the output directory) must be given}
    R=$O/asrun/code
    PY=$W/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
    export PYTHONPATH=src NUMPY_MADVISE_HUGEPAGE=0 LML_G1_BACKEND=/workspace/third_party_downloads/g1_backend_25d262a
    G1_MESHES=$W/third_party/GR00T-WholeBodyControl/gear_sonic/data/robot_model/model_data/g1/meshes
    ;;
  *)
    echo "SDR_PROFILE must be vepfs or vastgpu"
    return 2 2> /dev/null || exit 2
    ;;
esac
S=$R/scripts/experiments
RM=$S/selfmodel_sonicdex1data_20261201/remote
C=$S/selfmodel_simplecollect_20261126/sc_collect.py
export SX_REPO=$R LOCO_REPO=$R D3_REACHWM=$S/reachwm_20261030 PYTHONDONTWRITEBYTECODE=1 SD_PY="$PY"
# D_S's rule (selfmodel_simplesonicdata_vastgpu_20261128's ssv_collect.sh): in place, settled at 5 cm/s, wait at most 6 s,
# the reference held 7.5 s. One process a shard, one thread, every net on the CPU.
RULE="--controller sonic --no-walk --settle-v 0.05 --settle-max-s 6 --hold-s 7.5"
DRIVE_ENV="SX_SCENE=simple_g1_dex1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= REACH_SONIC_NETS=allcpu REACH_SONIC_THREADS=1 SX_BFM_DEVICE=cpu"
part() { # part <data3|data3b> -> "<resets> <seed> <id0> [--b]": D_S's draws
  case $1 in
    data3) echo "30000 142000000 140000000" ;;
    data3b) echo "15000 143000000 141000000 --b" ;;
    *) return 2 ;;
  esac
}

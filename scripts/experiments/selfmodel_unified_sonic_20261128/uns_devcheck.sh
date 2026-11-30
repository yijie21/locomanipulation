#!/usr/bin/env bash
# notebook: selfmodel_unified_sonic_20261128 development check after D_S (registered a2111727): DEV=1 uns_run.sh all on
# TabletopGrasp 30-49 (/workspace/code/locomanipulation-selfwm/outputs/simple_dev_vastgpu_20261127) and BendPick 30-49 + XMovePick 30-39 (/workspace/code/locomanipulation-selfwm/outputs/simple_dev2_vastgpu_20261128); runs into <tree>/uns_check (not the ScaleBFM uni_check)
set -uo pipefail
cd /workspace/code/locomanipulation-selfwm
export NUMPY_MADVISE_HUGEPAGE=0
DEV=1 DEV_RUN=/workspace/code/locomanipulation-selfwm/outputs/simple_dev_vastgpu_20261127/uns_check SLOTS="1 1 1 1 1 1 1 1 1 1" bash /workspace/code/locomanipulation-selfwm/scripts/experiments/selfmodel_unified_sonic_20261128/uns_run.sh all
DEV=1 DEV_TREE=/workspace/code/locomanipulation-selfwm/outputs/simple_dev2_vastgpu_20261128 DEV_TASKS="BendPickMP XMovePickTeleop" DEV_EPS="XMovePickTeleop=30-39" DEV_RUN=/workspace/code/locomanipulation-selfwm/outputs/simple_dev2_vastgpu_20261128/uns_check SLOTS="1 1 1 1 1 1 1 1 1 1" bash /workspace/code/locomanipulation-selfwm/scripts/experiments/selfmodel_unified_sonic_20261128/uns_run.sh all
echo "[$(date -u +%FT%TZ)] devcheck finished" >> /workspace/code/locomanipulation-selfwm/outputs/selfmodel_unified_sonic_20261128/devcheck.log

#!/usr/bin/env bash
# notebook: skip targeted_20261130 development bring-up (no conclusions)
#   tg_sweep.sh <task> <tag> <arm A|servo> <episodes> "<TG_EXTRA>" [VAR=val ...]   one dev run, rows -> dev/<tag>/<task>_A.jsonl
T=$1 G=$2 ARM=$3 EPS=$4 EX=$5; shift 5
cd /workspace/code/locomanipulation-selfwm
[ "$ARM" = servo ] && export TG_METHOD=servo
env "$@" TG_EXTRA="$EX" scripts/experiments/targeted_20261130/tg_run.sh $T A $EPS $G

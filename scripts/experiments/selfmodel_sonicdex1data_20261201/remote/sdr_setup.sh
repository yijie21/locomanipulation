#!/usr/bin/env bash
# notebook: skip code copy (no run) -- selfmodel_sonicdex1data_20261201 on another machine: the frozen code tree
#   bash sdr_setup.sh <checkout of branch selfwm>
# Builds $O/asrun/code (sdr_env.sh: O = /wuji-vefps-D/wuji-il/yijie/loco_outputs/selfmodel_sonicdex1data_20261201):
#   1. src/, scripts/, configs/, pyproject.toml of the checkout's HEAD (git archive: local edits are left out; a directory
#      without .git is copied as it is); the files the collection and the training import are checked against PINS.md5.
#   2. the links a machine without /workspace needs, as selfmodel_simplesonicdata_20261126's ssd_copy.sh built them on H20b:
#      assets, third_party/SIMPLE, third_party/GR00T-WholeBodyControl/{gear_sonic_deploy, gear_sonic, decoupled_wbc}, and
#      .venv_sim/bin/python = the py4090b.py launcher.
#   3. outputs/scene, a real directory of the tree: simple_g1_dex1 (the Dex1 floor: remote/scene's file, its 55 mesh files
#      copied into simple_g1_dex1/meshes from the machine's mesh directories, each checked against vastgpu's md5 in
#      MESHES.md5) and walk_mars (the planner's kinematic model: selfmodel_simpledata_20261126's vePFS copy when it is
#      there, else remote/scene's file with /workspace/ spelled as the vePFS workspace).
# Nothing outside $O is written. A second call refuses: the tree is frozen once it exists. A tree a failed setup left
# behind (no asrun/CODE_MD5) is rebuilt.
set -euo pipefail
SRC=$(cd "${1:?usage: sdr_setup.sh <checkout of branch selfwm>}" && pwd)
HERE=$SRC/scripts/experiments/selfmodel_sonicdex1data_20261201/remote
. $HERE/sdr_env.sh
if [ -e "$R" ]; then
  [ ! -f $O/asrun/CODE_MD5 ] || { echo "$R exists: the tree is already set up (do not rebuild it once a run has started)"; exit 2; }
  [ ! -e $O/logs/env.txt ] && [ ! -e $O/smoke ] || { echo "$R has no CODE_MD5 but $O has run files: not touching it"; exit 2; }
  case $R in */asrun/code) echo "an unfinished tree from a failed setup: rebuilding it"; rm -rf "$R" ;; *) exit 2 ;; esac
fi
mkdir -p $O/asrun $O/logs
mkdir $R
if git -C $SRC rev-parse --verify -q HEAD > /dev/null 2>&1; then
  git -C $SRC archive HEAD src scripts configs pyproject.toml | tar -x -C $R
  git -C $SRC rev-parse HEAD > $O/asrun/COMMIT
else
  (cd $SRC && tar -c --exclude __pycache__ --exclude .DS_Store --exclude '._*' src scripts configs pyproject.toml) | tar -x -C $R
  echo "no git here: $SRC copied as it is" > $O/asrun/COMMIT
fi
cd $R
md5sum -c --quiet $RM/PINS.md5 || { echo "FAIL: the copied code is not the pinned code (wrong commit, or local edits in a directory without .git)"; exit 2; }
mkdir -p outputs/scene/simple_g1_dex1/meshes
miss=""
while read -r sum f; do
  src=""
  for d in $MESH_DIRS; do
    if [ -f $d/$f ] && [ "$(md5sum < $d/$f | cut -c1-32)" = "$sum" ]; then src=$d/$f; break; fi
  done
  if [ -n "$src" ]; then cp $src outputs/scene/simple_g1_dex1/meshes/$f; else miss="$miss $f"; fi
done < $RM/MESHES.md5
[ -z "$miss" ] || { echo "FAIL: no mesh file with vastgpu's md5 (MESHES.md5) for:$miss"; echo "  looked in: $MESH_DIRS"; exit 2; }
sed "s#meshdir=\"[^\"]*\"#meshdir=\"$R/outputs/scene/simple_g1_dex1/meshes/\"#" $RM/scene/simple_g1_dex1/scene_locomani.xml > outputs/scene/simple_g1_dex1/scene_locomani.xml
cp $RM/scene/simple_g1_dex1/scene_meta.json outputs/scene/simple_g1_dex1/
if [ $SDR_PROFILE = vepfs ]; then
  WC=$WS/code/loco
  for d in $WC/assets $WC/third_party/SIMPLE $WC/third_party/GR00T-WholeBodyControl/gear_sonic_deploy \
    $WS/code/locomanipulation/third_party/GR00T-WholeBodyControl/gear_sonic $WS/code/locomanipulation/third_party/GR00T-WholeBodyControl/decoupled_wbc \
    $WS/venvs/sonic_ort $WS/venvs/sim $SONIC_POLICY/model_decoder.onnx /usr/bin/python3.10; do
    [ -e $d ] || { echo "FAIL: $d is missing on this machine"; exit 2; }
  done
  ln -s $(readlink -f $WC/assets) assets
  G=third_party/GR00T-WholeBodyControl
  mkdir -p $G/.venv_sim/bin
  ln -s $WC/third_party/SIMPLE third_party/SIMPLE
  ln -s $WC/third_party/GR00T-WholeBodyControl/gear_sonic_deploy $G/gear_sonic_deploy
  for p in decoupled_wbc gear_sonic; do ln -s $WS/code/locomanipulation/third_party/GR00T-WholeBodyControl/$p $G/$p; done
  printf '#!/bin/bash\nexec %s "$@"\n' "$PY" > $G/.venv_sim/bin/python
  chmod +x $G/.venv_sim/bin/python
  SB=$Y/loco_outputs/selfmodel_simpledata_20261126/asrun/repo_b/outputs/scene/walk_mars
  if [ -f $SB/scene_locomani.xml ] && [ ! -L $SB ]; then
    ln -s $SB outputs/scene/walk_mars
  else
    mkdir outputs/scene/walk_mars
    sed "s#/workspace/#$WS/#g" $RM/scene/walk_mars/scene_locomani.xml > outputs/scene/walk_mars/scene_locomani.xml
    cp $RM/scene/walk_mars/scene_meta.json outputs/scene/walk_mars/
  fi
else
  ln -s $W/assets assets
  ln -s $(readlink -f $W/third_party) third_party
  mkdir outputs/scene/walk_mars
  cp $RM/scene/walk_mars/* outputs/scene/walk_mars/
fi
find src scripts configs pyproject.toml -type f | sort | xargs md5sum > ../CODE_MD5
find . -type l | sort | while read -r l; do echo "$l -> $(realpath $l)"; done > ../LINKS
echo "set up: $R"
echo "  commit $(cat ../COMMIT); $(wc -l < ../CODE_MD5) files; $(wc -l < ../LINKS) links (asrun/LINKS)"
echo "  Dex1 floor: $(ls outputs/scene/simple_g1_dex1/meshes | wc -l) mesh files copied, md5s as vastgpu"
echo "  walk_mars: $(realpath outputs/scene/walk_mars)"
echo "next: bash $RM/sdr_run.sh env"

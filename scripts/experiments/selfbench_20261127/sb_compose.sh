#!/usr/bin/env bash
# selfbench_20261127: one episode's two runs side by side for the report, in real time (the Isaac frames are 0.08 s of
# simulation apart: 12.5 fps), 2 x 2 at 960 x 540 each: third-person view on top, the robot's head camera below; left the
# direct command (A), right the self model (RD2). A run that ends first holds its last frame.
#   sb_compose.sh <films dir> <name, e.g. L2_e11> "<label A>" "<label RD2>" <out.mp4>
set -euo pipefail
F=$1 N=$2 LA=$3 LB=$4 OUT=$5
FONT=/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc
lab() {  # lab <text>: a drawtext filter for a panel's top-left label
  printf "drawtext=fontfile=%s:text='%s':x=18:y=14:fontsize=30:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=10" "$FONT" "$1"
}
ffmpeg -hide_banner -loglevel error -y \
  -framerate 12.5 -i "$F/A_$N/third/%05d.png" -framerate 12.5 -i "$F/RD2_$N/third/%05d.png" \
  -framerate 12.5 -i "$F/A_$N/head/%05d.png" -framerate 12.5 -i "$F/RD2_$N/head/%05d.png" \
  -filter_complex "[0]scale=960:540,$(lab "$LA")[a];[1]scale=960:540,$(lab "$LB")[b];[2]scale=960:540,$(lab "头部相机")[c];[3]scale=960:540,$(lab "头部相机")[d];[a][b][c][d]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[v]" \
  -map "[v]" -c:v libx264 -preset medium -crf 30 -pix_fmt yuv420p -movflags +faststart -r 12.5 "$OUT"
echo "$OUT $(ffprobe -v error -show_entries format=duration -of csv=p=0 "$OUT") s, $(du -h "$OUT" | cut -f1)"

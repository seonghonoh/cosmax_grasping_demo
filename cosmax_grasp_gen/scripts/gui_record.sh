#!/bin/bash
# Wrap a GUI sim launch with ffmpeg x11grab screen recording.
# Usage: bash scripts/gui_record.sh <output.mp4> <duration_sec> -- <cmd...>
#
# Polls for the IsaacSim window (name "Isaac Sim 5.1.0"), then records its
# region for <duration_sec> seconds. After recording, kills the sim process.
set -e

OUT_MP4="$1"; shift
DUR="$1"; shift
[ "$1" = "--" ] && shift

mkdir -p "$(dirname "$OUT_MP4")"

FFMPEG=/home/shnoh/miniconda3/envs/isaaclab/lib/python3.11/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2

# Pre-accept Omniverse EULA so the GUI doesn't block on its first prompt.
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y

# Launch the sim in background
"$@" &
SIM_PID=$!
echo "[gui_record] sim PID=$SIM_PID, target=$OUT_MP4, duration=${DUR}s"

# Poll for IsaacSim window (up to 60s)
WIN_GEOM=""
for i in $(seq 1 60); do
    sleep 1
    WIN_GEOM=$(DISPLAY=:1 xwininfo -root -children 2>/dev/null \
        | awk '/Isaac Sim 5\.1\.0/ {gsub(/[+x]/," "); for(i=1;i<=NF;i++) if($i+0>=100) {print; exit}}' \
        | grep -oE '[0-9]+ [0-9]+\+[0-9]+\+[0-9]+' | head -1)
    if [ -n "$WIN_GEOM" ]; then break; fi
done
# Alt parse — direct
WIN_LINE=$(DISPLAY=:1 xwininfo -root -children 2>/dev/null | grep '"Isaac Sim 5.1.0"' | head -1)
echo "[gui_record] window line: $WIN_LINE"
WIDTH=$(echo "$WIN_LINE"  | sed -nE 's/.* ([0-9]+)x([0-9]+)\+([0-9]+)\+([0-9]+).*/\1/p')
HEIGHT=$(echo "$WIN_LINE" | sed -nE 's/.* ([0-9]+)x([0-9]+)\+([0-9]+)\+([0-9]+).*/\2/p')
XOFF=$(echo "$WIN_LINE"   | sed -nE 's/.* ([0-9]+)x([0-9]+)\+([0-9]+)\+([0-9]+).*/\3/p')
YOFF=$(echo "$WIN_LINE"   | sed -nE 's/.* ([0-9]+)x([0-9]+)\+([0-9]+)\+([0-9]+).*/\4/p')

if [ -z "$WIDTH" ] || [ -z "$HEIGHT" ]; then
    echo "[gui_record] FAILED to find Isaac Sim window after 60s, killing sim"
    kill -9 $SIM_PID 2>/dev/null || true
    exit 1
fi
# ffmpeg needs even dims for h264
WIDTH=$((WIDTH / 2 * 2))
HEIGHT=$((HEIGHT / 2 * 2))
echo "[gui_record] recording ${WIDTH}x${HEIGHT} at +${XOFF}+${YOFF} for ${DUR}s -> $OUT_MP4"

DISPLAY=:1 "$FFMPEG" -y -f x11grab -framerate 30 -video_size "${WIDTH}x${HEIGHT}" \
    -i ":1.0+${XOFF},${YOFF}" -t "$DUR" \
    -c:v libx264 -preset ultrafast -pix_fmt yuv420p \
    "$OUT_MP4" 2>&1 | tail -5

# Kill sim
kill -9 $SIM_PID 2>/dev/null || true
sleep 1
pkill -9 -f kit 2>/dev/null || true
echo "[gui_record] done. mp4 size: $(du -h "$OUT_MP4" 2>/dev/null | cut -f1)"

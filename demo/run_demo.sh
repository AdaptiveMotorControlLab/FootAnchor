#!/usr/bin/env bash
# Run the full video demo in an activated FootAnchor environment.
set -euo pipefail

DEMO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_DIR="$(dirname -- "$DEMO_DIR")"

# Demo settings. Pass a video as the first argument to override VIDEO.
VIDEO="$DEMO_DIR/input_videos/running3s.mp4"
PYTHON_BIN="python"
SLAM_PRESET="24gb"  # 256 keyframes for short clips. Use standard for 2,800.
FUSION_ALPHA="0.1"  # FootAnchor fusion weight per frame at 30 fps.
RUN_ROOT="$DEMO_DIR/runs"

if [[ ${1-} == --help || ${1-} == -h ]]; then
    printf 'Usage: %s [video.mp4]\nDefault video: %s\n' "$0" "$VIDEO"
    exit 0
fi
if (( $# > 1 )); then
    printf 'Usage: %s [video.mp4]\n' "$0" >&2
    exit 2
fi
if (( $# == 1 )); then VIDEO="$1"; fi
if [[ ! -f "$VIDEO" ]]; then
    printf 'Video not found: %s\nPass a video with %s /path/to/video.mp4\n' "$VIDEO" "$0" >&2
    exit 1
fi
VIDEO="$(realpath -- "$VIDEO")"
name="$(basename -- "$VIDEO")"
family="$RUN_ROOT/videos_$(date +%m%d)"
mkdir -p -- "$family"
run_dir="$(mktemp -d --suffix="_$(date +%Y-%m-%d_%H%M%S)" -- "$family/${name%.*}_XXXXXX")"
output="$run_dir/output"

# Keep the command, sources, and log with the predictions.
mkdir -p -- "$run_dir/source/demo"
cp -- "$DEMO_DIR/run_demo.sh" "$DEMO_DIR/run_demo.py" "$run_dir/source/demo/"
cp -R -- "$PROJECT_DIR/footanchor" "$run_dir/source/"
cmd=("$PYTHON_BIN" "$DEMO_DIR/run_demo.py" --video "$VIDEO" --run-dir "$output"
     --slam-preset "$SLAM_PRESET" --fusion-alpha "$FUSION_ALPHA" --save-scene)
printf '%q ' "${cmd[@]}" > "$run_dir/command.sh"
printf '\n' >> "$run_dir/command.sh"
exec > >(tee "$run_dir/run.log") 2>&1
printf 'Video: %s\nOutput: %s\n' "$VIDEO" "$output"
"${cmd[@]}"
printf '\nOpen the result in the viewer:\n  %q --run-dir %q\n' \
    "$DEMO_DIR/view_demo.sh" "$output"

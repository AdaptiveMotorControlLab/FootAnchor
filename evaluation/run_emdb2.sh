#!/usr/bin/env bash
set -euo pipefail

EVALUATION_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_DIR="$(dirname -- "$EVALUATION_DIR")"

# Defaults for inference on EMDB-2 frames. Command-line flags override these.
PYTHON_BIN="python"
EMDB_ROOT=""
ASSETS_ROOT=""  # Empty uses FOOTANCHOR_ASSETS or the source checkout.
SMPL_ROOT=""  # Empty uses data/smpl under the assets directory.
CHECKPOINT=""  # Empty uses the release MotionAdapter checkpoint.
SLAM_PRESET="standard"
SLAM_CONFIG=""  # A custom config takes precedence over SLAM_PRESET.
SEQUENCES=()  # Empty selects all 25 EMDB-2 sequences.
RUN_ROOT="$EVALUATION_DIR/runs"

source "$EVALUATION_DIR/_run_common.sh"
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
COMMAND=("$PYTHON_BIN" -P -m footanchor.evaluation.run_emdb2)
parse_run_options "$@"
show_help_or_check_output "${COMMAND[@]}"

DEFAULTS=()
add_default --emdb-root "$EMDB_ROOT"
add_default --assets-root "$ASSETS_ROOT"
add_default --smpl-root "$SMPL_ROOT"
add_default --checkpoint "$CHECKPOINT"
add_default_sequences
if ! has_option --slam-preset && ! has_option --slam-config; then
    if [[ -n "$SLAM_CONFIG" ]]; then DEFAULTS+=(--slam-config "$SLAM_CONFIG")
    else DEFAULTS+=(--slam-preset "$SLAM_PRESET"); fi
fi

run_dir="$(create_run_dir "$RUN_ROOT" frames emdb2_online)"
run_logged "$run_dir" "${BASH_SOURCE[0]}" "${COMMAND[@]}" "${DEFAULTS[@]}" "${FORWARD[@]}" --run-dir "$run_dir/output"

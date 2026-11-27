#!/usr/bin/env bash
set -euo pipefail

EVALUATION_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_DIR="$(dirname -- "$EVALUATION_DIR")"

# Defaults for scoring from saved predictions. Command-line flags override these.
PYTHON_BIN="python"
EMDB_ROOT="$PROJECT_DIR/datasets/emdb"
PREDICTION_ROOT="$PROJECT_DIR/results/emdb2_results"
HUMAN_ROOT="$PREDICTION_ROOT/human"
CAMERA_MODE="raw"  # raw replays FootAnchor, final scores saved camera poses.
CAMERA_ROOT="$PREDICTION_ROOT/${CAMERA_MODE}_global_pose"
SMPL_ROOT=""  # Empty uses the configured assets directory.
OBSERVER_PRESET=""  # Empty uses the release observer for raw replay.
SEQUENCES=()  # Empty selects all 25 EMDB-2 sequences.
RUN_ROOT="$EVALUATION_DIR/runs"

source "$EVALUATION_DIR/_run_common.sh"
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
COMMAND=("$PYTHON_BIN" -P -m footanchor evaluate)
parse_run_options "$@"
show_help_or_check_output "${COMMAND[@]}"

DEFAULTS=()
add_default --emdb-root "$EMDB_ROOT"
add_default --human-root "$HUMAN_ROOT"
add_default --smpl-root "$SMPL_ROOT"
add_default_sequences

if has_option --raw-camera-root; then
    CAMERA_MODE="raw"
elif has_option --final-camera-root; then
    CAMERA_MODE="final"
elif [[ -n "$CAMERA_ROOT" ]]; then
    [[ "$CAMERA_MODE" == raw || "$CAMERA_MODE" == final ]] || fail "CAMERA_MODE must be raw or final."
    DEFAULTS+=("--${CAMERA_MODE}-camera-root" "$CAMERA_ROOT")
fi
if [[ "$CAMERA_MODE" == raw ]]; then add_default --observer-preset "$OBSERVER_PRESET"; fi

run_dir="$(create_run_dir "$RUN_ROOT" saved "emdb2_${CAMERA_MODE}")"
run_logged "$run_dir" "${BASH_SOURCE[0]}" "${COMMAND[@]}" "${DEFAULTS[@]}" "${FORWARD[@]}" --run-dir "$run_dir/output"

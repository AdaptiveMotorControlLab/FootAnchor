#!/usr/bin/env bash
# Train the HMR backbone, SMPL head, and decoder with MotionAdapter.
set -euo pipefail

TRAIN_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_DIR="$(dirname -- "$TRAIN_DIR")"

# Editable defaults. Command-line options override these values.
PYTHON_BIN="python"
DATASET_ROOT="$PROJECT_DIR/datasets"
ASSETS_ROOT=""  # Empty uses FOOTANCHOR_ASSETS or the checkout.
SEED=0

export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
args=(--dataset-root "$DATASET_ROOT" --seed "$SEED")
if [[ -n "$ASSETS_ROOT" ]]; then args+=(--assets-root "$ASSETS_ROOT"); fi
exec "$PYTHON_BIN" -P -m footanchor train "${args[@]}" "$@"

#!/usr/bin/env bash
# Open a completed demo in the browser using the active Python environment.
set -euo pipefail

DEMO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PYTHON_BIN="python"

exec "$PYTHON_BIN" "$DEMO_DIR/view_demo.py" "$@"

#!/usr/bin/env bash
# Prepare every DigiDogs input and evaluate FootAnchor on dogs.
#
#   ./animals/run_digidogs.sh animals/datasets/digidogs /path/to/work [00109 ...]
#
# The model steps run in their own Python environments (see animals/README.md):
#   PRIMA_PYTHON, PRIMA_ROOT        PRIMA checkout and its environment
#   DIGIDOGS_PYTHON, DIGIDOGS_ROOT  DigiDogs_release checkout and its environment
#   SLAM_PYTHON                     environment with the footanchor package (docs/INSTALL.md)
#   PYTHON                          environment for frames, ground truth and evaluation (default: python)
# Without sequence IDs, every sequence is prepared and the unseen split (val + test) is evaluated.
set -euo pipefail

if [ $# -lt 2 ]; then
  sed -n '2,12p' "$0"
  exit 1
fi
DATASET="$(cd "$1" && pwd)"
WORK="$2"
shift 2
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${PRIMA_PYTHON:?set PRIMA_PYTHON}" "${PRIMA_ROOT:?set PRIMA_ROOT}"
: "${DIGIDOGS_PYTHON:?set DIGIDOGS_PYTHON}" "${DIGIDOGS_ROOT:?set DIGIDOGS_ROOT}" "${SLAM_PYTHON:?set SLAM_PYTHON}"
PYTHON="${PYTHON:-python}"
export PYTHONPATH="$HERE:$(dirname "$HERE")${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd)"
SEQUENCES=()
if [ $# -gt 0 ]; then SEQUENCES=(--sequences "$@"); fi
COMMON=(--dataset-root "$DATASET" --frames "$WORK/frames" "${SEQUENCES[@]}")

"$PYTHON" -m footanchor_animals frames "${COMMON[@]}"
"$PYTHON" -m footanchor_animals ground-truth "${COMMON[@]}" --inputs "$WORK/inputs"
"$PRIMA_PYTHON" -m footanchor_animals prima "${COMMON[@]}" --inputs "$WORK/inputs" --prima-root "$PRIMA_ROOT"
"$DIGIDOGS_PYTHON" -m footanchor_animals digidogs-model "${COMMON[@]}" --inputs "$WORK/inputs" --digidogs-root "$DIGIDOGS_ROOT"
"$SLAM_PYTHON" -m footanchor_animals camera "${COMMON[@]}" --inputs "$WORK/inputs"
"$PYTHON" -m footanchor_animals evaluate --inputs "$WORK/inputs" --frames "$WORK/frames" "${SEQUENCES[@]}" \
  --out "$WORK/results_$(date +%Y-%m-%d_%H%M%S)"

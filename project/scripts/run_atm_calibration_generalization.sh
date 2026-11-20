#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${AIRPORT_PYTHON:-}" ]]; then
    PYTHON_BIN="$AIRPORT_PYTHON"
elif [[ -x "$HOME/miniconda3/envs/airport/bin/python" ]]; then
    PYTHON_BIN="$HOME/miniconda3/envs/airport/bin/python"
else
    PYTHON_BIN="$(command -v python3)"
fi
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/airport-calibration-mpl}"
exec "$PYTHON_BIN" "$SCRIPT_DIR/run_atm_calibration_generalization.py" "$@"

#!/usr/bin/env bash
# Only saved-forecast follow-ups; no fitting or dense/random forecasts.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
for stage in inventory postprocess cases inference report; do
    bash "$SCRIPT_DIR/run_atm_feedback2.sh" --stage "$stage" "$@"
done

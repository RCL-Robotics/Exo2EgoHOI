#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

config=configs/inference.yaml
if [[ $# -gt 0 && $1 != -* ]]; then
    config=$1
    shift
fi

exec "${PYTHON:-python}" inference.py --config "$config" "$@"

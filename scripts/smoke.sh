#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/smoke.py "${1:-runs/smoke}"

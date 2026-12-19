#!/usr/bin/env bash
set -euo pipefail

cd /Users/parvsaini/Desktop/SentinelGraph/SentinelGraph
PYTHON_BIN="/opt/anaconda3/envs/sentinelgraph/bin/python"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Missing sentinelgraph python at $PYTHON_BIN" >&2
  exit 1
fi

exec "$PYTHON_BIN" -m streamlit run app/streamlit_app.py "$@"

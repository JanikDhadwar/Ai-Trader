#!/usr/bin/env bash
# Launches the V28 platform backend using the Ai-Trader repo's OWN
# virtualenv, so it shares the exact same stable-baselines3 / torch /
# pandas / yfinance install your model was built and validated with.
#
# Usage:
#   AI_TRADER_REPO=/home/you/Ai-Trader ./run.sh
#
# See ARCH_SETUP.md for full first-time setup on Arch Linux.
set -euo pipefail

: "${AI_TRADER_REPO:?Set AI_TRADER_REPO to the absolute path of your cloned Ai-Trader repo}"

VENV_PY="$AI_TRADER_REPO/.venv/bin/python"
if [ ! -x "$VENV_PY" ]; then
  echo "ERROR: $VENV_PY not found. Create it first — see ARCH_SETUP.md step 3." >&2
  exit 1
fi

PLATFORM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Installing platform web-layer requirements into $AI_TRADER_REPO/.venv ..."
"$VENV_PY" -m pip install -q -r "$PLATFORM_DIR/backend/requirements.txt"

echo "Starting V28 platform backend on http://0.0.0.0:8000 (LAN) ..."
cd "$PLATFORM_DIR/backend"
export AI_TRADER_REPO
exec "$VENV_PY" -m uvicorn app.main:app --host 0.0.0.0 --port 8000

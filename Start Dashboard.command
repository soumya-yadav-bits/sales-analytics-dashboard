#!/bin/bash
# Double-click this file to start the Sales Analytics Dashboard.
# First run: creates a private Python environment and installs libraries (2-5 minutes).
# Later runs: starts in a few seconds. Close this window to stop the dashboard.

cd "$(dirname "$0")" || exit 1
echo "=== Sales Analytics Dashboard ==="

# Pick the newest Python 3.10+ available
PY=""
for cand in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
      PY="$cand"; break
    fi
  fi
done

if [ -z "$PY" ]; then
  echo ""
  echo "Python 3.10 or newer was not found."
  echo "Install it from https://www.python.org/downloads/ and double-click this file again."
  read -r -p "Press Enter to close..."
  exit 1
fi
echo "Using $($PY --version)"

if [ ! -x ".venv/bin/python" ]; then
  echo "First run: setting up (this takes a few minutes)..."
  "$PY" -m venv .venv || { read -r -p "Could not create environment. Press Enter to close..."; exit 1; }
fi

# shellcheck disable=SC1091
source .venv/bin/activate

if [ ! -f ".venv/.installed" ] || [ requirements.txt -nt ".venv/.installed" ]; then
  echo "Installing libraries..."
  python -m pip install --quiet --upgrade pip
  if python -m pip install --quiet -r requirements.txt; then
    touch .venv/.installed
  else
    read -r -p "Installing libraries failed (check your internet). Press Enter to close..."
    exit 1
  fi
fi

echo ""
echo "Starting... your browser will open at http://localhost:8501"
echo "Keep this window open while you use the dashboard. Close it to stop."
echo ""
# Open the browser once the server is up (headless mode skips Streamlit's first-run email prompt)
( for _ in $(seq 1 30); do
    sleep 1
    if curl -s -o /dev/null http://localhost:8501; then
      command -v open >/dev/null 2>&1 && open "http://localhost:8501"
      break
    fi
  done ) &
python -m streamlit run app.py --server.headless true --server.port 8501

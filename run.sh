#!/usr/bin/env bash
# Starts everything (Mac/Linux). Run: bash run.sh
cd "$(dirname "$0")/backend" || exit 1

PY=python3
command -v "$PY" >/dev/null 2>&1 || { echo "Python 3 was not found. Install Python 3.12 and run this again."; exit 1; }

echo "============================================================"
echo " Diagnostic tool - starting"
echo "============================================================"
echo "[1/4] Using the Python that is already installed (no separate environment, nothing is downloaded twice)."
echo "[2/4] Installing only what is missing (packages you already have are skipped)..."
"$PY" -m pip install -q -r requirements.txt || { echo "Installing failed. Read the message above and send it to the team."; exit 1; }
echo "[3/4] Checking the breast models (the first time downloads about 410 MB, with a progress bar)..."
"$PY" download_models.py
echo
echo "[4/4] Starting the server and loading the models..."
echo
echo "  Website:   http://127.0.0.1:8000"
echo "  API docs:  http://127.0.0.1:8000/docs"
echo "  Status:    http://127.0.0.1:8000/health"
echo
echo "The browser opens by itself when everything is ready. Do not close this window."

# Wait in the background until the server answers, then open the website.
(
  start=$(date +%s)
  for i in $(seq 1 1800); do
    if curl -s -o /dev/null --max-time 2 http://127.0.0.1:8000/health; then
      echo; echo "READY - opening the website..."
      if command -v open >/dev/null 2>&1; then open http://127.0.0.1:8000
      elif command -v xdg-open >/dev/null 2>&1; then xdg-open http://127.0.0.1:8000
      fi
      break
    fi
    printf "\rLoading the models... %s s (usually 1 to 2 minutes)   " "$(( $(date +%s) - start ))"
    sleep 1
  done
) &

"$PY" -m uvicorn main:app

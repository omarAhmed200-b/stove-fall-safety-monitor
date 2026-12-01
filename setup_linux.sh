#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
PYTHON_BIN="${PYTHON_BIN:-python3}"

"$PYTHON_BIN" --version
if [ ! -x .venv/bin/python ]; then
  "$PYTHON_BIN" -m venv .venv
fi

. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/download_models.py
python -c "import cv2, torch, ultralytics; print(f'Validation OK - torch={torch.__version__}, CUDA={torch.cuda.is_available()}, ultralytics={ultralytics.__version__}')"
python integrated_monitor.py --help

echo "Setup complete. Start with: .venv/bin/python integrated_monitor.py --source 0"

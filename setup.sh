#!/usr/bin/env bash
# PowderCast setup for macOS / Linux.
# Creates .venv, installs everything, and picks the GPU build of PyTorch if an NVIDIA GPU is present.
#
#   bash setup.sh
set -euo pipefail
cd "$(dirname "$0")"

PY=$(command -v python3.12 || command -v python3.13 || command -v python3.11 || command -v python3 || true)
if [ -z "$PY" ]; then echo "Python 3.11+ not found. Install Python 3.12 first."; exit 1; fi
echo "Using Python: $PY ($($PY --version))"

[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA GPU found - installing CUDA build of PyTorch ..."
  .venv/bin/python -m pip install --force-reinstall --no-deps torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
else
  echo "No NVIDIA GPU found - using the default PyTorch build."
fi

.venv/bin/python -c "import torch, sklearn, pandas; print('torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
echo
echo "Done. Activate with:  source .venv/bin/activate   - then see SETUP.md"

#!/bin/bash
# One-time setup on the cluster, from the repository root (for example a clone in /scratch/$USER/sharp-loops):
#   bash scripts/hpc/setup.sh
# Builds .venv if missing and runs the tests.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs results
if [ ! -x .venv/bin/python ]; then
  # the cluster's default python is 3.9 (too old for torch 2.15); uv fetches a standalone 3.12.
  # Install uv once with: curl -LsSf https://astral.sh/uv/install.sh | sh   (puts it in ~/.local/bin)
  export UV_CACHE_DIR=/scratch/$USER/.uv-cache   # home is small; keep the package cache on scratch
  ~/.local/bin/uv venv --python 3.12 .venv
  ~/.local/bin/uv pip install --python .venv/bin/python -r requirements.txt
fi
.venv/bin/python -c "import sys, torch; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda)"
.venv/bin/python -m pytest -q -x tests 2>&1 | tail -3
echo SETUP_DONE

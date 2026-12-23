#!/usr/bin/env bash
set -e

TOKEN="${JUPYTER_TOKEN:-localgpu}"

echo "======================================================================"
echo " PandaPickCube — локальный GPU-контейнер (Windows Docker + WSL2)"
echo "======================================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "--- nvidia-smi ---"
  nvidia-smi || true
else
  echo "nvidia-smi НЕ НАЙДЕН: GPU не проброшена в контейнер."
fi

if [ -f /workspace/check_gpu.py ]; then
  python3 /workspace/check_gpu.py || true
fi

echo "Jupyter Lab: http://localhost:8888/lab/tree/panda_experiments_local.ipynb?token=${TOKEN}"
echo "TensorBoard: http://localhost:6006"

exec jupyter lab \
  --ip=0.0.0.0 \
  --port=8888 \
  --no-browser \
  --allow-root \
  --ServerApp.root_dir=/workspace \
  --ServerApp.token="${TOKEN}" \
  --ServerApp.password='' \
  --ServerApp.default_url="/lab/tree/panda_experiments_local.ipynb"

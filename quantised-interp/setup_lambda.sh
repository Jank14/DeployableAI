#!/usr/bin/env bash
# One-time setup on a fresh Lambda instance. Safe to re-run.
# Uses its own virtual env so it never touches Lambda Stack's system Python (the usual cause of broken installs).
set -euo pipefail

echo "== GPU and driver =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h "$HOME" | tail -1

VENV="$HOME/qenv"
if [ ! -d "$VENV" ]; then python3 -m venv "$VENV"; fi
source "$VENV/bin/activate"
python -m pip install -q -U pip wheel

# PyTorch 2.9 built for the newest CUDA this driver supports.
# CUDA 13.0 wheels need driver >= 580; otherwise use the CUDA 12.8 wheels (driver >= 570).
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if [ "$DRV" -ge 580 ]; then IDX=cu130; else IDX=cu128; fi
echo "== installing torch 2.9 ($IDX) for driver $DRV =="
python -m pip install -q "torch==2.9.*" --index-url "https://download.pytorch.org/whl/$IDX"

# Freeze the torch we just installed, so jlens (or anything else) can't swap it for another build.
python -c "import torch; print('torch==' + torch.__version__)" > "$HOME/torch_constraint.txt"

echo "== installing jlens + the rest =="
python -m pip install -q -c "$HOME/torch_constraint.txt" \
  "git+https://github.com/anthropics/jacobian-lens#egg=jlens" \
  accelerate gguf sentencepiece datasets pandas matplotlib huggingface_hub scipy

echo "== check =="
python - <<'PY'
import torch, transformers, importlib
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU ok:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("transformers", transformers.__version__)
from transformers.utils import is_gguf_available
print("gguf readable by transformers:", is_gguf_available())
for p in ["jlens", "gguf", "accelerate"]:
    try: importlib.import_module(p); print(p, "ok")
    except Exception as e: print(p, "FAILED:", e)
PY
echo "Setup done. Next: bash run_lambda.sh (inside tmux)."

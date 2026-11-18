#!/usr/bin/env bash
# One-time setup on a RunPod pod (any PyTorch template). Safe to re-run.
# Everything lives on /workspace (the pod's volume), so a stopped-and-restarted pod keeps the venv and model cache.
set -euo pipefail
cd "$(dirname "$0")"

echo "== GPU and driver =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h /workspace | tail -1

apt-get -qq update >/dev/null 2>&1 && apt-get -qq install -y tmux git >/dev/null 2>&1 || echo "(apt not available; tmux may already be there)"

VENV=/workspace/qenv
[ -d "$VENV" ] || python3 -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install -q -U pip wheel

# PyTorch 2.9 for the newest CUDA this host's driver supports (RunPod hosts differ).
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
if   [ "$DRV" -ge 580 ]; then IDX=cu130
elif [ "$DRV" -ge 570 ]; then IDX=cu128
else IDX=cu126; fi
echo "== installing torch 2.9 ($IDX) for driver $DRV =="
python -m pip install -q "torch==2.9.*" --index-url "https://download.pytorch.org/whl/$IDX"
python -c "import torch; print('torch==' + torch.__version__)" > /workspace/torch_constraint.txt

echo "== installing the rest =="
python -m pip install -q -c /workspace/torch_constraint.txt \
  "git+https://github.com/anthropics/jacobian-lens#egg=jlens" \
  transformers accelerate gguf sentencepiece datasets pandas matplotlib huggingface_hub scipy

echo "== check =="
python - <<'PY'
import torch, transformers, importlib
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU ok:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("transformers", transformers.__version__)
from transformers.utils import is_gguf_available
print("gguf readable by transformers:", is_gguf_available())
for p in ["jlens", "gguf", "accelerate", "huggingface_hub"]:
    try: importlib.import_module(p); print(p, "ok")
    except Exception as e: print(p, "FAILED:", e)
PY
echo "Setup done. Next:  tmux new -s q   then   bash run_queue.sh"

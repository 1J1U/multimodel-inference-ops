#!/usr/bin/env bash
# Pre-download all weights into the Hugging Face cache (resumable). ~28 GB.
set -euo pipefail
pip install -q -U "huggingface_hub[cli]>=0.24"
export HF_HOME=${HF_CACHE:-$HOME/.cache/huggingface}
export HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER:-0}
huggingface-cli download Qwen/Qwen2.5-7B-Instruct
huggingface-cli download Qwen/Qwen2.5-7B-Instruct-AWQ
# SDXL: only the fp16 safetensors variant + configs/tokenizers (skips ~20 GB of fp32/onnx/flax files)
huggingface-cli download stabilityai/stable-diffusion-xl-base-1.0 \
  --include "*.json" "*.txt" "*fp16.safetensors" "tokenizer/*" "tokenizer_2/*"
# torchvision detector weights (~170 MB) into TORCH_HOME
python3 - <<'PY' || echo "torchvision not installed locally; the vision container will download the weights on first start"
import os
os.environ.setdefault("TORCH_HOME", os.path.expanduser(os.environ.get("TORCH_CACHE", "~/.cache/torch")))
from torchvision.models import detection
detection.fasterrcnn_resnet50_fpn_v2(weights="DEFAULT")
print("torchvision weights cached in", os.environ["TORCH_HOME"])
PY
echo "done. du -sh $HF_HOME: $(du -sh "$HF_HOME" | cut -f1)"

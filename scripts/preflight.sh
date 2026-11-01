#!/usr/bin/env bash
# Checks the host before the first run. Prints what to fix; never changes anything.
set -u
ok(){ printf "  \033[32mOK\033[0m   %s\n" "$1"; }
warn(){ printf "  \033[33mWARN\033[0m %s\n" "$1"; }
bad(){ printf "  \033[31mFAIL\033[0m %s\n" "$1"; }
GPU_ID=${GPU_ID:-0}

echo "== GPU / driver"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv,noheader
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  ok "driver major version $DRV"
  if   [ "$DRV" -ge 570 ]; then echo "       -> any recent vllm/vllm-openai tag works (CUDA 12.8 images need >= 570)"
  elif [ "$DRV" -ge 550 ]; then echo "       -> use VLLM_IMAGE=vllm/vllm-openai:v0.6.6.post1 (CUDA 12.4)"
  elif [ "$DRV" -ge 530 ]; then echo "       -> use VLLM_IMAGE=vllm/vllm-openai:v0.6.3.post1 (CUDA 12.1)"
  else bad "driver too old for CUDA 12 images"; fi
  USED=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  [ "${USED:-0}" -lt 1000 ] && ok "GPU $GPU_ID is idle (${USED} MiB used)" || warn "GPU $GPU_ID already uses ${USED} MiB -> pick another GPU_ID or ask lab mates; results will be noisy"
  nvidia-smi -i "$GPU_ID" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
else
  bad "nvidia-smi not found"
fi

echo "== Docker"
if command -v docker >/dev/null && docker info >/dev/null 2>&1; then
  ok "docker daemon reachable"
  docker compose version >/dev/null 2>&1 && ok "docker compose v2" || bad "docker compose v2 plugin missing"
  if docker run --rm --gpus "device=$GPU_ID" nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi -L >/dev/null 2>&1; then
    ok "containers can see the GPU (NVIDIA Container Toolkit)"
  else
    warn "containers cannot access the GPU -> use the native stack: make native-up (see docs/RUNBOOK.md)"
  fi
else
  warn "docker not usable for this user -> use the native stack: make native-up"
fi

echo "== Disk / memory"
df -h "${HF_CACHE:-$HOME/.cache/huggingface}" 2>/dev/null | tail -1 || df -h ~ | tail -1
free -g | head -2
echo "   need ~30 GB for weights (Qwen2.5-7B BF16 15 GB, AWQ 5.5 GB, SDXL fp16 7 GB) and ~16 GB RAM"

echo "== Ports"
for p in 6379 8000 8002 8080 9101 9400 9090 3000 7070; do
  if (exec 3<>/dev/tcp/127.0.0.1/$p) 2>/dev/null; then warn "port $p already in use"; exec 3>&-; fi
done
ok "port check done"

echo "== Python (for the benchmark harness / native stack)"
python3 -c "import sys; print('   python', sys.version.split()[0])"
python3 -c "import torch; print('   torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())" 2>/dev/null || echo "   torch not installed in this env (fine for the docker stack)"

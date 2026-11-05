> Device under test: NVML index 0, NVIDIA RTX A6000, driver 580.178.04. The GPU line below is the harness header and prints only the last row of nvidia-smi (index 7, RTX PRO 5000 Blackwell). Metrics and process memory are from GPU 0. Launch used CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=0. The LLM process column is blank because the exporter names the engine `python3.11`. Median engine memory was 21.58 GiB (BF16), 20.89 GiB (AWQ 0.45), 11.47 GiB (AWQ 0.25). Co-resident the whole window: vision_worker 1.71 GiB, image_worker 9.14 GiB, a non-stack `python` at 0.64 GiB.

# Experiment results: `awq-cmp`

- GPU: `7, NVIDIA RTX PRO 5000 Blackwell, 580.178.04, 48935 MiB, 5`
- git: `7532bb77eda04130e8a622802a79fea94b32750c`  time: 2026-11-05 11:47:50 UTC

Latency = end-to-end at the client. LLM: TTFT/TPOT measured on the token stream. Image: job created -> finished. Percentiles exclude the warm-up window.

## 1. Baseline (isolated workloads)

| scenario | offered/s | ok/s | TTFT p50 | TTFT p95 | TPOT p50 | TPOT p95 | tok/s | gpu_mem_util | KV capacity (tokens) | LLM process GiB | GPU mem peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cfg_llm_bf16 | 6.56 | 6.07 | 0.211 | 2.25 | 0.0664 | 0.0771 | 777 | 0.45 | 110160 | – | 34 |
| cfg_llm_awq | 6.56 | 6.18 | 0.153 | 0.343 | 0.0324 | 0.0555 | 791 | 0.45 | 271360 | – | 33 |
| cfg_llm_awq_lowmem | 6.56 | 6.24 | 0.14 | 0.325 | 0.0279 | 0.0549 | 798 | 0.25 | 93856 | – | 23.6 |

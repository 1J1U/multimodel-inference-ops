# Experiment results: `a6000-full`

- GPU: `7, NVIDIA RTX PRO 5000 Blackwell, 580.178.04, 48935 MiB, 5`
- git: `1c94724fa0709001c044b275c7f409ef7f016836`  time: 2026-11-05 05:46:31 UTC

Latency = end-to-end at the client. LLM: TTFT/TPOT measured on the token stream. Image: job created -> finished. Percentiles exclude the warm-up window.

## 1. Baseline (isolated workloads)

| workload | knee capacity (req/s) | in-flight at knee | p95 @ lowest load (s) | p95 @ knee (s) | max throughput (req/s) |
|---|---|---|---|---|---|
| LLM | 8 | 60.5 | 3.63 | 9.19 | 8.47 |
| Vision | 20 | 1.93 | 0.136 | 0.309 | 24.2 |
| Image gen | 0.3 | 3.22 | 6.79 | 15.8 | 0.365 |

![baseline_llm.png](baseline_llm.png)

![baseline_vision.png](baseline_vision.png)

![baseline_image.png](baseline_image.png)

| scenario | wl | offered/s | ok/s | success | p50 s | p95 s | TTFT p95 | TPOT p95 | vision infer p95 ms | vision batch | GPU util % | VRAM GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_image_r0.1 | image | 0.153 | 0.141 | 1 | 2.84 | 6.79 | – | – | – | – | 34.9 | 37.9 |
| base_image_r0.2 | image | 0.271 | 0.271 | 1 | 4.67 | 9.07 | – | – | – | – | 71.4 | 37.9 |
| base_image_r0.3 | image | 0.376 | 0.365 | 1 | 10.7 | 15.8 | – | – | – | – | 87.1 | 37.9 |
| base_image_r0.4 | image | 0.518 | 0.0941 | 1 | 75.9 | 102 | – | – | – | – | 64.9 | 37.9 |
| base_llm_r1 | llm | 0.927 | 0.964 | 1 | 3.41 | 3.63 | 0.146 | 0.0276 | – | – | 81.7 | 35.2 |
| base_llm_r12 | llm | 12.2 | 8.47 | 1 | 19.1 | 28.7 | 22.8 | 0.0575 | – | – | 91.8 | 37.9 |
| base_llm_r2 | llm | 1.82 | 1.87 | 1 | 3.68 | 4 | 0.161 | 0.0306 | – | – | 94.1 | 35.3 |
| base_llm_r4 | llm | 4.09 | 4.2 | 1 | 4.77 | 5.74 | 0.193 | 0.0441 | – | – | 90.2 | 35.5 |
| base_llm_r8 | llm | 7.95 | 7.8 | 1 | 7.57 | 9.19 | 1.74 | 0.0603 | – | – | 92.1 | 36.5 |
| base_vision_r10 | vision | 9.8 | 9.78 | 1 | 0.0621 | 0.136 | – | – | 78.4 | 1 | 11.7 | 37.9 |
| base_vision_r20 | vision | 19.6 | 19.6 | 1 | 0.0967 | 0.309 | – | – | 71.2 | 1 | 21.3 | 37.9 |
| base_vision_r40 | vision | 39.2 | 24.2 | 1 | 17.9 | 30.7 | – | – | 82.9 | 1 | 27.4 | 37.9 |
| smoke | llm | 0.667 | 0.667 | 1 | 3.67 | 7.02 | 0.194 | 0.0538 | – | – | 97.5 | 35.2 |
| smoke | vision | 1.67 | 1.6 | 1 | 0.103 | 0.219 | – | – | 125 | 1 | 97.5 | 35.2 |
| smoke | image | 0.133 | 0 | 1 | 5.91 | 6.81 | – | – | – | – | 97.5 | 35.2 |

## 2-3. Contention and optimisation (same mixed load, one change at a time)

![policies.png](policies.png)

| scenario | wl | offered/s | success | p95 s | isolated p95 s | x isolated | TTFT p95 | TPOT p95 | vis infer p95 ms | vis queue p95 ms | img queue p95 s | img run p95 s | img yield s | SLO attain. | GPU % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mix_naive | llm | 4.12 | 1 | 26.6 | 5.74 | 4.64x | 14.3 | 0.135 | – | – | – | – | – | 0 | 99.6 |
| mix_naive | vision | 9.72 | 1 | 28.6 | 0.136 | 211x | – | – | 162 | 2.84e+04 | – | – | – | 0.00142 | 99.6 |
| mix_naive | image | 0.283 | 1 | 83.9 | 9.07 | 9.26x | – | – | – | – | 79.3 | 5.59 | 0 | 0.195 | 99.6 |
| mix_opt1_vision_batching | llm | 4.12 | 1 | 24.9 | 5.74 | 4.34x | 12.7 | 0.137 | – | – | – | – | – | 0 | 99.9 |
| mix_opt1_vision_batching | vision | 9.72 | 1 | 1.46 | 0.136 | 10.8x | – | – | 890 | 627 | – | – | – | 0.118 | 99.9 |
| mix_opt1_vision_batching | image | 0.283 | 1 | 81.5 | 9.07 | 8.99x | – | – | – | – | 78.6 | 5.68 | 0 | 0.171 | 99.9 |
| mix_opt2_interactive_first | llm | 4.12 | 1 | 20.8 | 5.74 | 3.62x | 8.27 | 0.133 | – | – | – | – | – | 0.362 | 98.7 |
| mix_opt2_interactive_first | vision | 9.72 | 1 | 1.84 | 0.136 | 13.6x | – | – | 1.17e+03 | 726 | – | – | – | 0.332 | 98.7 |
| mix_opt2_interactive_first | image | 0.283 | 1 | 108 | 9.07 | 11.9x | – | – | – | – | 103 | 9.24 | 0.681 | 0 | 98.7 |
| mix_opt3_image_batch2 | llm | 4.12 | 1 | 20.4 | 5.74 | 3.55x | 7.98 | 0.133 | – | – | – | – | – | 0.369 | 98.9 |
| mix_opt3_image_batch2 | vision | 9.72 | 1 | 1.24 | 0.136 | 9.18x | – | – | 766 | 459 | – | – | – | 0.375 | 98.9 |
| mix_opt3_image_batch2 | image | 0.283 | 1 | 108 | 9.07 | 11.9x | – | – | – | – | 102 | 9.13 | 0.69 | 0 | 98.9 |

![vision_breakdown.png](vision_breakdown.png)

![timeline](timeline_mix_naive.png)

![timeline](timeline_mix_opt1_vision_batching.png)

![timeline](timeline_mix_opt2_interactive_first.png)

![timeline](timeline_mix_opt3_image_batch2.png)

## 4. Overload: admission control

| scenario | wl | in-flight limit | offered/s | ok/s | 429s | p50 s (admitted) | p95 s (admitted) | TTFT p95 | SLO attain. (of offered) |
|---|---|---|---|---|---|---|---|---|---|
| overload_no_admission | llm | None | 11.8 | 6.78 | 0 | 39.9 | 64.2 | 56.7 | 0.00497 |
| overload_no_admission | vision | None | 29.1 | 12.6 | 0 | 34.1 | 57.7 | – | 0 |
| overload_admission | llm | 73 | 11.8 | 6.76 | 422 | 9.18 | 13.4 | 4.63 | 0.407 |
| overload_admission | vision | 4 | 29.1 | 13.8 | 1301 | 0.263 | 0.363 | – | 0.194 |

![overload.png](overload.png)

## 5. Configuration and model version

| gpu_mem_util | KV capacity (tokens) | TTFT p95 s | TPOT p95 s | tok/s | max running | max waiting | max KV usage | preemptions | VRAM peak GiB |
|---|---|---|---|---|---|---|---|---|---|
| 0.4 | 66736 | 73.6 | 0.0627 | 392 | 28 | 120 | 0.999 | 19 | 44.5 |
| 0.5 | 155728 | 36.8 | 0.113 | 416 | 64 | 82 | 0.999 | 12 | 47.6 |

![config_gmu.png](config_gmu.png)

| scenario | offered/s | ok/s | TTFT p50 | TTFT p95 | TPOT p50 | TPOT p95 | tok/s | gpu_mem_util | KV capacity (tokens) | LLM process GiB | GPU mem peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cfg_llm_bf16 | 6.56 | 6.16 | 0.14 | 0.817 | 0.0471 | 0.0612 | 789 | 0.45 | 111232 | – | 45.3 |

## 6. Fault injection

| metric | image_worker_crash | oom_guarded | oom_unguarded | oom_worker_guard |
|---|---|---|---|---|
| fault_at_s | 40 | 20 | 20 | 20 |
| detected_by | metrics_down@0.0s, heartbeat_lost@5.0s, lease_reaped@15.0s | rejected_400@0.0s | metrics_down@5.9s, oom_log@62.8s, heartbeat_lost@68.6s, lease_reaped@78.6s, dead_lettered@166.6s | oom_log@52.2s, oom_counter@53.0s, dead_lettered@81.0s |
| detect_s | 0.00502 | 0.0126 | 5.95 | 52.2 |
| first_image_ok_after_s | 29.2 | 5.01 | 14.2 | 6.01 |
| requeued_jobs_done_after_s | 29.2 | – | – | – |
| image_submitted | 28 | 32 | 32 | 32 |
| image_ok | 28 | 28 | 28 | 28 |
| image_rejected_400 | 0 | 4 | 0 | 0 |
| image_failed_dlq | 0 | 0 | 4 | 4 |
| image_pending_at_window_end | 0 | 0 | 0 | 0 |
| image_lost | 0 | 0 | 0 | 0 |
| image_requeued | 1 | 0 | 4 | 0 |
| image_p95_s | 67.5 | 42.6 | 148 | 121 |
| image_worker_restarts | 1 | 0 | 3 | 0 |
| oom_events_logged | 0 | 0 | 3 | 7 |
| vision_success_rate | 1 | 1 | 1 | 1 |
| vision_p95_s | 0.778 | 1.02 | 0.786 | 0.794 |
| dlq_at_end | 0 | 0 | 4 | 4 |

![timeline](timeline_fault_image_worker_crash.png)

![timeline](timeline_fault_oom_guarded.png)

![timeline](timeline_fault_oom_unguarded.png)

![timeline](timeline_fault_oom_worker_guard.png)

## 7. Log evidence (structured JSON logs, counts per scenario window)

| scenario | gateway:lease_expired | gateway:pressure_change | gateway:request_rejected | image-worker:cuda_oom | image-worker:model_loaded |
|---|---|---|---|---|---|
| fault_image_worker_crash | 1 |  |  |  | 1 |
| fault_oom_guarded |  |  | 4 |  |  |
| fault_oom_unguarded | 12 |  |  | 3 | 3 |
| fault_oom_worker_guard |  |  |  | 7 |  |
| mix_opt1_vision_batching |  | 1 |  |  |  |
| mix_opt2_interactive_first |  | 5 |  |  |  |
| mix_opt3_image_batch2 |  | 4 |  |  |  |
| overload_admission |  |  | 1825 |  |  |

## 8. Coverage

2026-11-05 GPU 2 added four fault scenarios that do not restart vLLM: fault_image_worker_crash, fault_oom_unguarded, fault_oom_guarded, fault_oom_worker_guard. Exit code 0. image_lost was 0 in all four.

Still without A6000 latency numbers in this folder: cfg_gmu_0.60, fault_llm_outage, fault_vram_overcommit. cfg_gmu_0.60 died in a startup OOM because the 0.60 budget did not fit beside the other models. On 2026-11-02, cfg_llm_awq died the same way after a non-stack process (pid 1911417, name python3) held about 17 GiB on that GPU. The AWQ comparison was measured later, on 2026-11-05 NVML GPU 0, and is in results/awq-2026-11-05. Three repeats of the mixed stages are in results/mix-repeats-2026-11-05. CPU mock numbers for the unrun fault scenarios stay in the separate mock-final run.

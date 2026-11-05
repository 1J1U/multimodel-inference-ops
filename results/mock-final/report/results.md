# Experiment results: `mock-final`

- GPU: `n/a`
- git: `319ab8c510663b0ec76424f4a69278989a92fb4a`  time: 2026-11-01 21:39:30 KST

Latency = end-to-end at the client. LLM: TTFT/TPOT measured on the token stream. Image: job created -> finished. Percentiles exclude the warm-up window.

## 1. Baseline (isolated workloads)

| workload | knee capacity (req/s) | in-flight at knee | p95 @ lowest load (s) | p95 @ knee (s) | max throughput (req/s) |
|---|---|---|---|---|---|
| LLM | 4 | 21.5 | 4.16 | 6.23 | 4.1 |
| Vision | 40 | 2.01 | 0.0519 | 0.117 | 47.4 |
| Image gen | 0.3 | 3.62 | 9.36 | 15.6 | 0.343 |

![baseline_llm.png](baseline_llm.png)

![baseline_vision.png](baseline_vision.png)

![baseline_image.png](baseline_image.png)

| scenario | wl | offered/s | ok/s | success | p50 s | p95 s | TTFT p95 | TPOT p95 | vision infer p95 ms | vision batch | GPU util % | VRAM GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_image_r0.15 | image | 0.343 | 0.286 | 1 | 5.89 | 9.36 | – | – | – | – | 95 | 32.6 |
| base_image_r0.3 | image | 0.343 | 0.343 | 1 | 12.1 | 15.6 | – | – | – | – | 95 | 32.6 |
| base_llm_r1 | llm | 1 | 1.4 | 1 | 4 | 4.16 | 0.114 | 0.0319 | – | – | 60 | 30.7 |
| base_llm_r4 | llm | 3.6 | 4.1 | 1 | 5.37 | 6.23 | 0.132 | 0.0481 | – | – | 60 | 30.7 |
| base_llm_r8 | llm | 7.3 | 3.7 | 1 | 12 | 12.4 | 3.23 | 0.0965 | – | – | 60 | 30.7 |
| base_vision_r10 | vision | 12.1 | 12.1 | 1 | 0.0287 | 0.0519 | – | – | 23 | 1 | 15 | 30.7 |
| base_vision_r40 | vision | 38 | 37.9 | 1 | 0.0503 | 0.117 | – | – | 22.5 | 1 | 30 | 30.7 |
| base_vision_r80 | vision | 77.5 | 47.4 | 1 | 6.29 | 8.96 | – | – | 24.9 | 1 | 40 | 30.7 |
| smoke | llm | 0.571 | 0.714 | 1 | 3.79 | 3.82 | 0.113 | 0.0292 | – | – | 49.3 | 30.7 |
| smoke | vision | 1.43 | 1.43 | 1 | 0.0336 | 0.0388 | – | – | 24.4 | 1 | 49.3 | 30.7 |

## 2-3. Contention and optimisation (same mixed load, one change at a time)

![policies.png](policies.png)

| scenario | wl | offered/s | success | p95 s | isolated p95 s | x isolated | TTFT p95 | TPOT p95 | vis infer p95 ms | vis queue p95 ms | img queue p95 s | img run p95 s | img yield s | SLO attain. | GPU % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mix_naive | llm | 1.66 | 1 | 11.5 | 4.16 | 2.77x | 0.246 | 0.089 | – | – | – | – | – | 1 | 100 |
| mix_naive | vision | 19.5 | 1 | 0.836 | 0.0519 | 16.1x | – | – | 56.7 | 769 | – | – | – | 0.273 | 100 |
| mix_naive | image | 0.462 | 1 | 44.3 | 9.36 | 4.73x | – | – | – | – | 41.3 | 6.11 | 0 | 0.267 | 100 |
| mix_opt1_vision_batching | llm | 1.66 | 1 | 11.2 | 4.16 | 2.68x | 0.245 | 0.0861 | – | – | – | – | – | 1 | 100 |
| mix_opt1_vision_batching | vision | 19.5 | 1 | 0.151 | 0.0519 | 2.91x | – | – | 84.6 | 63.7 | – | – | – | 1 | 100 |
| mix_opt1_vision_batching | image | 0.462 | 1 | 43.6 | 9.36 | 4.66x | – | – | – | – | 40.6 | 6.01 | 0 | 0.267 | 100 |
| mix_opt2_interactive_first | llm | 1.66 | 1 | 6.81 | 4.16 | 1.64x | 0.239 | 0.0524 | – | – | – | – | – | 1 | 78.8 |
| mix_opt2_interactive_first | vision | 19.5 | 1 | 0.106 | 0.0519 | 2.03x | – | – | 50.7 | 38.5 | – | – | – | 1 | 78.8 |
| mix_opt2_interactive_first | image | 0.462 | 1 | 59.1 | 9.36 | 6.31x | – | – | – | – | 56 | 4.39 | 0.25 | 0 | 78.8 |
| mix_opt3_image_batch2 | llm | 1.66 | 1 | 7.07 | 4.16 | 1.7x | 0.251 | 0.0541 | – | – | – | – | – | 1 | 83.8 |
| mix_opt3_image_batch2 | vision | 19.5 | 1 | 0.122 | 0.0519 | 2.34x | – | – | 61.3 | 41.5 | – | – | – | 1 | 83.8 |
| mix_opt3_image_batch2 | image | 0.462 | 1 | 52.1 | 9.36 | 5.56x | – | – | – | – | 47.9 | 5.19 | 0.252 | 0 | 83.8 |

![vision_breakdown.png](vision_breakdown.png)

![timeline](timeline_mix_naive.png)

![timeline](timeline_mix_opt1_vision_batching.png)

![timeline](timeline_mix_opt2_interactive_first.png)

![timeline](timeline_mix_opt3_image_batch2.png)

## 4. Overload: admission control

| scenario | wl | in-flight limit | offered/s | ok/s | 429s | p50 s (admitted) | p95 s (admitted) | TTFT p95 | SLO attain. (of offered) |
|---|---|---|---|---|---|---|---|---|---|
| overload_no_admission | llm | None | 5.37 | 2.17 | 0 | 17.2 | 17.8 | 6.69 | 0 |
| overload_no_admission | vision | None | 56.7 | 21.3 | 0 | 22.5 | 25 | – | 0 |
| overload_admission | llm | 26 | 5.37 | 3.14 | 40 | 7.26 | 7.45 | 0.176 | 0.574 |
| overload_admission | vision | 4 | 56.7 | 23.5 | 581 | 0.159 | 0.189 | – | 0.414 |

![overload.png](overload.png)

## 5. Configuration and model version

| gpu_mem_util | KV capacity (tokens) | TTFT p95 s | TPOT p95 s | tok/s | max running | max waiting | max KV usage | preemptions | VRAM peak GiB |
|---|---|---|---|---|---|---|---|---|---|
| 0.4 | 74896 | 22.7 | 0.0527 | 263 | 18 | 27 | 0.999 | – | 30.7 |
| 0.5 | 164768 | 13.9 | 0.108 | 102 | 39 | 17 | 1 | – | 33.1 |
| 0.6 | 254640 | 0.87 | 0.133 | 73.1 | 58 | 0 | 0.955 | – | 37.9 |

![config_gmu.png](config_gmu.png)

| scenario | offered/s | ok/s | TTFT p50 | TTFT p95 | TPOT p50 | TPOT p95 | tok/s | gpu_mem_util | KV capacity (tokens) | LLM process GiB | GPU mem peak GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cfg_llm_bf16 | 2.69 | 2.69 | 0.143 | 0.191 | 0.0566 | 0.0623 | 344 | 0.45 | 119824 | 21.6 | 30.7 |
| cfg_llm_awq | 2.69 | 2.69 | 0.164 | 0.225 | 0.0583 | 0.068 | 344 | 0.45 | 299584 | 21.6 | 30.7 |
| cfg_llm_awq_lowmem | 2.69 | 2.74 | 0.146 | 0.238 | 0.0524 | 0.06 | 351 | 0.25 | 119824 | 21.6 | 30.7 |

## 6. Fault injection

| metric | image_worker_crash | llm_outage | oom_guarded | oom_unguarded | oom_worker_guard | vram_overcommit |
|---|---|---|---|---|---|---|
| fault_at_s | 13 | 8.03 | 7 | 7 | 7 | 0 |
| detected_by | metrics_down@0.9s, lease_reaped@9.9s | circuit_open@0.9s, llm_metrics_down@0.9s | rejected_400@0.0s | oom_log@12.1s, metrics_down@13.0s, lease_reaped@23.0s, dead_lettered@44.0s | oom_log@10.3s, oom_counter@10.9s, dead_lettered@10.9s | metrics_down@0.9s, heartbeat_lost@2.9s |
| detect_s | 0.907 | 0.898 | 0.00616 | 12.1 | 10.3 | 0.913 |
| first_image_ok_after_s | 5.96 | 1.04 | 2.01 | 2.53 | 2.26 | – |
| requeued_jobs_done_after_s | 16.8 | – | – | – | – | – |
| image_submitted | 10 | 10 | 14 | 14 | 14 | 7 |
| image_ok | 10 | 10 | 10 | 10 | 10 | 0 |
| image_rejected_400 | 0 | 0 | 4 | 0 | 0 | 0 |
| image_failed_dlq | 0 | 0 | 0 | 4 | 4 | 0 |
| image_pending_at_window_end | 0 | 0 | 0 | 0 | 0 | 7 |
| image_lost | 0 | 0 | 0 | 0 | 0 | 0 |
| image_requeued | 1 | 0 | 0 | 4 | 0 | 0 |
| image_p95_s | 24.2 | 15.9 | 11.8 | 16.8 | 12 | – |
| image_worker_restarts | 1 | 0 | 0 | 3 | 0 | 5 |
| oom_events_logged | 0 | 0 | 0 | 3 | 7 | 0 |
| vision_success_rate | 1 | 1 | 1 | 1 | 1 | 1 |
| vision_p95_s | 0.162 | 0.116 | 0.122 | 0.162 | 0.122 | 0.0716 |
| dlq_at_end | 0 | 0 | 0 | 4 | 4 | 0 |
| llm_503_fast_fail | – | 10 | – | – | – | – |
| llm_errors_or_timeouts | – | 11 | – | – | – | – |
| llm_503_latency_p50_ms | – | 3.44 | – | – | – | – |
| llm_restart_took_s | – | 0.6 | – | – | – | – |
| llm_first_token_after_healthy_s | – | 2.97 | – | – | – | – |
| llm_user_visible_outage_s | – | 11 | – | – | – | – |
| image_done_after_recovery | – | – | – | – | – | 7 |
| image_backlog_drained_after_recovery_s | – | – | – | – | – | 21.7 |

![timeline](timeline_fault_image_worker_crash.png)

![timeline](timeline_fault_llm_outage.png)

![timeline](timeline_fault_oom_guarded.png)

![timeline](timeline_fault_oom_unguarded.png)

![timeline](timeline_fault_oom_worker_guard.png)

![timeline](timeline_fault_vram_overcommit.png)

## 7. Log evidence (structured JSON logs, counts per scenario window)

| scenario | gateway:circuit_opened | gateway:lease_expired | gateway:pressure_change | gateway:request_rejected | image-worker:cuda_oom | image-worker:model_loaded |
|---|---|---|---|---|---|---|
| fault_image_worker_crash |  | 1 |  |  |  | 1 |
| fault_llm_outage | 1 |  |  | 10 |  |  |
| fault_oom_guarded |  |  |  | 4 |  |  |
| fault_oom_unguarded |  | 12 |  |  | 3 | 3 |
| fault_oom_worker_guard |  |  |  |  | 7 |  |
| fault_vram_overcommit |  |  |  |  |  | 1 |
| mix_opt2_interactive_first |  |  | 4 |  |  |  |
| mix_opt3_image_batch2 |  |  | 4 |  |  |  |
| overload_admission |  |  |  | 796 |  |  |
| overload_no_admission |  |  |  | 13 |  |  |

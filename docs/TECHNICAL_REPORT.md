# Technical Report — 단일 GPU Multi-Model 추론 운영: 경합 분석과 최적화

> **작성 상태:** 방법론, 설계, 가설, 실험 설계는 확정했습니다. 〔결과〕로 표시한 부분은 A6000 실측값(`results/a6000-full/report/results.md`)으로 채울 자리입니다.
> 모든 수치는 같은 GPU, 같은 부하에서의 **상대 비교**이며 절대 성능 주장이 아닙니다.

## 목차
1. 문제 정의
2. 실험 환경
3. Workload 특성과 Architecture 요약
4. Baseline 측정
5. 운영 목표 / SLO 정의
6. 자원 경합 재현
7. Bottleneck 분석
8. 가설 수립과 검증
9. 최적화와 결과 비교
10. Trade-off 분석
11. Model Version / Configuration 변경 영향
12. 장애 대응
13. 운영 자동화
14. 한계와 개선 방향

---

## 1. 문제 정의

**상황.** 콘텐츠 제작팀이 GPU 서버 한 대(RTX A6000 48 GB 1장)에서 세 AI 서비스를 함께 운영합니다.

| 서비스 | 사용 장면 | 사용자 기대 |
|---|---|---|
| 시나리오/기획 보조 **LLM** | 작가가 대화형으로 사용 | 타이핑하듯 바로 응답이 시작돼야 함 |
| 스토리보드 **이미지 생성** | 장면 묘사로 이미지를 수십 장씩 생성 | 수십 초 안에 결과가 오면 충분 |
| 프레임 분석 **Vision** | 영상 프레임에서 객체 탐지 (특수효과 큐 지점 탐색 등) | 고빈도, 짧은 지연 |

**문제.** 세 모델은 처리 시간, 자원 요구, 트래픽 패턴이 서로 다릅니다. 한 GPU를 나눠 쓰면 다음 문제가 생깁니다.

- **VRAM 경합:** vLLM이 KV cache를 미리 잡으면 다른 모델이 올라갈 자리가 없습니다(기본값 그대로 쓰면 바로 장애).
- **SM 시간 경합:** 긴 diffusion kernel이 GPU를 점유하는 동안 LLM 토큰 생성과 detection이 기다립니다.
- **버스트:** 스토리보드 수십 장이 한꺼번에 들어오면 interactive 서비스까지 느려집니다.
- **장애 전파:** worker가 죽거나 OOM이 나면 작업이 유실되거나, 한 서비스의 장애가 다른 서비스로 번질 수 있습니다.

**목표.** 제한된 자원(GPU 1장) 안에서

1. interactive 서비스(LLM, Vision)의 SLO를 지키고,
2. 이미지 생성은 지연을 허용하되 처리량과 유실 0을 보장하며,
3. 장애를 탐지·복구하고 재발을 막는 운영 구조를 만든다.

**접근.** 측정 → 가설 → 검증 → 개선의 순서를 지켰습니다. 모든 실험은 `bench/suite.py`에 코드로 정의되어 있어 명령 한 번으로 재현됩니다.

## 2. 실험 환경

| 구분 | 내용 |
|---|---|
| GPU | NVIDIA RTX A6000 48 GB (Ampere, GA102), 단일 GPU를 세 workload가 공유 |
| Driver / CUDA | 〔결과: `environment.json`〕 |
| CPU / RAM | 〔결과〕 |
| 배포 | Docker Compose (또는 native supervisor), 서비스별 프로세스 분리 |
| LLM | vLLM 〔버전〕, Qwen2.5-7B-Instruct BF16, `gpu_memory_utilization=0.45`, `max_model_len=8192`, `max_num_seqs=64` |
| Image | diffusers 0.31, SDXL base 1.0 fp16, 768×768, 20 steps, guidance 5.0 |
| Vision | torchvision Faster R-CNN R50-FPN v2, 입력 640 px, fp16 autocast |
| 부하 | open-loop Poisson. LLM 입력 약 512 토큰, 출력 128 토큰 고정(`ignore_eos`). vision 640×480 JPEG |
| 측정 | 클라이언트 측 지연(TTFT/TPOT/e2e) + 서버 측 단계별 시간 + 1초 간격 metric 샘플 |

## 3. Workload 특성과 Architecture 요약

상세 설계는 [ARCHITECTURE.md](ARCHITECTURE.md)를 참고하세요. 핵심은 **workload 특성에 따라 처리 방식을 다르게 한 것**입니다.

| | LLM | Image generation | Vision |
|---|---|---|---|
| 병목 성격 | decode: 메모리 대역폭, prefill: 연산 | 연산(UNet), 해상도에 비례하는 메모리 | 작은 kernel 다수(launch overhead) |
| 처리 방식 | 동기 SSE + continuous batching | 비동기 Job Queue + lease | 동기 + dynamic micro-batching |
| 사용자 지표 | TTFT, TPOT | 작업 완료 시간 | p95 latency |

## 4. Baseline 측정

**방법.** workload마다 **단독으로** 부하를 단계적으로 올리며(rate sweep) 지연과 처리량을 측정했습니다.

- 각 단계 60초(이미지 90초), 앞 5초는 warm-up으로 제외했습니다.
- **용량(knee)**은 다음 두 조건을 만족하는 가장 높은 부하로 정의했습니다(`bench/stats.py::capacity`).
  - 처리량이 도착률의 90% 이상을 따라감
  - p95 지연이 저부하 대비 3배 이내
- 포화가 명확해지면(처리량 < 75% 또는 p95 > 6배) 그보다 높은 단계는 건너뛰었습니다.

〔결과: `results.md` §1 표, `baseline_llm.png`, `baseline_vision.png`, `baseline_image.png`〕

| Workload | 저부하 p95 | knee 용량 | knee에서 동시 처리 수 | GPU 사용률 | VRAM |
|---|---|---|---|---|---|
| LLM | 〔TTFT p95 / TPOT p95〕 | 〔req/s〕 | 〔〕 | 〔〕 | 〔〕 |
| Vision (batching 없음) | 〔〕 | 〔img/s〕 | 〔〕 | 〔〕 | 〔〕 |
| Image | 〔〕 | 〔jobs/s〕 | 〔〕 | 〔〕 | 〔〕 |

**관찰 포인트 (결과 해석 시 확인할 것)**

- LLM은 동시 요청이 늘어도 TPOT가 완만하게 증가하는지 확인합니다(continuous batching 효과). 어느 지점에서 TTFT가 급증하는지도 봅니다(대기열).
- Vision은 batching 없이 GPU 사용률이 낮은데도 지연이 증가하는지 확인합니다. 그렇다면 연산이 아니라 직렬 처리가 병목이라는 신호입니다.
- Image는 처리 시간이 길어 낮은 도착률에서도 대기 시간이 빠르게 늘어나는지 확인합니다(ρ = λ·S).

## 5. 운영 목표 / SLO 정의

baseline 측정값과 사용 장면을 함께 근거로 정했습니다. **SLO 달성률**은 *전체 요청 중* 목표 이내로 성공한 비율입니다(429·오류 포함, `stats.workload_summary`).

| SLI | SLO | 근거 |
|---|---|---|
| LLM TTFT p95 | ≤ 1.0 s | 대화형 UX에서 1초 이내 반응이 끊김 없는 응답으로 인식되는 통상적 기준. baseline 저부하 TTFT 〔〕 대비 여유 |
| LLM TPOT p95 | ≤ 100 ms (≥ 10 tok/s) | 사람이 읽는 속도(초당 5~10 단어)보다 빨라야 스트리밍이 끊겨 보이지 않음 |
| Vision latency p95 | ≤ 250 ms | 프레임 분석 파이프라인 단계 예산. baseline 저부하 p95 〔〕의 약 〔〕배 |
| Image job 완료 p95 | ≤ 30 s | 배치성 작업. 단독 처리 시간 〔〕초 × 대기 여유 |
| 오류율 | < 1 % | 429(의도적 거절)는 오류율에서 제외하되 SLO 달성률에는 반영 |
| 작업 유실 | 0건 | 이미지 작업은 worker 장애 시에도 유실 없음(at-least-once) |

수치는 `bench/stats.py::SLO_DEFAULT` 한 곳에서 관리하고, alert rule(`configs/prometheus/alerts.yml`)과 같은 값을 씁니다.

## 6. 자원 경합 재현

**시나리오 `mix_naive`.** 세 workload를 동시에 실행합니다.

- 부하: LLM 0.5×용량, vision 0.5×용량, image 0.6×용량에 t=30s 이미지 6장 버스트를 더함
- 정책: 기본(naive). batching 없음, 스케줄링 없음, admission 없음

GPU 기준으로 합은 1을 넘으므로 경합이 반드시 생기는 조건입니다.

〔결과: `results.md` §2-3 표의 "x isolated" 열, `timeline_mix_naive.png`〕

| Workload | 단독 p95 | 동시 실행 p95 | 악화 배수 | SLO 달성률 |
|---|---|---|---|---|
| LLM TTFT / TPOT | 〔〕 | 〔〕 | 〔〕 | 〔〕 |
| Vision | 〔〕 | 〔〕 | 〔〕 | 〔〕 |
| Image | 〔〕 | 〔〕 | 〔〕 | 〔〕 |

## 7. Bottleneck 분석

다음 metric과 log를 근거로 지연이 **어디서** 생기는지 분해했습니다.

| 질문 | 근거 데이터 |
|---|---|
| Vision 지연은 대기 때문인가, GPU 실행이 느려져서인가? | 응답의 `queue_ms` vs `infer_ms` (`vision_breakdown.png`) |
| LLM 지연은 대기열(vLLM waiting) 때문인가, decode 속도 저하 때문인가? | `vllm:num_requests_waiting`, TTFT vs TPOT 분리 |
| GPU가 실제로 포화되었는가? | `gpu_utilization_percent`, 프로세스별 `gpu_process_memory_bytes` |
| 이미지 지연은 대기인가 실행인가? | job의 `queue_wait_s` vs `infer_s`, `gw_image_oldest_queued_age_seconds` |
| 언제 무엇이 겹쳤는가? | timeline: `image_worker_busy` 구간과 interactive rolling p95의 시간 상관 |

〔결과 해석〕

## 8. 가설 수립과 검증

| ID | 가설 | 검증 방법 | 결과 | 판정 |
|---|---|---|---|---|
| H1 | 동시 실행 시 interactive 지연 증가의 주원인은 우리 서비스의 대기열이 아니라 **diffusion kernel과의 SM time-slicing**이다 | vision `infer_ms`(GPU 실행 시간)가 `queue_ms`보다 크게 늘어나는지 확인. `image_worker_busy` 구간과 p95 급등의 시간 일치 여부 확인 | 〔〕 | 〔〕 |
| H2 | 이미지 생성이 GPU를 양보하면(batch 경계 + denoising step 경계) LLM TPOT와 vision p95가 단독 실행 수준으로 돌아오고, 대가는 이미지 작업 지연이다 | `mix_opt1` vs `mix_opt2` A/B (같은 부하·seed) | 〔〕 | 〔〕 |
| H3 | 과부하에서 in-flight 상한(admission)을 두면 받아들인 요청의 지연이 SLO 안에 머문다 (거절률과 맞바꿈) | `overload_no_admission` vs `overload_admission` (용량 1.5배) | 〔〕 | 〔〕 |
| H4 | KV cache 예산(`gpu_memory_utilization`)이 동시 시퀀스 수의 상한을 정한다. 너무 작으면 대기열과 TTFT가 늘고, 너무 크면 다른 모델의 VRAM 여유가 없어진다 | `cfg_gmu_0.40/0.50/0.60`, 긴 프롬프트(3k/256) 부하. 최대 running/waiting, KV 사용률, VRAM 피크 비교 | 〔〕 | 〔〕 |
| H5 | vLLM은 `gpu_memory_utilization`만큼 VRAM을 예약하므로, 같은 설정에서 AWQ(INT4)로 바꿔도 **VRAM은 줄지 않고** 아낀 weight 메모리(약 10 GB)가 KV cache로 간다. VRAM을 실제로 비우려면 예산을 함께 낮춰야 한다 | `cfg_llm_bf16` vs `cfg_llm_awq`(0.45) vs `cfg_llm_awq_lowmem`(0.25). KV 용량(토큰), 프로세스 메모리, TTFT/TPOT 비교 | 〔〕 | 〔〕 |
| H6 | Vision은 단독에서도 직렬 처리 때문에 용량이 낮고, dynamic batching으로 용량이 크게 오른다 | `base_vision_unbatched_hi` vs `base_vision_batched_hi` (용량 1.5배 부하) | 〔〕 | 〔〕 |

## 9. 최적화와 결과 비교

같은 부하(`mix_*`, 같은 seed)에 변경을 **하나씩** 누적 적용했습니다.

| 단계 | 변경 | 기대 효과 | 〔결과〕 LLM TTFT/TPOT p95 | 〔결과〕 Vision p95 | 〔결과〕 Image p95 / 처리량 |
|---|---|---|---|---|---|
| naive | 기본 | 기준선 | | | |
| opt1 | vision dynamic batching (16장 / 4 ms) | vision 처리량 ↑, GPU 점유 횟수 ↓ | | | |
| opt2 | + interactive-first (pause/reduce/step yield, 기아 방지 20 s) | interactive p95 ↓, image 지연 ↑ | | | |
| opt3 | + image batch 최대 2 (여유 있을 때만) | image 처리량 일부 회복 | | | |

추가 적용 항목:

- **admission control:** 과부하 대응(§10).
- **OOM 방어:** 입력 해상도 제한, image worker VRAM 상한, OOM 시 batch 분할, VAE tiling(§12).

## 10. Trade-off 분석

| 결정 | 얻는 것 | 잃는 것 | 〔결과 근거〕 |
|---|---|---|---|
| interactive-first | LLM/vision SLO | 이미지 지연 증가, 버스트 시 처리량 감소 | |
| admission control | 받아들인 요청의 지연 보장 | 거절(429) 발생 → 클라이언트 재시도 필요 | |
| vision batching | 처리량 | 저부하에서 최대 `max_wait_ms`만큼 지연 추가 | |
| KV 예산 확대 | LLM 동시성, 긴 문맥 | 다른 모델의 VRAM 여유 | |
| AWQ | VRAM, 경우에 따라 decode 속도 | 품질 위험(정량 평가 미실시), prefill 성능 | |

**비용 관점.** 이 정책들로 한 GPU에서 세 서비스의 SLO를 지킨다면, workload별 GPU 3장을 쓰는 구성 대비 GPU 비용을 1/3로 줄일 수 있습니다. 반대로 SLO를 지킬 수 없는 부하 수준(〔결과〕)이 GPU를 증설할 기준선이 됩니다.

## 11. Model Version / Configuration 변경 영향

〔결과: `results.md` §5〕

| 변경 | 측정 항목 | 〔결과〕 | 운영 판단 |
|---|---|---|---|
| `gpu_memory_utilization` 0.40 → 0.50 → 0.60 | KV 용량(토큰), 최대 running/waiting, TTFT p95, VRAM 피크 | | |
| Qwen2.5-7B BF16 → AWQ (예산 0.45 유지) | KV 용량, 프로세스 메모리, TTFT/TPOT | | |
| AWQ + 예산 0.25 | 같은 부하에서 SLO 유지 여부, 확보한 VRAM | | |
| vLLM 기본값 0.90 (장애 시나리오) | 다른 workload 기동 여부 | | |

**변경 관리 원칙.** 모델이나 설정을 바꿀 때는 같은 suite의 해당 시나리오를 다시 돌려(`--only config`) 전후를 비교한 뒤 반영합니다(§13).

## 12. 장애 대응

최소 1개 요구를 넘어 장애 4종(OOM은 방어 단계별 3개 시나리오)을 재현했습니다. F4는 `--with-optional`로 실행합니다.

| 장애 | 재현 방법 | 탐지 | 분석 근거 | 복구 | 재발 방지 |
|---|---|---|---|---|---|
| **F1** 이미지 worker 강제 종료 | 부하 중 t=40s에 SIGKILL (`fault_image_worker_crash`) | heartbeat TTL 만료 → `gw_image_workers_alive=0`, alert `ImageWorkerDown` | `lease_expired` 로그, 재큐잉된 job의 `attempts`/`requeues` | restart policy로 재기동, lease 만료 job 자동 재큐잉 | lease + reaper, idempotent 결과 경로, 재시작 루프는 DLQ로 차단 |
| **F2** CUDA OOM (방어 없음) | 2048² 요청 4건을 한 batch로 투입 (`fault_oom_unguarded`) | `cuda_oom` 로그, worker 재시작(`metrics_down`), `ImageCudaOOM`, DLQ | 같은 job이 재시도될 때마다 worker를 죽이는 poison job 패턴. 그동안 정상 job도 지연 | 3회 실패 후 DLQ, 이후 정상화 | 아래 F2'/F2'' |
| **F2'** 같은 요청, 1차 방어 | 입력 검증 (`fault_oom_guarded`) | gateway 400 | | 서비스 영향 없음 | 해상도 상한(1024²) |
| **F2''** 같은 요청, 2차 방어 | 검증을 통과했다고 가정 (`fault_oom_worker_guard`) | `cuda_oom` 로그(handled) | per-process VRAM 상한(35%)으로 이웃 프로세스 메모리 보호 → OOM 시 batch 분할 → 그래도 안 되면 해당 job만 실패 | worker는 살아 있음, 다른 job 정상 | defense in depth: 검증 → VRAM 상한 → OOM catch/분할 → VAE tiling |
| **F3** LLM 서버 중단 30 s | `fault_llm_outage` | circuit open → `LLMCircuitOpen`, 503 fast-fail | 503 응답 지연(`llm_503_latency_p50_ms`), 진행 중이던 stream이 끊긴 건수 | 서버 복귀 후 half-open probe 1건 → 응답 헤더를 받는 즉시 closed (생성 완료까지 기다리지 않음). 사용자가 체감하는 중단 = 서버 재기동 + breaker cool-down(`llm_user_visible_outage_s`, `llm_first_token_after_healthy_s`) | circuit breaker, health/readiness, 다른 workload 영향 없음(격리) |
| **F4** VRAM 과할당 | 운영자가 vLLM을 기본값 `gpu_memory_utilization=0.90`으로 재배포했다고 가정 (`fault_vram_overcommit`) | image worker 기동 실패 반복(`image_worker_restarts`), heartbeat 소실, `ImageWorkerDown`, `ImageQueueBacklog` | 프로세스별 GPU 메모리(NVML), worker 로그의 OOM 메시지 | 설정 원복 → worker 복귀 → 쌓여 있던 job 처리. queue에 남은 job은 유실되지 않음(`image_lost`, `image_backlog_drained_after_recovery_s`) | 메모리 예산표(ARCHITECTURE §4.1), 기동 전 VRAM 점검(`preflight.sh`), 설정 변경 시 suite 재실행 |

〔결과: `results.md` §6 표(탐지까지 걸린 시간, worker 복귀 시간, 장애 후 첫 성공까지 시간, 유실 job 수, 재큐잉 수, DLQ 수)와 §7 로그 근거 표〕

지표 정의: `detected_by`는 장애 시점 이후 처음 관측된 신호와 그 시각입니다. 카운터는 장애 시점 값을 기준으로 증가분만 봅니다. 부하 구간이 끝날 때까지 처리되지 않은 job은 복구 후 다시 조회해 끝까지 추적하고, queue에서 사라진 경우만 `image_lost`로 셉니다.

## 13. 운영 자동화

| 항목 | 구현 | 기대 효과 |
|---|---|---|
| 배포 | Docker Compose + healthcheck + `restart: on-failure` + `init` / native supervisor | 한 명령으로 동일 환경 재현, 자동 복구 |
| 설정 | 정책은 runtime config(Redis, 1초 반영), 재시작이 필요한 값만 env | 무중단 정책 변경, 실험 자동화 |
| 검증 | 실험 suite를 코드로 정의(`bench/suite.py`), 결과·그래프 자동 생성 | 모델이나 설정 변경 전후를 같은 기준으로 비교 |
| CI | GitHub Actions: lint → unit test → compose 검증 → **CPU mock 스택에서 e2e + 장애 주입** | GPU 없이 회귀 검출(작업 유실, 스케줄링 동작) |
| 관측 | Prometheus alert 10종, Grafana 대시보드, JSON 로그 | 탐지 자동화 |

**개선 방향:** CD 단계에서는 GPU runner에서 `--suite quick`으로 성능 회귀를 점검하고, SLO를 통과할 때만 반영합니다.

## 14. 한계와 개선 방향

- **단일 노드, 단일 Redis:** HA가 없습니다. 운영에서는 Redis Sentinel이나 managed queue, gateway 다중화가 필요하고, in-flight 카운터도 공유 저장소로 옮겨야 합니다.
- **협력적 선점의 한계:** step 사이에서만 양보하므로 step 하나(〔결과〕 ms) 길이만큼의 지연은 남습니다. MPS의 SM 비율 제한이나 GPU 분리와 비교 실험이 필요합니다.
- **품질 평가 미실시:** AWQ와 해상도 정책의 품질 영향을 정량화하지 않았습니다. 다음 단계에서 LLM은 소규모 평가셋, 이미지는 CLIP score로 확인할 계획입니다.
- **부하 모델:** 합성 프롬프트와 Poisson 도착은 실제 트래픽의 시간대 패턴이나 길이 분포와 다릅니다. 운영 로그로 재보정해야 합니다.
- **측정 잡음:** 공용 서버라 다른 사용자 영향이 있을 수 있습니다. 각 시나리오를 1회만 실행했으므로 반복 측정과 신뢰구간 추가가 필요합니다.
- **Tracing:** 단계별 시간은 응답과 로그로 수집했습니다. OpenTelemetry로 확장하면 GPU kernel 수준(Nsight)과 연결해 볼 수 있습니다.
- **Autoscaling:** GPU 1장 전제라 수평 확장 정책(queue 길이 기반 worker 증설, GPU 증설 기준)은 설계만 했습니다.

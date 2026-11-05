# System Architecture

> 서로 다른 세 AI workload(LLM, Generative AI, Computer Vision)를 **GPU 1장(RTX A6000 48 GB)** 위에서 함께 서비스하는 추론 운영 환경입니다.
> 이 문서는 구성요소, 요청·데이터 흐름, Queue/Worker/Monitoring 구조와 설계 결정의 근거를 설명합니다.

![architecture](img/architecture.png)

<details><summary>Mermaid 원본 (GitHub에서 바로 렌더링)</summary>

```mermaid
flowchart LR
  C["Clients (bench.loadgen)"] -->|"/v1/llm/chat (SSE)"| GW
  C -->|"/v1/vision/detect"| GW
  C -->|"/v1/image/generate → 202"| GW
  GW["Gateway (FastAPI)"] -->|"token stream"| LLM["vLLM · Qwen2.5-7B-Instruct"]
  GW -->|HTTP| VIS["Vision worker · Faster R-CNN"]
  GW -->|enqueue| R[("Redis: queue · leases · config · throttle")]
  R -->|"claim + lease"| IMG["Image worker · SDXL 1.0"]
  IMG -->|"heartbeat · complete/fail"| R
  EXP["GPU exporter (NVML)"] --> P["Prometheus + alerts"] --> G["Grafana"]
```
</details>

---

## 1. Workload 특성과 그에 맞춘 처리 방식

설계의 출발점은 세 workload의 **특성이 서로 정반대**라는 점입니다. 같은 GPU를 쓰지만 같은 방식으로 다루면 안 됩니다.

| | LLM (chat) | Generative AI (text-to-image) | Computer Vision (detection) |
|---|---|---|---|
| 모델 | Qwen2.5-7B-Instruct (BF16, 15.2 GB) | SDXL 1.0 base (fp16, ~7 GB) | Faster R-CNN R50-FPN v2 (COCO, ~0.2 GB) |
| 요청 1건 처리 시간 | 수 초 (토큰 단위로 스트리밍) | 수 초, 20 denoising step (768², A6000 기준 예상) | 수십 ms |
| 사용자 체감 지표 | **TTFT**(첫 토큰), **TPOT**(토큰 간격) | 작업 완료 시간 (수십 초까지 허용) | end-to-end latency (p95 수백 ms 이내) |
| GPU 병목 | decode는 **memory-bandwidth bound**, prefill은 compute bound | **compute bound** (UNet), 해상도에 비례하는 activation 메모리 | 작은 kernel 다수, launch overhead 비중 큼 |
| VRAM | weights + **KV cache**(동시 시퀀스 수와 길이에 비례) | weights + activation(해상도 x batch), VAE decode에서 피크 | 작음 |
| 트래픽 형태 | 대화형, 동시 요청 다수 | 버스트성 배치 작업 (스토리보드 수십 장 등) | 고빈도 (프레임 분석) |
| **처리 방식** | 동기 + **SSE 스트리밍**, vLLM continuous batching | **비동기 Job Queue** (202 + job_id + 폴링) | 동기 + **dynamic micro-batching** |

- LLM은 사람이 화면을 보며 기다리므로 첫 토큰까지의 시간이 가장 중요하고, 응답을 스트리밍합니다.
- 이미지 생성은 수 초~수십 초 걸리는 작업이므로 HTTP 연결을 붙잡지 않고 Queue에 넣습니다. 버스트를 흡수하고 실패 시 재시도할 수 있습니다.
- Vision은 요청 하나가 GPU를 거의 채우지 못하므로, 짧게(수 ms) 모아서 한 번에 처리하는 것이 처리량에 유리합니다.

## 2. 구성요소

| 구성요소 | 역할 | 구현 |
|---|---|---|
| **Gateway** | 단일 진입점. admission control(429), 입력 검증(400), circuit breaker(503 fast-fail), request-id 기반 JSON 로그, Prometheus metric | `mmserve/gateway/app.py`, `resilience.py` |
| ├ Pressure controller | 0.25초마다 LLM/vision 부하를 보고 이미지 작업에 `run / reduce / pause` 신호 발행 (interactive-first) | `app.py::_pressure_loop` |
| └ Lease reaper | 1초마다 lease가 만료된 이미지 작업(worker 죽음)을 Queue로 되돌리고, 반복 실패 작업은 DLQ로 | `app.py::_reaper_loop`, `common/jobqueue.py` |
| **vLLM** | OpenAI 호환 LLM 서버. continuous batching, PagedAttention KV cache, 자체 metric(`vllm:*`) | 공식 이미지 `vllm/vllm-openai` |
| **Vision worker** | 요청을 asyncio queue에 모아 최대 `vision.max_batch`장, 최대 `vision.max_wait_ms`만큼 기다려 한 번에 forward | `mmserve/vision_worker/` |
| **Image worker** | Redis에서 작업을 lease와 함께 가져와 SDXL 실행. 같은 해상도 작업 batching, denoising step 사이 GPU 양보, OOM guard | `mmserve/image_worker/` |
| **Redis** | Job queue(list) + lease(zset) + DLQ, runtime config(hash), throttle 신호 | `redis:7.2` |
| **GPU exporter** | NVML로 SM 사용률, 메모리(프로세스별), 전력, 클럭, throttle reason 수집 | `mmserve/gpu_exporter/` |
| **Prometheus / Grafana** | 2초 간격 수집, alert rule 11종, 대시보드 14 패널 | `configs/prometheus`, `configs/grafana` |
| **Benchmark harness** | open-loop 부하 생성, metric 샘플링, 시나리오 자동 실행, 장애 주입, 분석·그래프 | `bench/` |
| **Supervisor** (Docker 없는 환경용) | 시작 순서·health gating·restart policy·로그·제어 API(kill/restart) | `mmserve/ops/supervisor.py` |

## 3. 요청·데이터 흐름

### 3.1 LLM (동기, 스트리밍)
```
client ─POST /v1/llm/chat─► gateway: admission(in-flight < limit?) → circuit closed?
        ◄── SSE tokens ───  └─► vLLM /v1/chat/completions (stream) ─ continuous batching
gateway: 첫 토큰 시각 = TTFT, 종료 시 in-flight 감소 + request_done 로그
```
- 벤치마크 요청은 `ignore_eos=true`로 출력 길이를 고정해(128 토큰) 실험 간 비교가 가능하게 했습니다.
- `--served-model-name llm` 별칭을 써서 모델 버전(BF16 ↔ AWQ)을 바꿔도 gateway는 수정할 필요가 없습니다.

### 3.2 Vision (동기, micro-batching)
```
client ─POST /v1/vision/detect─► gateway ─► vision worker: decode(thread) → asyncio.Queue
                                             batcher: 최대 N장 / 최대 W ms 모음 → GPU thread 1개에서 forward
◄── {detections, queue_ms, infer_ms, batch_size} ──
```
- 응답에 `queue_ms`(대기)와 `infer_ms`(GPU 실행)를 함께 돌려줘서, 지연이 "줄 서서 기다려서"인지 "GPU가 느려져서"인지 구분할 수 있습니다(H1 검증에 사용).
- GPU 호출은 전용 thread 1개로 직렬화합니다. CUDA stream 순서가 단순해지고 batch 크기가 지연을 직접 결정합니다.

### 3.3 Image generation (비동기 Job)
```
client ─POST /v1/image/generate─► gateway: 검증(해상도 상한) → queue 길이 상한? → Redis RPUSH
       ◄── 202 {job_id} ──
image worker: claim(Lua: LMOVE queue→processing + ZADD lease) → 같은 shape 작업 추가 claim(batch)
              heartbeat thread가 1초마다 lease 연장 → SDXL 실행(각 step 끝에 throttle 확인)
              → complete(결과 경로, queue_wait_s, infer_s, yield_s) / fail(retryable?)
client ─GET /v1/jobs/{id}─► 상태, 단계별 시간
```
**전달 보장: at-least-once.**

| 상황 | 처리 |
|---|---|
| worker가 작업 중 죽음 (kill -9, segfault, OOM으로 프로세스 종료) | heartbeat가 끊겨 lease 만료(기본 15초) → reaper가 Queue 맨 앞으로 되돌림 |
| 같은 작업이 계속 worker를 죽임 (poison job) | `attempts ≥ MAX_ATTEMPTS(3)`이면 `failed` + DLQ, alert 발생 |
| 재시도 가치가 없는 실패 (OOM guard가 잡은 단일 작업 OOM) | 즉시 `failed`, DLQ |
| 결과 중복 | job_id 기반 결과 경로(`<job_id>.png`)라 덮어써도 동일 → idempotent |

## 4. GPU 공유와 스케줄링

세 모델이 하나의 GPU에 올라가므로 **메모리(VRAM)**와 **연산 시간(SM)** 두 자원이 모두 경합합니다.

### 4.1 VRAM 예산 (정적 분할)
vLLM은 시작할 때 `gpu_memory_utilization × 전체 VRAM`을 미리 잡고(weights + KV cache) 나머지 프로세스와 나누지 않습니다. 기본값 0.90을 그대로 쓰면 다른 모델이 올라갈 자리가 없습니다(장애 시나리오 `fault_vram_overcommit`). 같은 카드에서는 이웃 프로세스 점유와 LLM 예산을 더해도 전체 VRAM 안에 들어가야 합니다. 2026-11-02에 예산 0.60(28.52 GiB)은 이웃 21.3 GiB와 더하면 47.53 GiB를 넘어, KV 할당 478 MiB에서 OOM이 났습니다. 같은 날 GPU 1에서는 스택 밖 `python3`가 약 17 GiB까지 커진 뒤 예산 0.45(21.39 GiB)가 들어가지 못했습니다. supervisor의 `start_refused`는 시작 직전 한 시점만 보므로, 그 시점의 여유가 예산을 넘으면 통과하고, 로딩 중 점유 증가는 재시작 상한과 `ForeignGPUProcess`가 맡습니다.

| 항목 | 예산 (A6000 48 GB) | 근거 |
|---|---|---|
| vLLM (weights 15.2 GB + KV cache) | `0.45 × 48 ≈ 21.6 GB` → KV 약 5 GB ≈ 9만 토큰 | Qwen2.5-7B KV = 2 × 28 layers × 4 KV heads × 128 × 2 B = **57 KB/token** |
| SDXL (fp16) | 7.5 GB + 768² batch 2 activation, VAE decode 피크 | 1024² 이상은 VAE tiling 또는 입력 제한 필요 |
| Detector | ~1.5 GB | |
| CUDA context × 3 + 여유 | ~5 GB | |

`cfg_gmu_*` 실험에서 이 값을 바꿔 가며 KV 용량, 대기열, TTFT의 trade-off를 측정합니다.

### 4.2 SM 시간 (동적 스케줄링: interactive-first)
GPU는 여러 프로세스의 kernel을 **time-slicing**으로 번갈아 실행합니다. SDXL UNet kernel이 길게 GPU를 점유하면, 그 사이 LLM decode와 vision kernel이 기다리게 되어 interactive 지연이 늘어납니다.

- A6000은 MIG를 지원하지 않습니다. MPS는 host daemon과 root 권한이 필요해 공용 연구실 서버에서 쓰기 어렵습니다.
- 그래서 **애플리케이션 수준의 협력적 선점(cooperative preemption)**을 구현했습니다.

| 단계 | 동작 |
|---|---|
| ① 감지 (gateway, 0.25초 주기) | LLM in-flight / vLLM waiting / vision queue를 보고 `0 run · 1 reduce · 2 pause` 결정 |
| ② batch 경계 (image worker) | `pause`면 새 작업을 시작하지 않음. `reduce`면 batch를 1로 줄임 |
| ③ step 경계 (image worker) | diffusers `callback_on_step_end`에서 `pause`면 다음 step 전에 GPU를 양보 (step당 최대 0.3초 → 압박이 계속돼도 이미지 GPU 점유율 약 1/3 유지) |
| ④ 기아 방지 | 대기 시간이 `image.max_defer_s`(20초)를 넘은 작업은 신호와 무관하게 실행. 신호가 3초 이상 갱신되지 않으면(controller 죽음) `run`으로 간주(fail-open) |

trade-off(interactive SLO ↑, 이미지 처리량·지연 ↓)는 `mix_opt2_interactive_first` 실험으로 정량화합니다.

## 5. Observability

| 신호 | 수단 | 예 |
|---|---|---|
| Metric | Prometheus (2초), 실험 시에는 harness가 직접 1초 샘플링(`metrics.csv`) | `gw_llm_ttft_seconds`, `vllm:num_requests_waiting`, `vllm:gpu_cache_usage_perc`, `vision_queue_wait_seconds`, `vision_batch_size`, `image_yield_seconds_total`, `gw_image_oldest_queued_age_seconds`, `gpu_process_memory_bytes` |
| Log | 모든 서비스가 JSON Lines로 기록(`ts, service, level, event, request_id/job_id`) | `request_done`, `job_enqueued`, `batch_done`, `pressure_change`, `lease_expired`, `cuda_oom`, `circuit_opened` |
| Trace (경량) | request_id를 gateway→backend 헤더로 전달, 응답에 단계별 시간 포함 | vision `queue_ms/infer_ms`, image `queue_wait_s/infer_s/yield_s` |
| Alert | `configs/prometheus/alerts.yml` | ImageWorkerDown, ImageDeadLetters, LLMCircuitOpen, LLMTTFTSLOBurn, GPUMemoryNearlyFull, ForeignGPUProcess 등 11종 |

OpenTelemetry tracing은 붙이지 않았습니다. 서비스가 3단계(client → gateway → backend)로 얕아서 응답에 담는 단계별 시간과 request_id 로그로 병목을 충분히 분해할 수 있다고 판단했습니다(한계와 개선 방향은 Technical Report에 정리).

## 6. 런타임 설정 (재시작 없이 정책 변경)

정책 값은 Redis hash에 두고 모든 서비스가 1초마다 읽습니다(`mmserve/common/runtime_config.py`, `GET/POST /admin/config`).
GPU 모델은 다시 올리는 데 30~90초가 걸리기 때문에, batching·스케줄링·admission 같은 정책은 1초 안에 바꿀 수 있게 하고 재시작이 꼭 필요한 값(vLLM 메모리 예산, 모델 버전)만 환경 변수로 분리했습니다.

| key | 기본 | 의미 |
|---|---|---|
| `vision.max_batch` / `vision.max_wait_ms` | 1 / 0 | dynamic batching |
| `image.max_batch` | 1 | diffusion batch |
| `policy.interactive_first` | 0 | 4.2의 스케줄링 on/off |
| `gw.llm_max_inflight` / `gw.vision_max_inflight` / `gw.image_max_queue` | 0(무제한) | admission control |
| `gw.max_image_pixels`, `image.mem_fraction`, `image.oom_guard`, `image.vae_tiling` | 0 | OOM 방어 (입력 상한, VRAM 상한, batch 분할, tiled VAE) |

전체 목록은 `GET /admin/config`에서 확인할 수 있습니다.

## 7. 배포

| 모드 | 용도 | 명령 |
|---|---|---|
| Docker Compose (GPU) | 기본. 서비스별 컨테이너, `restart: on-failure`, healthcheck, `init: true`(PID 1 = tini) | `make up` |
| Native supervisor (GPU) | Docker/NVIDIA Container Toolkit 권한이 없는 공용 서버 | `make native-up` |
| Mock (CPU) | GPU 없이 전체 파이프라인 검증, CI | `make mock-up` / `docker-compose.mock.yml` |

Kubernetes/k3s는 쓰지 않았습니다. GPU 1장, 노드 1대 환경에서는 scheduler·device plugin·GPU sharing 설정이 늘어나는 대신 얻는 것이 적고, 이 과제의 핵심인 **한 GPU 안에서의 경합 분석**은 Compose로 충분히 재현됩니다. 다만 health/readiness probe, restart policy, 설정의 환경 변수 분리, 이미지 분리는 Kubernetes로 옮기기 쉬운 형태로 맞춰 두었습니다.

## 8. 주요 설계 결정

| 결정 | 대안 | 선택 이유 | 감수한 것 |
|---|---|---|---|
| LLM serving에 vLLM | HF transformers 직접, TGI, TensorRT-LLM | continuous batching + PagedAttention, OpenAI 호환 API, Prometheus metric 기본 제공 | VRAM 선점 → 명시적 예산 관리 필요 |
| 이미지 생성은 비동기 Job | 동기 HTTP | 수 초짜리 작업이 연결을 오래 붙잡고, 버스트를 흡수할 곳이 없음 | 폴링 지연, Redis 의존 |
| Redis list + Lua + lease로 Queue 직접 구현 | Celery, RabbitMQ, Kafka | 구성요소 최소화, 전달 보장(at-least-once)과 장애 시 동작을 코드로 명확히 보여주고 실험할 수 있음 | Redis 단일 인스턴스(HA 없음), 기능은 직접 구현한 만큼만 |
| Vision dynamic batching 직접 구현 | NVIDIA Triton | 코드 100줄 내외, 정책을 실시간으로 바꿔 실험 가능 | Triton의 multi-instance, CUDA graph 등 고급 기능 없음 |
| 애플리케이션 수준 GPU 양보 | MPS, MIG, CUDA stream priority | A6000은 MIG 미지원, MPS는 root/daemon 필요, stream priority는 프로세스 간 적용 불가 | worker가 협조해야 동작(cooperative), step 단위 지연 |
| Open-loop(Poisson) 부하 생성 | closed-loop(N명 동시 사용자) | 실제 트래픽은 서버가 느려져도 줄지 않음. closed-loop는 큐 폭증을 숨김(coordinated omission) | 과부하 시 요청이 계속 쌓임 → admission control로 대응 |
| Gateway 단일 프로세스(asyncio) | 다중 worker | 실험 부하에서 CPU 병목이 아님. in-flight 카운터를 프로세스 메모리에 둘 수 있음 | 수평 확장 시 카운터를 Redis로 옮겨야 함 |

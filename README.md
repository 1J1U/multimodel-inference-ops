# Multi-Model AI Inference Ops on a Single GPU

**LLM chat + text-to-image generation + object detection**을 GPU 1장(NVIDIA RTX A6000 48 GB)에서 함께 서비스하는 추론 운영 환경입니다.
부하·자원 경합을 재현하고 metric과 log로 병목을 찾고, 가설을 검증해 최적화하고, 장애를 주입해 탐지·복구까지 측정합니다. 이 전 과정을 **명령 한 번으로 재현**할 수 있게 구성했습니다.

> CJ 4DPLEX AI Platform 개발 사전과제 — *Multi-Model AI 추론 운영 인프라 구축 및 최적화*

| 문서 | 내용 |
|---|---|
| [과제 정리](docs/OVERVIEW.md) | 개요, 목적, 목표, 방법, 결과, 달성 여부 |
| [Executive Summary](docs/EXECUTIVE_SUMMARY.md) | 1~2쪽 요약 (비기술 이해관계자용) |
| [Technical Report](docs/TECHNICAL_REPORT.md) | 문제 정의 → baseline → SLO → 경합 → 병목 분석 → 가설 검증 → 최적화 → trade-off → 장애 대응 → 한계 |
| [System Architecture](docs/ARCHITECTURE.md) | 구성요소, 요청·데이터 흐름, Queue/Worker/Monitoring 구조, 설계 결정 |
| [Runbook](docs/RUNBOOK.md) | 설치·실행·실험 재현·문제 해결 |
| [사용 내역 및 구현 범위](docs/USAGE_AND_SCOPE.md) | 모델·OSS·License, 외부 API, AI 도구 사용 범위, 직접 구현한 부분 |
| [실험 결과 원본](results/) | A6000 실행 결과(표·그래프·raw CSV) |

![architecture](docs/img/architecture.png)

## 구성 한눈에 보기

| Workload | 모델 | 처리 방식 | 핵심 지표 |
|---|---|---|---|
| LLM | Qwen2.5-7B-Instruct (vLLM) | 동기 · SSE 스트리밍 · continuous batching | TTFT, TPOT |
| Generative AI | Stable Diffusion XL 1.0 (diffusers) | **비동기 Job Queue** (Redis, lease 기반 at-least-once) | 작업 완료 시간, 처리량 |
| Computer Vision | Faster R-CNN R50-FPN v2 (torchvision) | 동기 · **dynamic micro-batching** | p95 latency |

운영 기능은 다음과 같습니다.

- **Gateway:** admission control(429), 입력 검증, circuit breaker(503), request-id JSON 로그
- **interactive-first GPU 스케줄링:** LLM이나 vision이 바쁠 때 이미지 생성이 denoising step 사이에서 GPU를 양보
- **Job queue 장애 대응:** lease와 reaper로 작업 유실을 막고, poison job은 DLQ로 보냄
- **OOM guard:** OOM이 나면 batch를 나눠 재시도
- **모니터링:** Prometheus 지표 수집과 alert 11종, Grafana 대시보드, NVML GPU exporter
- **설정 변경:** 정책은 재시작 없이 바꿀 수 있는 runtime config로 관리

## Quick start

```bash
# 0) 점검 + 모델 다운로드 (docs/RUNBOOK.md)
bash scripts/preflight.sh && bash scripts/download_models.sh

# 1) GPU 스택 기동 (Docker Compose)          # Docker 권한이 없으면: make native-up
cp .env.example .env && make up

# 2) 요청 보내기
curl -sN localhost:8080/v1/llm/chat -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'

# 3) 전체 실험 (약 1.5~2시간) → runs/<dir>/report/results.md + 그래프
make bench OUT=runs/a6000-full ARGS=--with-optional
```

GPU가 없어도 CPU mock 스택으로 전체 파이프라인(부하 → 경합 → 최적화 → 장애 주입 → 분석)을 돌려볼 수 있습니다. CI에서도 같은 방식으로 실행합니다. 단위 테스트는 `make test`입니다.
```bash
pip install -r requirements-dev.txt && make mock-up && make mock-bench
```

A6000 숫자(`results/a6000-full/`)는 Docker 없이 native supervisor(`make native-up`)로 측정했습니다.

## API

| Method | Path | 설명 |
|---|---|---|
| POST | `/v1/llm/chat` | `{messages, max_tokens, temperature, stream}` → SSE 토큰 스트림 |
| POST | `/v1/vision/detect` | `{image_b64}` → `{detections, queue_ms, infer_ms, batch_size}` |
| POST | `/v1/image/generate` | `{prompt, width, height, steps, seed}` → `202 {job_id}` |
| GET | `/v1/jobs/{id}` | 상태, `queue_wait_s`, `infer_s`, `yield_s`, `attempts` |
| GET/POST | `/admin/config` | runtime 정책 조회·변경 (batching, 스케줄링, admission, guard) |
| GET | `/admin/state` | queue 깊이, in-flight, circuit 상태, pressure |
| GET | `/healthz`, `/readyz`, `/metrics` | liveness, readiness(모든 backend), Prometheus |

## Repository 구조

```
mmserve/                 서비스 코드
  gateway/               API gateway, admission, circuit breaker, pressure controller, lease reaper
  image_worker/          SDXL worker (batching, step-level yield, OOM guard)
  vision_worker/         detector worker (dynamic micro-batching)
  gpu_exporter/          NVML → Prometheus
  llm_mock/              vLLM 호환 mock (CPU 검증용)
  common/                Redis job queue(Lua), runtime config, JSON logging, mock GPU 모델
  ops/supervisor.py      Docker 없이 쓰는 process supervisor (restart policy + 제어 API)
bench/                   실험 harness: loadgen(open-loop), sampler, suite, runner, analyze
configs/                 Prometheus/alert rules, Grafana dashboard, native stack 정의
docker/, docker-compose*.yml
docs/                    보고서와 설계 문서
results/                 제출용 실험 결과 (A6000, CPU mock)
tests/                   unit tests (job queue, circuit breaker, config, stats)
```

## 재현성

- 모든 요청 데이터는 seed로 고정해 로컬에서 생성합니다. 외부 데이터셋은 쓰지 않습니다.
- 부하는 baseline에서 측정한 용량의 배수로 정합니다. 그래서 다른 GPU에서도 같은 상대 부하로 비교할 수 있습니다.
- `environment.json`에 GPU, driver, git commit, 시간을 자동 기록합니다. 모델 버전과 License는 [USAGE_AND_SCOPE](docs/USAGE_AND_SCOPE.md)에 정리했습니다.

## License

코드는 MIT입니다. 사용한 모델과 OSS의 License는 [docs/USAGE_AND_SCOPE.md](docs/USAGE_AND_SCOPE.md)를 참고하세요.

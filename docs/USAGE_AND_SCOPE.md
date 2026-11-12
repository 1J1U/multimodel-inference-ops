# 사용 내역 및 구현 범위

## 1. AI 모델

| 용도 | 모델 | Version / 형식 | 출처 | License |
|---|---|---|---|---|
| LLM | Qwen2.5-7B-Instruct | BF16, HF revision은 `results/*/environment.json` 참고 | https://huggingface.co/Qwen/Qwen2.5-7B-Instruct | Apache-2.0 |
| LLM (버전 비교 실험) | Qwen2.5-7B-Instruct-AWQ | INT4 AWQ (vLLM `awq_marlin` kernel) | https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ | Apache-2.0 |
| Generative AI | Stable Diffusion XL base 1.0 | fp16 variant | https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0 | CreativeML Open RAIL++-M |
| Computer Vision | Faster R-CNN ResNet-50 FPN v2 | torchvision `FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1` | https://pytorch.org/vision/stable/models/faster_rcnn.html | torchvision BSD-3-Clause (COCO 학습 가중치) |

- 모든 모델은 공개 가중치이며 gated 모델은 없습니다. 상업 서비스가 아닌 평가용 비상업 실험으로 사용했습니다.
- SDXL의 OpenRAIL++-M 사용 제한 조항(유해 콘텐츠 생성 금지 등)을 준수합니다. 벤치마크 프롬프트는 `bench/data.py`에 고정된 8개의 일반적인 영화 장면 묘사입니다.

## 2. 데이터

| 데이터 | 생성 방법 | 비고 |
|---|---|---|
| LLM 프롬프트 | `bench/data.py`가 고정 단어 목록으로 길이를 맞춰 생성 (seed 고정) | 외부 데이터셋 없음, 개인정보 없음 |
| Vision 입력 이미지 | 무작위 도형을 그린 640×480 JPEG 32장 (seed 고정) | 실제 이미지를 쓰려면 `image_dir` 옵션 |
| 이미지 생성 프롬프트 | 영화 장면 묘사 8개 | |

## 3. Open Source Software

| 분류 | 이름 | 용도 | License |
|---|---|---|---|
| Serving | vLLM (`vllm/vllm-openai` 이미지) | LLM 서버 | Apache-2.0 |
| DL | PyTorch, torchvision | 모델 실행 | BSD-3-Clause |
| DL | diffusers, transformers, accelerate, safetensors | SDXL 파이프라인 | Apache-2.0 |
| Web | FastAPI, Uvicorn, httpx | gateway, worker API, 부하 생성기 | MIT, BSD-3-Clause, BSD-3-Clause |
| Queue | Redis 7.2, redis-py | job queue, 설정, 신호 | BSD-3-Clause (7.2), MIT |
| Monitoring | Prometheus, prometheus-client | metric 수집 | Apache-2.0 |
| Monitoring | Grafana | 대시보드 | AGPL-3.0 (수정·재배포하지 않고 공식 이미지를 그대로 실행) |
| Monitoring | nvidia-ml-py (NVML) | GPU exporter | BSD-3-Clause |
| Analysis | numpy, pandas, matplotlib | 통계, 그래프 | BSD-3-Clause, BSD-3-Clause, Matplotlib License |
| Misc | Pillow, PyYAML | 이미지 처리, 설정 | MIT-CMU, MIT |
| Dev | pytest, ruff, GitHub Actions, Mermaid CLI | 테스트, lint, CI, 다이어그램 | MIT |
| Container | Docker, Docker Compose, NVIDIA Container Toolkit | 배포 | Apache-2.0 |

## 4. 외부 API

**사용하지 않았습니다.** 모든 추론은 로컬 GPU에서 실행합니다. Hugging Face Hub는 모델 가중치를 내려받을 때만 사용했고 API key는 필요하지 않습니다. repo에는 API key나 개인정보를 넣지 않았습니다(`.env`는 `.gitignore` 처리).

## 5. AI 도구 사용 여부 및 활용 범위

> 과제 안내에 따라 AI 도구 사용 범위와 지원자가 직접 수행한 부분을 구분해 기재합니다.

| 도구 | 활용 범위 |
|---|---|
| Anthropic Claude (AI coding assistant) | 지원자가 정한 요구사항과 설계 방향에 따라 서비스 코드, 실험 harness, 설정 파일, 테스트, 문서의 **초안 작성**. 코드 리뷰, 오류 원인 분석 보조, 실험 결과 표와 그래프 생성 코드 작성 |
| Cursor (AI coding agent) | 지원자의 지시에 따라 서버에서 측정 실행 보조(스택 기동·종료, suite 실행), 로그와 결과 정리, supervisor 재시작 상한·기동 전 VRAM 검사·ForeignGPUProcess alert 코드와 테스트 작성, 문서 수정 초안. 커밋의 `Co-authored-by: Cursor` 표기가 이 사용에 해당합니다 |

## 6. 이 저장소에서 구현한 범위

위 5절의 AI 도구가 초안을 썼습니다. 아래는 그 초안이 들어 있는 구현 범위입니다. 모델 가중치, vLLM, PyTorch, Redis, Prometheus, Grafana는 외부 구성요소이고 이 저장소의 코드가 아닙니다.

| 영역 | 이 저장소의 코드 |
|---|---|
| Gateway | admission(429), 입력 검증, circuit breaker, pressure loop, lease reaper. `mmserve/gateway/` |
| 이미지 작업 | Redis + Lua 작업 큐, step 단위 GPU 양보, OOM 시 batch 분할. `mmserve/common/jobqueue.py`, `mmserve/image_worker/` |
| 영상 분석 | 동적 micro-batch. `mmserve/vision_worker/` |
| 실험 | open-loop 부하, SLO, 용량(knee), 시나리오 suite, 표·그래프 생성. `bench/` |
| 기동 | Docker Compose와, Docker 없이 쓰는 process supervisor. `docker-compose.yml`, `mmserve/ops/supervisor.py` |
| 관측 | Prometheus alert, Grafana dashboard, NVML exporter. `configs/` |
| 2026-11-02 실행에서 고친 것 | `mmserve/vision_worker/backends.py`: torchvision 0.20에서 `detection.get_model_weights`가 빠져 비전 worker가 죽어서, `torchvision.models.get_model_weights`로 바꿈. Redis는 conda 기본 5.0.3이 `HELLO`와 `LMOVE`를 못 해 헬스체크가 600초 동안 실패해서, 실행 스크립트에서 `redis-server` 7.2.8로 고정 |
| 2026-11-02 측정 | baseline, 혼합 부하 4단계, overload 2개, `gpu_memory_utilization` 0.40/0.50, BF16 기준점. 0.60은 예산 과할당으로 기동 OOM 28회. AWQ는 스택 밖 프로세스가 약 17 GiB를 잡아 기동 OOM 26회. 그날의 비교 숫자는 없음. 이미지 장애 4종의 A6000 숫자는 11월 5일. LLM 중단과 예산 0.90 주입은 CPU mock `results/mock-final` |
| 2026-11-05 측정 | GPU 2에서 `fault_image_worker_crash`, `fault_oom_unguarded`, `fault_oom_guarded`, `fault_oom_worker_guard`. 유실 0. vLLM은 재시작하지 않음. 같은 날 NVML GPU 0에서 `cfg_llm_bf16`, `cfg_llm_awq`, `cfg_llm_awq_lowmem`과 혼합 4단계 3회. `results/awq-2026-11-05`, `results/mix-repeats-2026-11-05`. `fault_llm_outage`와 인위적 `fault_vram_overcommit`은 아직 없음 |
| 2026-11-05 supervisor | 기동 중 OOM처럼 health를 통과하지 못한 종료는 backoff를 1초로 되돌리지 않음. 재시작은 8회에서 `restart_gave_up`. vLLM `start()` 전에 `nvidia-smi` 여유와 `gpu_memory_utilization × 총량`을 비교하고, 부족하면 띄우지 않고 `start_refused`. 이 검사는 시작 직전 한 시점만 봅니다. `mmserve/ops/supervisor.py`. `ForeignGPUProcess` alert는 `configs/prometheus/alerts.yml` |

## 7. 지원자가 직접 한 일

5절의 AI 도구가 초안과 이어진 수정을 작성했습니다. 아래는 로그와 측정 범위를 보고 지원자가 판단해 반영한 항목입니다.

| 항목 | 내용 |
|---|---|
| 외부 프로세스 추적 | `llm.log`의 기동 OOM을 두 건으로 구분. 0.60(28회)은 예산이 이웃 점유와 더하면 카드보다 큼. AWQ(26회)는 스택 밖 pid 1911417(`python3`)의 GPU 점유. 11월 2일 시점의 H5는 환경 문제로 미검증. 11월 5일 재측정은 보고서 §11 |
| suite 순서 | vLLM을 재시작하지 않는 장애 4종을 config 재시작보다 앞에 둠. `bench/suite.py` |
| 재시작 상한 | health를 통과하기 전에는 backoff를 1초로 되돌리지 않음. 8회에서 `restart_gave_up` |
| 기동 전 VRAM 검사 | `start()` 직전 여유와 예산을 비교해 `start_refused`. 0.60은 첫 시도 전에 걸림. AWQ는 요청 시점 점유가 기록에 없어, 늦어도 두 번째 시도 전에 걸림. 로딩 중 점유 증가는 재시작 상한과 `ForeignGPUProcess`가 맡음 |

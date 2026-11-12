# 사용 내역 및 구현 범위

## 1. AI 모델

| 용도 | 모델 | Version / 형식 | 출처 | License |
|---|---|---|---|---|
| LLM | Qwen2.5-7B-Instruct | BF16, HF revision은 `results/*/environment.json` 참고 | https://huggingface.co/Qwen/Qwen2.5-7B-Instruct | Apache-2.0 |
| LLM (버전 비교 실험) | Qwen2.5-7B-Instruct-AWQ | INT4 AWQ (vLLM `awq_marlin` kernel) | https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ | Apache-2.0 |
| Generative AI | Stable Diffusion XL base 1.0 | fp16 variant | https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0 | CreativeML Open RAIL++-M |
| Computer Vision | Faster R-CNN ResNet-50 FPN v2 | torchvision `FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1` | https://pytorch.org/vision/stable/models/faster_rcnn.html | torchvision BSD-3-Clause (COCO 학습 가중치) |

모두 공개 가중치이고 gated 모델은 없습니다. 평가용 비상업 실험에만 사용했습니다. SDXL은 OpenRAIL++-M의 사용 제한 조항을 따르며, 벤치마크 프롬프트는 `bench/data.py`에 고정한 영화 장면 묘사 8개입니다.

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
| Dev | pytest, ruff, GitHub Actions | 테스트, lint, CI | MIT |
| Container | Docker, Docker Compose, NVIDIA Container Toolkit | 배포 | Apache-2.0 |

## 4. 외부 API

사용하지 않았습니다. 모든 추론은 로컬 GPU에서 실행했습니다. Hugging Face Hub는 모델 가중치를 내려받는 데만 썼고 API key가 필요 없습니다. 저장소에는 API key나 개인정보가 없습니다(`.env`는 `.gitignore`에 포함).

## 5. AI 도구 사용 범위

| 도구 | 사용 범위 |
|---|---|
| Anthropic Claude (AI coding assistant) | 지원자가 정한 요구사항과 설계 방향에 따라 서비스 코드, 실험 harness, 설정 파일, 테스트, 문서의 초안 작성. 코드 리뷰, 오류 원인 분석 보조, 결과 표와 그래프 생성 코드 작성 |
| Cursor (AI coding agent) | 지원자의 지시에 따라 서버에서 측정 실행 보조(스택 기동과 종료, suite 실행), 로그와 결과 정리, supervisor 재시작 상한, 기동 전 VRAM 검사, `ForeignGPUProcess` alert의 코드와 테스트 작성, 문서 수정 초안. 커밋의 `Co-authored-by: Cursor` 표기가 여기에 해당 |

## 6. 저장소의 구현 범위

코드와 문서의 초안은 5절의 AI 도구로 작성했습니다. 모델 가중치, vLLM, PyTorch, Redis, Prometheus, Grafana는 외부 구성요소입니다.

| 영역 | 내용 | 위치 |
|---|---|---|
| Gateway | admission(429), 입력 검증, circuit breaker, pressure loop, lease reaper | `mmserve/gateway/` |
| 이미지 작업 | Redis + Lua 작업 큐, step 단위 GPU 양보, OOM 시 batch 분할 | `mmserve/common/jobqueue.py`, `mmserve/image_worker/` |
| 영상 분석 | dynamic micro-batching | `mmserve/vision_worker/` |
| 실험 | open-loop 부하, SLO, 용량(knee) 계산, 시나리오 suite, 표와 그래프 생성 | `bench/` |
| 기동 | Docker Compose, Docker 없이 쓰는 process supervisor | `docker-compose.yml`, `mmserve/ops/supervisor.py` |
| 관측 | Prometheus alert, Grafana dashboard, NVML exporter | `configs/`, `mmserve/gpu_exporter/` |

실행 과정에서 고친 것과 측정 이력입니다.

| 시점 | 내용 |
|---|---|
| 2026-11-02 수정 | torchvision 0.20에서 `detection.get_model_weights`가 없어 vision worker가 죽는 문제를 `torchvision.models.get_model_weights`로 수정(`mmserve/vision_worker/backends.py`). conda 기본 Redis 5.0.3이 `HELLO`와 `LMOVE`를 지원하지 않아 헬스체크가 실패해 `redis-server` 7.2.8로 고정 |
| 2026-11-02 측정 | baseline, 혼합 부하 4단계, 과부하 2개, `gpu_memory_utilization` 0.40/0.50, BF16 기준점. 예산 0.60과 AWQ 재시작은 기동 OOM(Technical Report §12.3) |
| 2026-11-05 측정 | GPU 2에서 장애 4종(`fault_image_worker_crash`, `fault_oom_unguarded`, `fault_oom_guarded`, `fault_oom_worker_guard`). GPU 0에서 `cfg_llm_bf16`, `cfg_llm_awq`, `cfg_llm_awq_lowmem`과 혼합 부하 4단계 3회 |
| 2026-11-05 수정 | supervisor에 재시작 상한(8회, `restart_gave_up`)과 기동 전 VRAM 검사(`start_refused`) 추가. `ForeignGPUProcess` alert 추가. `CUDA_DEVICE_ORDER=PCI_BUS_ID` 고정 |

## 7. 지원자가 직접 한 일

AI 도구가 작성한 초안 위에서, 로그와 측정 결과를 보고 지원자가 판단해 반영한 항목입니다.

| 항목 | 내용 |
|---|---|
| 기동 실패 원인 추적 | 11월 2일 vLLM 기동 OOM을 `llm.log`와 NVML 기록으로 두 건으로 구분. 예산 0.60(28회)은 이웃 점유와 합쳐 카드 용량을 넘은 설정 문제, AWQ 재시작(26회)은 스택 밖 프로세스(pid 1911417, `python3`)가 GPU를 점유한 환경 문제로 판단. AWQ 비교는 11월 5일에 다시 측정(Technical Report §11, §12.3) |
| 실험 순서 조정 | vLLM을 재시작하지 않는 장애 4종을 설정 변경 시나리오보다 먼저 실행하도록 변경(`bench/suite.py`) |
| 재시작 상한 | health를 통과하기 전에는 backoff를 초기화하지 않고, 8회에서 `restart_gave_up`으로 멈추도록 결정 |
| 기동 전 VRAM 검사 | vLLM `start()` 직전에 여유 VRAM과 예산을 비교해 부족하면 `start_refused`로 거절하도록 결정. 로딩 중에 늘어나는 점유는 재시작 상한과 `ForeignGPUProcess` alert로 보완 |

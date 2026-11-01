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

## 6. 지원자가 직접 수행한 부분

<!-- TODO(지원자): 실제로 직접 한 일에 맞게 이 표를 확인·수정하세요. 면접에서 근거를 들어 설명할 수 있는 항목만 남기세요. -->

| 영역 | 직접 수행한 내용 |
|---|---|
| 문제 정의와 설계 결정 | workload 조합 선택(LLM + GenAI + CV, 콘텐츠 제작 시나리오), GPU 1장 공유 구조, 비동기 Job과 동기 처리의 구분, interactive-first 정책 채택 |
| 실험 환경 | 연구실 A6000 서버 구성(driver/컨테이너 점검, 모델 다운로드), 스택 기동과 디버깅 |
| 실험 수행 | 전체 실험 suite를 A6000에서 실행하고, 결과를 검토해 필요한 시나리오를 재실행 |
| 분석과 결론 | 측정 결과 해석, 가설 채택과 기각 판단, trade-off 정리, 보고서 최종 검토 및 수정 |
| 코드 검증과 수정 | TODO: 직접 수정한 파일과 내용 (예: 실서버에서 발견한 문제 수정, 파라미터 조정) |
| 연구 경험 활용 | KV cache 메모리 모델(토큰당 57 KB), vLLM 메모리 예산 설정과 해석 (KV cache 압축 연구 경험 기반) |

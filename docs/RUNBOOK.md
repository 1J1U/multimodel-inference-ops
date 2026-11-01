# Runbook: A6000 서버에서 실험 재현하기

이 문서만 따라 하면 설치부터 결과 수집까지 끝나도록 작성했습니다. 모든 명령은 repo 루트에서 실행합니다.

## 0. 요구사항

| 항목 | 최소 | 사용한 환경 |
|---|---|---|
| GPU | VRAM 40 GB 이상 1장 (세 모델 동시 적재) | NVIDIA RTX A6000 48 GB |
| NVIDIA driver | 530+ (CUDA 12.1). vLLM 이미지 태그는 아래 표 참고 | `scripts/preflight.sh` 출력으로 기록 |
| 디스크 | 40 GB (모델 28 GB + Docker 이미지) | |
| RAM | 32 GB 권장 | |
| Docker | Docker 24+, Compose v2, NVIDIA Container Toolkit | 없으면 Native 모드 |
| Python (harness) | 3.10+ | |

## 1. 사전 점검

```bash
git clone <this repo> && cd multimodel-inference-ops
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements-dev.txt   # harness
bash scripts/preflight.sh          # driver/GPU 사용 현황/docker GPU 접근/디스크/포트 점검
```

- **공용 GPU 주의:** 다른 사람이 같은 GPU를 쓰고 있으면 측정값이 흔들립니다. 비어 있는 GPU 번호를 `GPU_ID`로 고르고, 실험 직전 `nvidia-smi` 출력을 남겨 두세요(runner가 `environment.json`에 자동 기록합니다).
- **driver ↔ vLLM 이미지 매칭**

| `nvidia-smi` driver | `.env`의 `VLLM_IMAGE` |
|---|---|
| ≥ 550 | `vllm/vllm-openai:v0.6.6.post1` (기본값, CUDA 12.4) |
| 530 ~ 549 | `vllm/vllm-openai:v0.6.3.post1` (CUDA 12.1) |
| 525 ~ 549에서 위 이미지가 `unsatisfied condition: cuda>=12.x`로 거부될 때 | `.env`에 `NVIDIA_DISABLE_REQUIRE=1` (CUDA minor-version compatibility로 실행) |

## 2. 모델 다운로드 (약 28 GB, 한 번만)

```bash
bash scripts/download_models.sh     # Qwen2.5-7B-Instruct, -AWQ, SDXL base fp16, torchvision detector
```

다 받은 뒤에는 `.env`에서 `HF_HUB_OFFLINE=1`로 바꿔 시작할 때 네트워크를 타지 않게 합니다.

## 3. 스택 기동

### 3-A. Docker (권장)
```bash
cp .env.example .env     # GPU_ID, VLLM_IMAGE, HF_CACHE 확인
make up                  # 첫 빌드 10~20분(이미지 pull), 이후 모델 로드 1~3분
make ps
```

### 3-B. Native (Docker 권한이 없을 때)
```bash
conda create -n mmserve python=3.11 -y && conda activate mmserve
conda install -c conda-forge redis -y          # redis-server
pip install "vllm==0.6.6.post1"                 # driver ≥ 550. torch 2.5.1 + torchvision 같이 설치됨
# driver 530~549라면 대신: pip install "vllm==0.6.3.post1"   (torch 2.4.0, CUDA 12.1)
pip install -r requirements-gpu.txt             # torch는 vLLM이 설치한 버전을 그대로 사용
GPU_ID=0 make native-up                         # configs/stack.gpu.yaml 순서대로 기동, 로그는 run/logs/
```

### 동작 확인
```bash
curl -s localhost:8080/readyz | python -m json.tool
curl -sN localhost:8080/v1/llm/chat -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"영화관 4DX를 한 문장으로 소개해줘"}],"max_tokens":64}'
curl -s localhost:8080/v1/image/generate -H 'content-type: application/json' \
  -d '{"prompt":"storyboard frame, rainy neon street at night","width":768,"height":768,"steps":20}'
curl -s localhost:8080/v1/jobs/<job_id>          # status=done 이면 data/outputs/<job_id>.png
```

**대시보드:** 로컬 PC에서 SSH 터널을 열고 브라우저로 Grafana(`localhost:3000`)와 Prometheus(`localhost:9090`)를 엽니다(Docker 모드).
```bash
ssh -L 3000:localhost:3000 -L 9090:localhost:9090 <server>
```

## 4. 실험 실행

반드시 `tmux` 안에서 실행하세요. SSH가 끊겨도 실험이 계속됩니다.

```bash
tmux new -s bench
. .venv/bin/activate
make bench-quick OUT=runs/a6000-quick      # 20~30분: 파이프라인 확인용 (짧은 버전)
make bench       OUT=runs/a6000-full ARGS=--with-optional   # 1.5~2시간: 제출용 (VRAM 과할당 장애 포함)
# native 모드: python -m bench.run --platform native --suite full --out runs/a6000-full --with-optional
```

| 옵션 | 용도 |
|---|---|
| `--resume` | 중간에 끊겼을 때, 이미 끝난 시나리오는 건너뛰고 이어서 실행 |
| `--only mix_naive,mix_opt2_interactive_first` | 특정 시나리오(또는 phase)만 다시 실행 |
| `--caps runs/a6000-full/caps.json` | baseline을 다시 돌리지 않고 측정해 둔 용량 재사용 |
| `--with-optional` | `fault_vram_overcommit`(vLLM 0.90 설정 장애) 포함 |

실험 순서는 `bench/suite.py`에 정의되어 있습니다.

| 순서 | 내용 |
|---|---|
| smoke | 전 구간 정상 동작 확인 |
| baseline | workload별 단독 부하 sweep → 용량(knee) 계산(`caps.json`) |
| batching | vision 단독, batching 끈 상태와 켠 상태 비교 |
| contention | 세 workload 동시 실행, naive 정책 |
| optimization | 최적화를 하나씩 추가하며 같은 부하로 비교 |
| overload | 용량 1.5배 부하에서 admission control 끈 상태와 켠 상태 비교 |
| config | vLLM `gpu_memory_utilization` 0.40/0.50/0.60, 모델 BF16 vs AWQ |
| fault | worker 강제 종료, OOM(guard 없음 vs 있음), LLM 장애, (선택) VRAM 과할당 |

부하 수준은 baseline에서 측정한 용량의 배수로 정해집니다(`0.5*cap.llm` 등). 그래서 GPU가 달라도 같은 상대 부하로 비교됩니다.

## 5. 결과 확인과 전달

```bash
ls runs/a6000-full/report/          # results.md, summary.csv, *.png
make analyze RUN=runs/a6000-full    # 분석만 다시 실행
tar czf a6000-full.tgz runs/a6000-full   # 이 파일을 전달 → Technical Report 수치 반영
```

각 시나리오 폴더의 파일:

| 파일 | 내용 |
|---|---|
| `requests.csv` | 요청 1건당 1행: 상태, 지연, TTFT/TPOT, 단계별 시간 |
| `metrics.csv` | 1초 간격 metric 시계열 |
| `events.jsonl` | 부하 시작/종료, 장애 주입, 재시작 시각 |
| `scenario.json` | 실제 적용된 설정과 부하 |

`service_logs/`에는 모든 서비스 로그가 모입니다. JSON Lines라 `jq`나 pandas로 바로 볼 수 있습니다.

## 6. 문제 해결

| 증상 | 원인 / 조치 |
|---|---|
| vLLM 컨테이너 즉시 종료: `CUDA driver version is insufficient`, `unsatisfied condition: cuda>=12.4` | 1절 표대로 `VLLM_IMAGE`를 낮추거나 `NVIDIA_DISABLE_REQUIRE=1` |
| vLLM: `No available memory for the cache blocks` / `Free memory ... is less than desired` | GPU에 다른 프로세스가 있음. 비어 있는 GPU 사용 또는 `VLLM_GPU_UTIL` 조정 |
| image worker 기동 중 `CUDA out of memory` | vLLM이 메모리를 너무 많이 잡음(`VLLM_GPU_UTIL` 확인). 의도적으로 재현한 장애가 `fault_vram_overcommit` |
| `docker: permission denied` | docker group 권한 없음 → 3-B Native 모드 |
| 포트 충돌(6379, 8000, 8080, …) | `preflight.sh`가 사용 중인 포트를 알려줌. 다른 서비스를 끄거나 compose 포트 변경 |
| HF 다운로드가 느리거나 막힘 | `pip install hf_transfer && HF_HUB_ENABLE_HF_TRANSFER=1 bash scripts/download_models.sh` |
| 실험 중 SSH 끊김 | tmux 재접속 후 `--resume`으로 이어서 실행 |

## 7. GPU 없이 확인하기 (리뷰어용)

```bash
make mock-up && make mock-bench    # CPU만으로 전체 파이프라인과 장애 주입까지 실행 (수치는 GPU와 무관)
```

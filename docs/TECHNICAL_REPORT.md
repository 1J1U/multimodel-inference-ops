# Technical Report: 단일 GPU에서의 Multi-Model 추론 운영

RTX A6000 한 장에 LLM, 이미지 생성, 객체 탐지를 함께 올리고, 경합을 재현해 원인을 찾고 개선한 과정을 정리한 보고서입니다. 원본 표와 그래프는 [`results/`](../results/)에 있습니다.

| 측정일 | 장비 | 내용 | 원본 |
|---|---|---|---|
| 2026-11-02 | A6000 GPU 0 | baseline, 혼합 부하 4단계, 과부하, 메모리 예산 0.40/0.50/0.60 | [`a6000-full`](../results/a6000-full/report/results.md) |
| 2026-11-02 | A6000 GPU 1 | BF16 기준점 | 같은 폴더 |
| 2026-11-05 | A6000 GPU 2 | 장애 4종 | 같은 폴더 §6, §8 |
| 2026-11-05 | A6000 GPU 0 | BF16과 AWQ 비교, 혼합 부하 4단계 3회 반복 | [`awq-2026-11-05`](../results/awq-2026-11-05/report/results.md), [`mix-repeats-2026-11-05`](../results/mix-repeats-2026-11-05/summary.csv) |
| 2026-11-01 | CPU mock | 장애 6종 동작 확인 | [`mock-final`](../results/mock-final/report/results.md) |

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

콘텐츠 제작팀이 GPU 서버 한 대(RTX A6000 48 GB 1장)에서 세 AI 서비스를 함께 운영하는 상황을 가정했습니다.

| 서비스 | 사용 장면 | 사용자 기대 |
|---|---|---|
| 시나리오/기획 보조 LLM | 작가가 대화형으로 사용 | 타이핑하듯 바로 응답이 시작돼야 함 |
| 스토리보드 이미지 생성 | 장면 묘사로 이미지를 수십 장씩 생성 | 수십 초 안에 결과가 오면 충분 |
| 프레임 분석 Vision | 영상 프레임에서 객체 탐지 | 고빈도, 짧은 지연 |

세 모델은 처리 시간, 자원 요구, 트래픽 패턴이 서로 다릅니다. 한 GPU를 나눠 쓰면 네 가지 문제가 생깁니다.

- VRAM 경합: vLLM이 KV cache를 미리 잡으면 다른 모델이 올라갈 자리가 없습니다.
- 연산 시간 경합: 긴 diffusion kernel이 GPU를 쓰는 동안 LLM 토큰 생성과 detection이 기다립니다.
- 버스트: 스토리보드 수십 장이 한꺼번에 들어오면 대화형 서비스까지 느려집니다.
- 장애 전파: worker가 죽거나 OOM이 나면 작업이 유실되거나 다른 서비스로 장애가 번질 수 있습니다.

이 보고서는 다음 순서로 진행합니다.

1. 단독 실행으로 용량을 재고 SLO를 정한다.
2. 혼합 부하로 경합을 재현하고, metric과 log로 병목을 찾는다.
3. 원인 가설을 세우고 같은 부하의 전후 비교로 검증한다.
4. 개선을 하나씩 적용해 효과와 대가를 비교한다.
5. 장애를 주입해 탐지, 복구, 재발 방지를 확인한다.

모든 실험은 `bench/suite.py`에 코드로 정의되어 있어 명령 한 번으로 다시 돌릴 수 있습니다.

## 2. 실험 환경

| 구분 | 내용 |
|---|---|
| GPU | NVIDIA RTX A6000 48 GB (49140 MiB) 1장을 세 workload가 공유. 서버에는 같은 카드가 6장 있고 실험마다 1장만 사용 |
| Driver | 550.120 (11월 2일 `environment.json` 기준), 11월 5일 GPU 0 측정은 580.178.04 |
| CPU / RAM | 64 CPU, 메모리 377 GB |
| 배포 | 서버 계정에 Docker 데몬 권한이 없어 native supervisor로 실행. 서비스별 프로세스 분리 |
| LLM | vLLM 0.6.6.post1, Qwen2.5-7B-Instruct BF16, `gpu_memory_utilization=0.45`, `max_model_len=8192`, `max_num_seqs=64` |
| Image | diffusers 0.31, SDXL base 1.0 fp16, 768×768, 20 steps, guidance 5.0 |
| Vision | torchvision Faster R-CNN R50-FPN v2, 입력 640 px, fp16 autocast |
| 부하 | open-loop Poisson. LLM 입력 약 512 토큰, 출력 128 토큰 고정(`ignore_eos`). vision 640×480 JPEG |
| 측정 | 클라이언트 측 지연(TTFT/TPOT/e2e), 서버 측 단계별 시간, 1초 간격 metric 샘플 |

서버의 NVML 6~7번은 RTX PRO 5000 Blackwell이라, `CUDA_DEVICE_ORDER=PCI_BUS_ID`로 A6000에 고정했습니다. 이 값이 없으면 CUDA 0번이 Blackwell로 잡혀 vLLM이 `no kernel image is available for execution on the device`로 종료됩니다. 같은 값을 `configs/stack.gpu.yaml`에 넣어 두었습니다.

## 3. Workload 특성과 Architecture 요약

상세 설계는 [ARCHITECTURE.md](ARCHITECTURE.md)에 있습니다. 설계의 중심은 workload 특성에 따라 처리 방식을 다르게 둔 것입니다.

| | LLM | Image generation | Vision |
|---|---|---|---|
| 병목 성격 | decode: 메모리 대역폭, prefill: 연산 | 연산(UNet), 해상도에 비례하는 메모리 | 작은 kernel 다수(launch overhead) |
| 처리 방식 | 동기 SSE + continuous batching | 비동기 Job Queue + lease | 동기 + dynamic micro-batching |
| 사용자 지표 | TTFT, TPOT | 작업 완료 시간 | p95 latency |

## 4. Baseline 측정

workload마다 단독으로 부하를 단계적으로 올리며(rate sweep) 지연과 처리량을 측정했습니다.

- 각 단계는 60초(이미지는 90초)이고, 앞 5초는 warm-up으로 제외했습니다.
- 용량(knee)은 처리량이 도착률의 90% 이상을 따라가고 p95 지연이 저부하의 3배 이내인 가장 높은 부하로 정의했습니다(`bench/stats.py::capacity`).
- 처리량이 75% 아래로 떨어지거나 p95가 6배를 넘으면 포화로 보고 그보다 높은 단계는 건너뛰었습니다. LLM 16 req/s, vision 60/80/120 img/s가 여기에 해당합니다.

그래프는 `results/a6000-full/report/`의 `baseline_llm.png`, `baseline_vision.png`, `baseline_image.png`입니다.

| Workload | 저부하 p95 | knee 용량 | knee에서 동시 처리 수 | knee GPU 사용률 | knee VRAM |
|---|---|---|---|---|---|
| LLM | TTFT 0.146 s / TPOT 0.0276 s (1 req/s, e2e 3.63 s) | 8 req/s (e2e p95 9.19 s, TTFT p95 1.74 s, TPOT p95 0.060 s) | 60.5 | 92% | 36.5 GiB |
| Vision (batching 없음) | 0.136 s (10 img/s, infer p95 78 ms, GPU 12%) | 20 img/s (p95 0.309 s) | 1.93 | 21% | 37.9 GiB |
| Image | 6.79 s (0.1 job/s) | 0.3 job/s (p95 15.8 s) | 3.22 | 87% | 37.9 GiB |

최대 처리량은 LLM 8.47 req/s, vision 24.2 img/s, image 0.365 job/s입니다. LLM은 12 req/s에서 처리량이 8.47 req/s에 머물고 TTFT p95가 22.8 s까지 늘었습니다. Vision은 40 img/s에서 p95가 30.7 s였는데 GPU 사용률은 27%였습니다. Image는 0.4 job/s에서 처리량 0.094 job/s, p95 102 s입니다.

세 가지를 읽을 수 있습니다.

- LLM은 대기열이 먼저 벌어집니다. TPOT p95는 1 → 8 req/s에서 28 ms → 60 ms로 완만하게 늘지만, TTFT p95는 4 req/s의 0.193 s에서 8 req/s의 1.74 s로 크게 늘어납니다.
- Vision은 GPU가 남는데도 느려집니다. 10 img/s에서 GPU 12%, 배치 크기 1, p95 136 ms입니다. 요청을 하나씩 처리하는 구조가 한계입니다.
- Image는 한 건이 무겁습니다. 0.1 job/s에서 p50이 2.84 s이고(step당 약 140 ms), 0.3 job/s에서 p95가 15.8 s입니다.

## 5. 운영 목표 / SLO 정의

baseline 측정값과 사용 장면을 근거로 정했습니다. SLO 달성률은 전체 요청 중 목표 안에 성공한 비율이고, 429와 오류도 분모에 넣습니다(`stats.workload_summary`).

| SLI | SLO | 근거 |
|---|---|---|
| LLM TTFT p95 | ≤ 1.0 s | 대화형 UX에서 1초 안에 반응이 시작되면 끊김 없이 느껴짐. 저부하 TTFT p95 0.146 s의 약 7배. 단독 4 req/s까지 달성률 100% |
| LLM TPOT p95 | ≤ 100 ms (≥ 10 tok/s) | 읽는 속도(초당 5~10 단어)보다 빨라야 스트리밍이 끊겨 보이지 않음. 단독 knee에서 60 ms |
| Vision latency p95 | ≤ 250 ms | 프레임 분석 단계에 주어진 시간. 저부하 p95 136 ms의 약 1.8배 |
| Image job 완료 p95 | ≤ 30 s | 배치성 작업. 저부하 완료 6.8 s의 약 4배. 단독 knee 0.3 job/s에서 15.8 s |
| 오류율 | < 1 % | 429(의도적 거절)는 오류율에서 빼고 SLO 달성률에는 반영 |
| 작업 유실 | 0건 | 이미지 작업은 worker 장애에서도 유실 없음(at-least-once) |

SLO는 baseline 측정 직후에 정했고, 혼합 부하 결과를 본 뒤에 고치지 않았습니다. 수치는 `bench/stats.py::SLO_DEFAULT` 한 곳에서 관리하며 alert rule(`configs/prometheus/alerts.yml`)도 같은 값을 씁니다.

## 6. 자원 경합 재현

시나리오 `mix_naive`에서 세 workload를 동시에 실행했습니다.

- 부하: LLM 0.5×용량, vision 0.5×용량, image 0.6×용량, t=30s에 이미지 6장 버스트
- 정책: 기본값. batching, 스케줄링, admission 모두 없음

단독 기준은 같은 도착률에 가장 가까운 baseline입니다(LLM `base_llm_r4` 4.1 req/s, vision `base_vision_r10` 9.8 img/s, image `base_image_r0.2` 0.27 job/s). 이때 GPU 사용률은 99.6%였습니다. 원본은 `results.md` §2~3과 `timeline_mix_naive.png`입니다.

| Workload | 단독 p95 | 동시 실행 p95 | 악화 배수 | SLO 달성률 |
|---|---|---|---|---|
| LLM TTFT / TPOT | 0.193 s / 0.044 s | 14.3 s / 0.135 s | 74배 / 3.1배 (e2e 5.74 → 26.6 s, 4.6배) | 0% |
| Vision | 0.136 s | 28.6 s | 211배 | 0.14% |
| Image | 9.07 s | 83.9 s | 9.3배 | 20% |

## 7. Bottleneck 분석

지연이 어디서 생기는지 다음 데이터로 나눠 보았습니다.

| 질문 | 근거 데이터 |
|---|---|
| Vision 지연은 대기인가, GPU 실행이 느려진 것인가 | 응답의 `queue_ms`와 `infer_ms` (`vision_breakdown.png`) |
| LLM 지연은 대기열인가, decode 속도 저하인가 | `vllm:num_requests_waiting`, TTFT와 TPOT 분리 |
| GPU가 실제로 포화됐는가 | `gpu_utilization_percent`, 프로세스별 `gpu_process_memory_bytes` |
| 이미지 지연은 대기인가 실행인가 | job의 `queue_wait_s`와 `infer_s`, `gw_image_oldest_queued_age_seconds` |
| 언제 무엇이 겹쳤는가 | timeline에서 `image_worker_busy` 구간과 interactive rolling p95의 시간 상관 |

Vision p95 28.6 s는 queue p95 28.4 s와 infer p95 162 ms로 나뉩니다. 단독 infer p95가 78 ms였으니 GPU 실행은 약 2배 느려졌고, 지연의 대부분은 대기열입니다. GPU 사용률이 99.6%인 구간은 image worker가 GPU를 쓰는 구간과 겹칩니다.

LLM도 같습니다. TTFT p95가 14.3 s까지 늘어난 데 비해 TPOT p95는 44 ms에서 135 ms로 늘어, decode 저하보다 대기열의 영향이 큽니다. Image는 queue p95 79 s, 실행 p95 5.6 s입니다.

## 8. 가설 수립과 검증

| ID | 가설 | 검증 방법 | 결과 | 판정 |
|---|---|---|---|---|
| H1 | 동시 실행에서 interactive 지연이 늘어나는 주원인은 대기열이 아니라 diffusion kernel과의 GPU time-slicing이다 | vision `infer_ms`가 `queue_ms`보다 크게 늘어나는지 확인 | vision queue p95 28.4 s, infer p95 162 ms(단독 78 ms). GPU 99.6% | 기각. infer는 약 2배 늘었지만 지연의 대부분은 대기열 |
| H2 | 이미지 생성이 GPU를 양보하면 LLM과 vision이 단독 수준으로 돌아오고, 대가는 이미지 지연이다 | `mix_opt1` vs `mix_opt2` | LLM TTFT 12.7 → 8.27 s, TPOT 0.137 → 0.133 s. Vision p95 1.46 → 1.84 s. Image p95 81 → 108 s, yield 평균 0.68 s | 부분 채택. 이미지 쪽 대가는 예상대로이고, interactive 지표는 줄었지만 단독 수준(TTFT 0.19 s, vision 0.14 s)에는 못 미침 |
| H3 | admission을 두면 받아들인 요청의 지연이 SLO 안에 머문다 | 용량 1.5배, limit 없음 vs LLM 73 / vision 4 | 받은 요청 p95: LLM 64 → 13 s(TTFT 57 → 4.6 s), vision 58 → 0.36 s. 429는 LLM 422건, vision 1,301건. 달성률 LLM 0.5% → 41%, vision 0% → 19% | 부분 채택. 꼬리 지연은 크게 줄었고 LLM TTFT는 1 s에 못 미침 |
| H4 | KV 예산이 동시 시퀀스 상한이다. 작으면 TTFT가 늘고, 크면 다른 모델이 쓸 VRAM이 없다 | 긴 프롬프트 3k/256, gmu 0.40/0.50/0.60 | 0.40: KV 66,736 토큰, waiting 최대 120, TTFT p95 73.6 s, preempt 19, VRAM 44.5 GiB. 0.50: KV 155,728, waiting 82, TTFT p95 36.8 s, preempt 12, VRAM 47.6 GiB. KV 사용률은 둘 다 0.999. 0.60은 기동 실패 | 부분 채택. 0.40 → 0.50에서 KV와 TTFT가 가설대로 움직임. 0.60은 다른 모델과 함께 올라가지 못해 지연을 비교하지 못함(§12) |
| H5 | 같은 `gpu_memory_utilization`에서는 AWQ로 바꿔도 VRAM이 줄지 않고, 줄어든 weight만큼 KV가 늘어난다 | 2026-11-05 GPU 0, 도착률 6.56 req/s, BF16 0.45 / AWQ 0.45 / AWQ 0.25 | 예산 0.45에서 weight 14.25 → 5.20 GiB, KV 110,160 → 271,360 토큰, 엔진 중앙값 21.58 → 20.89 GiB, 카드 피크 34.0 → 33.0 GiB. 예산 0.25는 카드 피크 23.6 GiB, KV 93,856 | 채택. 카드를 비우려면 예산을 함께 내려야 하고, 그때 KV는 BF16보다 작아짐 |
| H6 | Vision은 직렬 처리 때문에 용량이 낮고, dynamic batching으로 용량이 오른다 | 같은 28.7 img/s | 배치 없음: 처리량 25.3/s, p95 8.47 s, queue p95 8.4 s, 달성률 0%, GPU 31%. 배치(평균 3.0): 처리량 28.9/s, p95 0.259 s, 달성률 95%, GPU 29% | 채택 |

## 9. 최적화와 결과 비교

같은 부하(`mix_*`, 같은 seed)에 변경을 하나씩 더했습니다.

| 단계 | 변경 | 기대 효과 | LLM TTFT / TPOT p95 | Vision p95 | Image p95 |
|---|---|---|---|---|---|
| naive | 기본 | 기준선 | 14.3 s / 135 ms | 28.6 s | 83.9 s |
| opt1 | vision dynamic batching (16장 / 4 ms) | vision 처리량 증가, GPU 점유 횟수 감소 | 12.7 s / 137 ms | 1.46 s | 81.5 s |
| opt2 | + interactive-first (기아 방지 20 s) | interactive p95 감소, image 지연 증가 | 8.27 s / 133 ms | 1.84 s | 108 s |
| opt3 | + image batch 최대 2 | image 처리량 일부 회복 | 7.98 s / 133 ms | 1.24 s | 108 s |

도착률은 모든 단계에서 LLM 4.12 req/s, vision 9.72 img/s, image 0.28 job/s이고 성공률은 1.0입니다. 가장 큰 개선은 opt1의 vision batching으로, 28.6 s가 1.46 s가 됐습니다. opt2는 LLM TTFT를 12.7 s에서 8.27 s로 줄였고, 그 대신 image 처리량이 0.17/s에서 0.12/s로 줄며 p95가 108 s로 늘었습니다. opt3의 SLO 달성률은 LLM 37%, vision 38%, image 0%입니다.

### 반복 측정

11월 5일 GPU 0에서 같은 4단계를 3회 반복했습니다([`mix-repeats-2026-11-05`](../results/mix-repeats-2026-11-05/summary.csv)).

| 단계 | 지표 | 3회 범위 |
|---|---|---|
| naive | vision p95 | 2·3회차 42.5 s, 47.4 s. 1회차는 클라이언트 60초 timeout이 680건 나와 성공률 0.518 (n=1,410) |
| opt1 | vision p95 | 2.12 ~ 2.52 s |
| opt2 | LLM TTFT p95 | 8.33 ~ 10.67 s |
| opt3 | LLM TTFT p95 | 8.72 ~ 8.75 s |
| opt2, opt3 | image p95 | 110.8 ~ 111.5 s |

batching이 대기열을 줄이는 효과는 세 번 모두 같았습니다. naive는 포화 근처라 실행마다 크게 흔들렸고, batching을 켠 뒤에는 안정됐습니다. opt2와 opt3의 LLM TTFT 차이(11월 2일 8.27 s와 7.98 s)는 반복 범위 안이라, image batch 2의 LLM 쪽 효과는 유의하다고 보지 않습니다.

이 밖에 과부하 대응으로 admission control(§10), OOM 방어로 입력 해상도 제한, image worker VRAM 상한, OOM 시 batch 분할, VAE tiling을 적용했습니다(§12).

## 10. Trade-off 분석

| 결정 | 얻는 것 | 잃는 것 | 근거 |
|---|---|---|---|
| interactive-first | LLM TTFT p95 12.7 → 8.27 s, 달성률 0 → 36% | Image p95 81 → 108 s, 달성률 17% → 0, yield 평균 0.68 s. Vision p95 1.46 → 1.84 s | `mix_opt1` vs `mix_opt2` |
| admission control | 받은 요청의 LLM p95 64 → 13 s, vision p95 58 → 0.36 s | 429가 LLM 422건, vision 1,301건. LLM 달성률은 41%(TTFT p95 4.6 s) | overload 쌍 |
| vision batching | 같은 28.7 img/s에서 p95 8.47 → 0.26 s, 달성률 0 → 95% | 혼합 부하의 infer p95는 162 → 890 ms로 늘어남. 대기 감소가 더 큼 | `base_vision_*_hi`, `mix_opt1` |
| KV 예산 0.40 → 0.50 | KV 6.7만 → 15.6만 토큰, 긴 문맥 TTFT p95 74 → 37 s | VRAM 피크 44.5 → 47.6 GiB | `cfg_gmu_*` |
| image lease TTL 15초 | 죽은 worker의 작업을 15초 안에 회수. 강제 종료 실측은 0.005초(신호) → 15초(lease 회수) → 29.2초(재처리 완료), 유실 0 | TTL이 복구 시간의 약 절반. 더 줄이면 정상적으로 오래 걸리는 작업을 죽은 것으로 오판할 위험이 커짐 | `fault_image_worker_crash` |
| image OOM guard | worker 재시작 0. 정상 작업은 장애 6초 뒤에도 계속 완료 | OOM 로그가 52.2초에 남음. 방어가 없으면 5.95초에 드러나지만 worker가 3번 재시작 | `fault_oom_*` |
| AWQ, 예산 0.45 유지 | weight 14.25 → 5.20 GiB, KV 110,160 → 271,360 토큰. TTFT p95 2.25 → 0.343 s, TPOT p95 77 → 55 ms, 달성률 75% → 99% | 카드 피크는 34.0 → 33.0 GiB로 거의 그대로 | `cfg_llm_bf16` vs `cfg_llm_awq` |
| AWQ, 예산 0.25 | 카드 피크 23.6 GiB, 엔진 11.47 GiB, TTFT p95 0.325 s, 달성률 100% | KV 93,856 토큰으로 BF16 0.45보다 작음 | `cfg_llm_awq_lowmem` |

### 비용 관점

이번 혼합 부하(용량의 약 50/50/60%)에서는 정책을 모두 켜도 세 SLO가 한 카드에서 동시에 성립하지 않았습니다. 따라서 이 부하부터는 GPU를 나누는 것이 맞습니다. 기준은 단독으로 SLO를 지키는 구간입니다. LLM은 약 4 req/s(knee인 8 req/s는 TTFT 1.74 s), vision은 batching 기준 약 29 img/s, image는 0.3 job/s입니다.

## 11. Model Version / Configuration 변경 영향

### 메모리 예산 (`gpu_memory_utilization`)

긴 프롬프트(입력 약 3천 토큰, 출력 256 토큰), 도착률 3.05 req/s 조건입니다. 원본은 `results/a6000-full/report/results.md` §5와 `config_gmu.png`입니다.

| 변경 | 측정 | 운영 판단 |
|---|---|---|
| 0.40 → 0.50 | KV 66,736 → 155,728 토큰. running 최대 28 → 64, waiting 최대 120 → 82. TTFT p95 73.6 → 36.8 s, TPOT p95 63 → 113 ms. preempt 19 → 12. VRAM 44.5 → 47.6 GiB | 예산을 올리면 긴 문맥의 대기가 줄고 decode는 느려짐. 48 GB에서 0.50은 다른 모델과 함께 쓰기에 여유가 거의 없음 |
| 0.60 | 기동 실패(§12) | 세 모델이 함께 올라가는 구성에서는 쓸 수 없음 |

### 모델 버전 (BF16 → AWQ)

11월 5일 GPU 0에서 같은 도착률 6.56 req/s(n=558)로 비교했습니다. 트래픽은 LLM에만 넣었고, 같은 카드에 vision worker 1.71 GiB와 image worker 9.14 GiB가 올라가 있었습니다.

| | BF16, 예산 0.45 | AWQ, 예산 0.45 | AWQ, 예산 0.25 |
|---|---:|---:|---:|
| weight | 14.25 GiB | 5.20 GiB | 5.20 GiB |
| KV 예약 / 용량 | 5.88 GiB / 110,160 토큰 | 14.49 GiB / 271,360 토큰 | 5.01 GiB / 93,856 토큰 |
| 엔진 중앙값 | 21.58 GiB | 20.89 GiB | 11.47 GiB |
| 카드 피크 | 34.0 GiB | 33.0 GiB | 23.6 GiB |
| TTFT p95 | 2.25 s | 0.343 s | 0.325 s |
| TPOT p95 | 77 ms | 55 ms | 55 ms |
| 처리량 | 6.07 req/s, 777 tok/s | 6.18 req/s, 791 tok/s | 6.24 req/s, 798 tok/s |
| SLO 달성률 | 75% | 99% | 100% |

AWQ의 이득은 예산을 어떻게 두느냐에 따라 다르게 나타납니다. 예산을 0.45로 유지하면 줄어든 weight가 KV cache로 가서 지연이 줄고(TTFT 2.25 → 0.343 s), 카드 메모리는 거의 그대로입니다. 예산을 0.25로 내리면 카드에서 약 10 GiB가 비고, 이 부하에서는 지연도 비슷하게 유지됩니다. AWQ 0.45 실행에서는 558건 중 1건이 gateway `upstream unavailable`로 실패했습니다.

11월 2일 GPU 1에서 잰 BF16 기준점(예산 0.45, 6.6 req/s)은 TTFT p95 0.82 s, TPOT p95 61 ms, 789 tok/s, 달성률 97%였습니다. 날짜와 GPU가 달라 위 표와 직접 비교하지 않았습니다.

모델이나 설정을 바꿀 때는 같은 suite의 해당 시나리오를 다시 돌려(`--only config`) 전후를 비교한 뒤 반영합니다(§13).

## 12. 장애 대응

### 12.1 장애 시나리오

| 장애 | 재현 방법 | 탐지 | 분석 근거 | 복구 | 재발 방지 |
|---|---|---|---|---|---|
| F1 이미지 worker 강제 종료 | 부하 중 t=40s에 SIGKILL (`fault_image_worker_crash`) | heartbeat TTL 만료 → `gw_image_workers_alive=0`, alert `ImageWorkerDown` | `lease_expired` 로그, 재큐잉된 job의 `attempts`/`requeues` | restart policy로 재기동, lease가 만료된 job 자동 재큐잉 | lease + reaper, idempotent 결과 경로, 반복 실패는 DLQ로 차단 |
| F2 CUDA OOM, 방어 없음 | 2048² 요청 4건을 한 batch로 투입 (`fault_oom_unguarded`) | `cuda_oom` 로그, worker 재시작(`metrics_down`), `ImageCudaOOM`, DLQ | 같은 job이 재시도될 때마다 worker를 죽이는 poison job 패턴 | 3회 실패 후 DLQ, 이후 정상화 | 아래 F2-1, F2-2 |
| F2-1 같은 요청, 입력 검증 | 해상도 상한 적용 (`fault_oom_guarded`) | gateway 400 | | 서비스 영향 없음 | 해상도 상한(1024²) |
| F2-2 같은 요청, worker 방어 | 검증을 통과했다고 가정 (`fault_oom_worker_guard`) | `cuda_oom` 로그(handled) | 프로세스 VRAM 상한(35%)으로 이웃 프로세스 보호 → OOM 시 batch 분할 → 그래도 안 되면 해당 job만 실패 | worker 유지, 다른 job 정상 | 검증 → VRAM 상한 → OOM catch와 분할 → VAE tiling의 다단 방어 |
| F3 LLM 서버 중단 30 s | `fault_llm_outage` | circuit open → `LLMCircuitOpen`, 503 fast-fail | 503 응답 지연, 끊긴 stream 건수 | 서버 복귀 후 half-open probe 1건이 응답 헤더를 받으면 closed | circuit breaker, health/readiness, 다른 workload와 격리 |
| F4 VRAM 과할당 | vLLM을 기본값 `gpu_memory_utilization=0.90`으로 재배포했다고 가정 (`fault_vram_overcommit`) | image worker 기동 실패 반복, heartbeat 소실, `ImageWorkerDown`, `ImageQueueBacklog` | 프로세스별 GPU 메모리(NVML), worker 로그의 OOM | 설정 원복 → worker 복귀 → 쌓인 job 처리 | 메모리 예산표(ARCHITECTURE §4.1), 기동 전 VRAM 점검 |

### 12.2 측정 결과

F1, F2, F2-1, F2-2는 11월 5일 A6000(GPU 2)에서 측정했고, 여섯 시나리오 전체는 CPU mock에서 동작을 확인했습니다. 네 경우 모두 작업 유실은 0건이고, 그동안 LLM과 vision의 성공률은 1.0이었습니다(vision p95 0.78 ~ 1.02 s).

| 항목 | F1 강제 종료 | F2-1 입력 거절 | F2 OOM 무방어 | F2-2 OOM worker 방어 |
|---|---|---|---|---|
| 탐지 (GPU) | 0.005초 | 0.013초 | 5.95초 | 52.2초 |
| 탐지 신호 (GPU) | `metrics_down` | `rejected_400` | `metrics_down` | `cuda_oom` |
| 이후 첫 이미지 성공 (GPU) | 29.2초 | 5.0초 | 14.2초 | 6.0초 |
| 유실 / worker 재시작 / DLQ (GPU) | 0 / 1 / 0 | 0 / 0 / 0 | 0 / 3 / 4 | 0 / 0 / 4 |
| 탐지 (mock) | 0.91초 (heartbeat) | 0.006초 | 12.1초 | 10.3초 |
| 이후 첫 이미지 성공 (mock) | 6.0초 | 2.0초 | 2.5초 | 2.3초 |

mock과 GPU는 탐지 신호가 다릅니다. 예를 들어 강제 종료의 GPU 0.005초는 metric 수집이 끊긴 시각이고, mock 0.91초는 heartbeat TTL 만료 시각입니다. 그래서 두 환경의 탐지 시간을 속도로 비교하지 않고, 유실과 복구 동작이 같은지만 봤습니다. F3과 F4는 mock에서 유실 0, 탐지 0.90초와 0.91초였습니다.

**F1의 복구 과정.** 0.005초에 metric이 끊기고, 15초에 lease가 회수되고, 재큐잉된 작업이 29.2초에 끝났습니다. lease TTL 15초가 복구 시간의 약 절반입니다.

**F2-2의 52.2초.** 이 시간 동안 서비스가 멈춘 것은 아닙니다. 장애 주입 6초 뒤에 정상 768 작업이 끝났고, 2048 배치 4장의 `cuda_oom`은 52.2초에 남았습니다. 프로세스 상한 16.6 GiB에서 2 GiB 할당이 거절됐고 그때 GPU 여유는 7.4 GiB였습니다. 이후 배치를 4 → 2 → 1로 나누며 OOM이 7번 났고, 마지막 한 장은 DLQ로 갔습니다. worker는 한 번도 죽지 않았고 768 배치는 계속 완료됐습니다. 방어가 없는 F2는 5.95초에 프로세스 종료로 드러나지만 worker가 3번 죽습니다. 탐지가 늦더라도 서비스가 유지되는 쪽을 택했습니다.

### 12.3 실험 중 실제로 발생한 장애

11월 2일 실험에서 vLLM 재시작이 두 번 실패했습니다. 로그를 보니 원인이 서로 달랐습니다.

**(1) 메모리 예산 과할당**

| 단계 | 내용 |
|---|---|
| 상황 | 다른 모델이 떠 있는 GPU 0에서 예산을 0.50에서 0.60으로 올려 재시작. 필요량은 47.53 GiB × 0.60 = 28.52 GiB |
| 탐지 | readiness 실패. 같은 OOM이 05:02:11 UTC부터 25~38초 간격으로 28번 반복 |
| 분석 | KV cache 할당 중 `torch.OutOfMemoryError`. 478 MiB를 요청한 시점의 여유가 376 MiB. 이웃 프로세스가 5.71 + 15.62 = 21.3 GiB를 쓰고 있어 예산과 합치면 카드 용량을 넘음 |
| 복구 | 예산을 0.45로 되돌려 이후 실행 |
| 드러난 약점 | supervisor가 30초 넘게 살았던 프로세스의 backoff를 1초로 되돌려, 기동 중 OOM이 상한 없이 반복됨 |

**(2) 스택 밖 프로세스의 GPU 점유**

| 단계 | 내용 |
|---|---|
| 상황 | GPU 1에서 BF16 측정 중 다른 사용자의 프로세스(pid 1911417, `python3`)가 같은 GPU에 올라옴. `metrics.csv` 기준 06:58:54 UTC 0.88 GiB, 07:00:24 12.40 GiB, 이후 17.4 GiB |
| 영향 | AWQ로 바꾸는 재시작이 KV 할당에서 OOM. 07:01:09 ~ 07:15:46에 26번 반복(534 MiB 요청, 여유 93 MiB). 예산은 0.45(21.39 GiB)로 (1)과 달리 설정 자체는 정상 |
| 탐지 | GPU exporter가 해당 pid의 메모리를 기록하고 있었으나 alert가 없었음. `metrics.csv`와 `llm.log`를 대조해 원인을 확인 |
| 원인 | vLLM 예산은 전체 VRAM에 대한 비율이라, 다른 프로세스가 여유를 줄이면 같은 설정으로도 기동하지 못함. OOM 메시지의 프로세스 목록에 우리 BF16 엔진(pid 1911531)은 없었음 |

**재발 방지**

| 조치 | 내용 | 막는 범위 |
|---|---|---|
| 기동 전 VRAM 검사 | supervisor가 vLLM `start()` 전에 `nvidia-smi` 여유와 `예산 × 전체 VRAM`을 비교하고, 부족하면 띄우지 않고 `start_refused` | (1)은 첫 시도 전에 거절(여유 약 26.2 GiB < 28.52 GiB). (2)는 늦어도 두 번째 시도(07:01:19, 점유 17.36 GiB) 전에 거절 |
| 재시작 상한 | health를 통과한 뒤에만 backoff를 초기화하고, 8회에서 `restart_gave_up` | 검사 이후 로딩 중에 점유가 늘어나는 경우의 무한 반복 |
| `ForeignGPUProcess` alert | 스택 밖 프로세스가 GPU 메모리를 512 MiB 넘게 30초 이상 쓰면 경고. 프로세스 이름으로 구분하므로 이름이 `python3.11`인 외부 프로세스는 걸러내지 못함 | 다른 사용자의 점유를 사전에 인지 |
| 예산 규칙 | 이웃 프로세스 점유와 LLM 예산의 합이 카드 용량 안에 들어와야 함 | (1)과 같은 설정 오류 |

지표 정의는 다음과 같습니다. `detected_by`는 장애 시점 이후 처음 관측된 신호와 그 시각입니다. 카운터는 장애 시점 값을 기준으로 증가분만 셉니다. 부하 구간이 끝날 때까지 처리되지 않은 job은 복구 후 다시 조회해 끝까지 추적하고, queue에서 사라진 경우만 `image_lost`로 셉니다.

## 13. 운영 자동화

| 항목 | 구현 | 효과 |
|---|---|---|
| 배포 | Docker Compose(healthcheck, `restart: on-failure`, `init`)와 native supervisor | 한 명령으로 같은 환경 재현, 자동 복구 |
| 설정 | 정책은 runtime config(Redis, 1초 안에 반영), 재시작이 필요한 값만 env | 무중단 정책 변경, 실험 자동화 |
| 검증 | 실험 suite를 코드로 정의(`bench/suite.py`), 결과와 그래프 자동 생성 | 모델이나 설정 변경 전후를 같은 기준으로 비교 |
| CI | GitHub Actions: lint → unit test → compose 검증 → CPU mock 스택에서 e2e와 장애 주입 | GPU 없이 회귀 검출(작업 유실, 스케줄링 동작) |
| 관측 | Prometheus alert 11종, Grafana 대시보드, JSON 로그 | 탐지 자동화 |

다음 단계로는 GPU runner에서 `--suite quick`으로 성능 회귀를 확인하고, SLO를 통과할 때만 배포하는 CD를 붙일 수 있습니다.

## 14. 한계와 개선 방향

- **단일 노드, 단일 Redis.** 이중화가 없습니다. 운영에서는 Redis Sentinel이나 managed queue, gateway 다중화가 필요하고 in-flight 카운터도 공유 저장소로 옮겨야 합니다.
- **step 단위 양보.** 이미지 생성은 denoising step 사이에서만 GPU를 양보합니다(step당 약 140 ms). opt2에서 yield 평균은 0.68 s였고 LLM TTFT p95는 8.3 s였습니다. MPS의 연산 비율 제한이나 GPU 분리와 비교하는 실험이 다음 과제입니다.
- **GPU에서 측정하지 않은 장애.** LLM 30초 중단(F3)과 예산 0.90 주입(F4)은 CPU mock 결과만 있습니다. 예산 과할당은 §12.3 (1)의 실제 사례로 대신 확인했습니다.
- **측정 횟수.** 혼합 부하 4단계는 3회 반복했고, 그 밖의 시나리오와 AWQ 비교는 1회입니다.
- **공용 서버의 간섭.** §12.3 (2)의 프로세스는 11월 2일 BF16 기준점 측정 후반에 같은 GPU를 썼습니다. NVML 기록으로는 메모리만 알 수 있어, 그 기준점(TTFT p95 0.82 s)은 간섭 가능성을 감안해 AWQ 비교에 쓰지 않았습니다.
- **품질 평가.** AWQ와 해상도 정책이 출력 품질에 주는 영향은 다음 단계에서 LLM 소규모 평가셋과 이미지 CLIP score로 확인할 계획입니다.
- **부하 모델.** 합성 프롬프트와 Poisson 도착은 실제 트래픽의 시간대 패턴이나 길이 분포와 다릅니다. 운영 로그로 다시 맞춰야 합니다.
- **Tracing과 Autoscaling.** 단계별 시간은 응답과 로그로 수집했고, OpenTelemetry로 확장하면 GPU kernel 수준(Nsight)과 연결할 수 있습니다. queue 길이 기반 worker 증설 같은 수평 확장은 GPU 1장 전제라 설계까지만 했습니다.

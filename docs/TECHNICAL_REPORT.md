# Technical Report — 단일 GPU Multi-Model 추론 운영: 경합 분석과 최적화

> **측정:** 2026-11-02, RTX A6000 1장, native supervisor. 본 실험은 GPU 0, BF16 기준점은 GPU 1. 원본은 [`results/a6000-full/report/results.md`](../results/a6000-full/report/results.md)입니다.
> 포화로 건너뛴 단계(LLM 16 req/s, vision 60/80/120 img/s)와, 지연 숫자가 없는 단계(`cfg_gmu_0.60`, `fault_llm_outage`, `fault_vram_overcommit`)를 구분합니다. 0.60은 예산 과할당 때문에 기동하지 못했습니다(§12). AWQ 3단계와 혼합 4단계 3회는 2026-11-05 NVML GPU 0에서 측정했습니다(§9, §11, [`results/awq-2026-11-05`](../results/awq-2026-11-05/report/results.md)). `fault_image_worker_crash`와 `fault_oom_*` 3개는 같은 날 GPU 2입니다.
> 모든 수치는 같은 GPU, 같은 부하에서의 상대 비교입니다. 11월 2일 BF16 첫 응답 0.82초와 11월 5일 BF16 첫 응답 2.25초는 다른 실행입니다.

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

**목표.** 과제에서 보는 것은 SLO 달성 여부가 아니라, 제한된 GPU에서 경합을 어떻게 정의하고 측정하며 개선했는지입니다. 이 보고서의 목표는 다음 순서를 같은 환경에서 재현하는 것입니다.

1. baseline으로 용량과 SLO를 정한다. SLO는 대화 첫 응답 1초, 분석 0.25초, 이미지 30초이며, 측정 후에 숫자를 바꾸지 않는다.
2. 혼합 부하로 경합을 재현하고, metric과 log로 병목을 가른다.
3. 가설을 같은 부하의 전후 비교로 검증하고, trade-off를 남긴다.
4. vLLM을 재시작하지 않는 장애 4종은 A6000에서 재현한다. LLM을 멈추거나 메모리를 0.90으로 다시 잡는 장애는 이번 실행에 없다. 11월 2일 기동 OOM 두 건(예산 0.60, 외부 프로세스 점유 중 AWQ 재시작)은 §12의 실측 장애다.

**접근.** 측정 → 가설 → 검증 → 개선의 순서를 지켰습니다. 모든 실험은 `bench/suite.py`에 코드로 정의되어 있어 명령 한 번으로 재현됩니다.

## 2. 실험 환경

| 구분 | 내용 |
|---|---|
| GPU | NVIDIA RTX A6000 48 GB (49140 MiB), 단일 GPU를 세 workload가 공유. 서버에는 같은 카드가 6장 있으나 실험은 1장만 사용 |
| Driver | 550.120. `environment.json` 기준 |
| CPU / RAM | 64 CPU, 메모리 377 GB (측정 시각 available 54 GB) |
| 배포 | 이 계정에서 Docker 데몬에 붙지 못해 **native supervisor**로 실행. 서비스별 프로세스 분리 |
| LLM | vLLM 0.6.6.post1, Qwen2.5-7B-Instruct BF16, `gpu_memory_utilization=0.45`, `max_model_len=8192`, `max_num_seqs=64` |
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

그래프는 `results/a6000-full/report/baseline_llm.png`, `baseline_vision.png`, `baseline_image.png`입니다.

| Workload | 저부하 p95 | knee 용량 | knee에서 동시 처리 수 | knee GPU 사용률 | knee VRAM |
|---|---|---|---|---|---|
| LLM | TTFT 0.146 s / TPOT 0.0276 s (1 req/s, e2e 3.63 s) | 8 req/s (e2e p95 9.19 s, TTFT p95 1.74 s, TPOT p95 0.060 s) | 60.5 | 92% | 36.5 GiB |
| Vision (batching 없음) | 0.136 s (10 img/s, infer p95 78 ms, GPU 12%) | 20 img/s (p95 0.309 s) | 1.93 | 21% | 37.9 GiB |
| Image | 6.79 s (0.1 job/s) | 0.3 job/s (p95 15.8 s) | 3.22 | 87% | 37.9 GiB |

최대 처리량은 LLM 8.47 req/s, vision 24.2 img/s, image 0.365 job/s입니다. LLM은 12 req/s에서 처리량 8.47 req/s, TTFT p95 22.8 s로 포화돼 16 req/s는 건너뛰었습니다. Vision은 40 img/s에서 p95 30.7 s, GPU 사용률은 27%에 머물렀고 60 img/s 이상은 건너뛰었습니다. Image는 0.4 job/s에서 처리량 0.094 job/s, p95 102 s입니다.

- LLM TPOT p95는 1 → 8 req/s에서 28 ms → 60 ms로 완만합니다. TTFT p95는 4 req/s에서 0.193 s(SLO 달성률 100%)이고, knee인 8 req/s에서 1.74 s(달성률 83%)로 대기열이 먼저 벌어집니다.
- Vision은 10 img/s에서 GPU 12%, 배치 크기 1, p95 136 ms입니다. 연산이 남는데 요청을 하나씩 처리하는 구간입니다.
- Image는 0.1 job/s에서도 p50 2.84 s입니다. 20 step이면 step당 약 140 ms이고, 0.3 job/s에서 p95가 이미 15.8 s입니다.

## 5. 운영 목표 / SLO 정의

baseline 측정값과 사용 장면을 함께 근거로 정했습니다. **SLO 달성률**은 *전체 요청 중* 목표 이내로 성공한 비율입니다(429·오류 포함, `stats.workload_summary`).

| SLI | SLO | 근거 |
|---|---|---|
| LLM TTFT p95 | ≤ 1.0 s | 대화형 UX에서 1초 이내 반응이 끊김 없는 응답으로 인식되는 통상적 기준. 저부하 TTFT p95 0.146 s의 약 7배. 단독으로는 4 req/s까지 달성률 100%, knee 8 req/s에서는 1.74 s |
| LLM TPOT p95 | ≤ 100 ms (≥ 10 tok/s) | 사람이 읽는 속도(초당 5~10 단어)보다 빨라야 스트리밍이 끊겨 보이지 않음. 단독 knee에서도 60 ms로 성립 |
| Vision latency p95 | ≤ 250 ms | 프레임 분석 파이프라인 단계 예산. 저부하 p95 136 ms의 약 1.8배. 단독 10 img/s는 달성, knee 20 img/s(309 ms)는 초과 |
| Image job 완료 p95 | ≤ 30 s | 배치성 작업. 저부하 완료 6.8 s의 약 4배. 단독 knee 0.3 job/s(15.8 s)까지 성립, 0.4 job/s(102 s)는 초과 |
| 오류율 | < 1 % | 429(의도적 거절)는 오류율에서 제외하되 SLO 달성률에는 반영 |
| 작업 유실 | 0건 | 이미지 작업은 worker 장애 시에도 유실 없음(at-least-once) |

수치는 `bench/stats.py::SLO_DEFAULT` 한 곳에서 관리하고, alert rule(`configs/prometheus/alerts.yml`)과 같은 값을 씁니다.

## 6. 자원 경합 재현

**시나리오 `mix_naive`.** 세 workload를 동시에 실행합니다.

- 부하: LLM 0.5×용량, vision 0.5×용량, image 0.6×용량에 t=30s 이미지 6장 버스트를 더함
- 정책: 기본(naive). batching 없음, 스케줄링 없음, admission 없음

GPU 기준으로 합은 1을 넘으므로 경합이 반드시 생기는 조건입니다.

원본은 `results.md` §2-3의 `x isolated` 열과 `timeline_mix_naive.png`입니다. 단독 참조는 같은 도착률에 가장 가까운 baseline(LLM `base_llm_r4` 4.1 req/s, vision `base_vision_r10` 9.8 img/s, image `base_image_r0.2` 0.27 job/s)입니다. GPU 사용률은 99.6%입니다.

| Workload | 단독 p95 | 동시 실행 p95 | 악화 배수 | SLO 달성률 |
|---|---|---|---|---|
| LLM TTFT / TPOT | 0.193 s / 0.044 s | 14.3 s / 0.135 s | 74배 / 3.1배 (e2e는 5.74 → 26.6 s, 4.6배) | 0% |
| Vision | 0.136 s | 28.6 s | 211배 | 0.14% |
| Image | 9.07 s | 83.9 s | 9.3배 | 20% |

## 7. Bottleneck 분석

다음 metric과 log를 근거로 지연이 **어디서** 생기는지 분해했습니다.

| 질문 | 근거 데이터 |
|---|---|
| Vision 지연은 대기 때문인가, GPU 실행이 느려져서인가? | 응답의 `queue_ms` vs `infer_ms` (`vision_breakdown.png`) |
| LLM 지연은 대기열(vLLM waiting) 때문인가, decode 속도 저하 때문인가? | `vllm:num_requests_waiting`, TTFT vs TPOT 분리 |
| GPU가 실제로 포화되었는가? | `gpu_utilization_percent`, 프로세스별 `gpu_process_memory_bytes` |
| 이미지 지연은 대기인가 실행인가? | job의 `queue_wait_s` vs `infer_s`, `gw_image_oldest_queued_age_seconds` |
| 언제 무엇이 겹쳤는가? | timeline: `image_worker_busy` 구간과 interactive rolling p95의 시간 상관 |

`mix_naive`에서 vision p95 28.6 s의 구성은 queue p95 28.4 s, infer p95 162 ms입니다. 단독 infer p95는 78 ms라 GPU 실행은 약 2배 늘었고, 사용자가 보는 지연의 크기는 대기열입니다. GPU 사용률 99.6%와 image worker가 GPU를 붙잡는 구간이 맞물립니다. LLM도 TTFT p95 14.3 s까지 벌어지고 TPOT p95는 44 ms에서 135 ms로, 대기열이 decode 저하보다 큽니다. Image는 queue p95 79 s, 실행 p95 5.6 s입니다.

## 8. 가설 수립과 검증

| ID | 가설 | 검증 방법 | 결과 | 판정 |
|---|---|---|---|---|
| H1 | 동시 실행 시 interactive 지연 증가의 주원인은 우리 서비스의 대기열이 아니라 **diffusion kernel과의 SM time-slicing**이다 | vision `infer_ms`가 `queue_ms`보다 크게 늘어나는지 확인 | vision queue p95 28.4 s, infer p95 162 ms(단독 78 ms). GPU 99.6% | **기각.** SM 점유로 infer는 약 2배 늘지만, 지연의 크기는 대기열 |
| H2 | 이미지 생성이 GPU를 양보하면 LLM TPOT와 vision p95가 단독 수준으로 돌아오고, 대가는 이미지 지연이다 | `mix_opt1` vs `mix_opt2` | LLM TTFT 12.7 → 8.27 s, TPOT 0.137 → 0.133 s. Vision p95 1.46 → 1.84 s. Image p95 81 → 108 s, yield 평균 0.68 s | **부분 채택.** 이미지 대가는 맞고, interactive 지표는 단독(TTFT 0.19 s, vision 0.14 s)까지 돌아오지 않음. Vision 개선의 대부분은 opt1 배치 |
| H3 | admission을 두면 받아들인 요청의 지연이 SLO 안에 머문다 | 용량 1.5배, limit 없음 vs LLM 73 / vision 4 | 받은 요청 p95: LLM 64 → 13 s (TTFT 57 → 4.6 s), vision 58 → 0.36 s. 429는 LLM 422, vision 1301. 제공 요청 기준 달성률 LLM 0.5% → 41%, vision 0% → 19% | **부분 채택.** 꼬리는 줄지만 LLM TTFT 1 s SLO에는 미달 |
| H4 | KV 예산이 동시 시퀀스 상한이다. 작으면 TTFT가 늘고, 크면 다른 모델 VRAM이 없다 | 긴 프롬프트 3k/256, gmu 0.40/0.50/0.60 | 0.40: KV 66,736 토큰, waiting 최대 120, TTFT p95 73.6 s, preempt 19, VRAM 44.5 GiB. 0.50: KV 155,728, waiting 82, TTFT p95 36.8 s, preempt 12, VRAM 47.6 GiB. KV 사용률 둘 다 0.999. 0.60은 LLM health check 실패 | **부분 채택.** 0.40→0.50에서 KV와 TTFT는 가설 방향. 0.60은 다른 모델이 떠 있는 상태에서 LLM이 준비되지 않아 지연 숫자 없음 |
| H5 | 같은 `gpu_memory_utilization`에서 AWQ로 바꿔도 VRAM은 줄지 않고, 아낀 weight가 KV로 간다 | 2026-11-05 NVML GPU 0, 도착률 6.56 req/s, BF16 0.45 / AWQ 0.45 / AWQ 0.25, 각 1회 | 예산 0.45에서 weight 14.25 → 5.20 GiB, KV 110,160 → 271,360 토큰, 엔진 중앙값 21.58 → 20.89 GiB, 카드 피크 34.0 → 33.0 GiB. 예산 0.25는 카드 피크 23.6 GiB, KV 93,856. 11월 2일 GPU 1의 BF16(TTFT p95 0.82 s, VRAM 45.3 GiB)은 외부 점유가 끼어든 다른 실행이라 이 비교의 기준으로 쓰지 않음 | **채택.** 예산을 유지하면 카드는 거의 비지 않고 아낀 weight가 KV로 감. 카드를 비우려면 예산을 내려야 하고, 그때 KV는 BF16보다 작아짐 |
| H6 | Vision은 직렬 처리 때문에 용량이 낮고, dynamic batching으로 용량이 오른다 | 같은 28.7 img/s | 배치 없음: 처리량 25.3/s, p95 8.47 s, queue p95 8.4 s, 달성률 0%, GPU 31%. 배치(평균 3.0): 처리량 28.9/s, p95 0.259 s, 달성률 95%, GPU 29% | **채택** |

## 9. 최적화와 결과 비교

같은 부하(`mix_*`, 같은 seed)에 변경을 **하나씩** 누적 적용했습니다.

| 단계 | 변경 | 기대 효과 | LLM TTFT / TPOT p95 | Vision p95 | Image p95 |
|---|---|---|---|---|---|
| naive | 기본 | 기준선 | 14.3 s / 135 ms | 28.6 s | 83.9 s |
| opt1 | vision dynamic batching (16장 / 4 ms) | vision 처리량 ↑, GPU 점유 횟수 ↓ | 12.7 s / 137 ms | 1.46 s | 81.5 s |
| opt2 | + interactive-first (기아 방지 20 s) | interactive p95 ↓, image 지연 ↑ | 8.27 s / 133 ms | 1.84 s | 108 s |
| opt3 | + image batch 최대 2 | image 처리량 일부 회복 | 7.98 s / 133 ms | 1.24 s | 108 s |

도착률은 세 단계 모두 LLM 4.12 req/s, vision 9.72 img/s, image 0.28 job/s이고 성공률은 1.0입니다. opt3에서 SLO 달성률은 LLM 37%, vision 38%, image 0%입니다. Image 처리량은 로그 기준 naive·opt1 0.17/s에서 opt2·opt3 0.12/s로 줄었습니다. opt3의 이미지 배치가 이 부하에서 p95를 되돌리지는 못했습니다.

2026-11-05 NVML GPU 0에서 같은 4단계를 3회 반복했습니다. 원본은 [`results/mix-repeats-2026-11-05`](../results/mix-repeats-2026-11-05/summary.csv)입니다. 위 표는 11월 2일 1회 측정으로 둡니다. 반복의 절대 지연은 그보다 큽니다. 1회차 naive vision은 n=1,410 중 성공률 0.518이고, 요청 로그에 클라이언트 60초 timeout이 680건입니다. 2·3회차는 성공률 1.0, vision p95 42.5초와 47.4초입니다. 배치를 켠 opt1의 vision p95는 2.12–2.52초라, 대기열이 배치로 줄어든다는 방향은 같습니다. opt2의 LLM TTFT p95는 8.33–10.67초, opt3는 8.72–8.75초입니다. 11월 2일에 8.27초와 7.98초로 보였던 차이는 이 범위 안입니다. opt2·opt3의 image p95는 110.8–111.5초로 세 번 모였습니다.

추가 적용 항목:

- **admission control:** 과부하 대응(§10).
- **OOM 방어:** 입력 해상도 제한, image worker VRAM 상한, OOM 시 batch 분할, VAE tiling(§12).

## 10. Trade-off 분석

| 결정 | 얻는 것 | 잃는 것 | 근거 |
|---|---|---|---|
| interactive-first | LLM TTFT p95 12.7 → 8.27 s, 달성률 0 → 36% | Image p95 81 → 108 s, 달성률 17% → 0, yield 평균 0.68 s. Vision p95는 1.46 → 1.84 s로 약간 증가 | `mix_opt1` vs `mix_opt2` |
| admission control | 받은 요청의 LLM p95 64 → 13 s, vision p95 58 → 0.36 s | LLM 429 422건, vision 429 1,301건. 제공 요청 기준 LLM 달성률 41%에서 멈춤 (TTFT p95 4.6 s) | overload 쌍 |
| vision batching | 같은 28.7 img/s에서 p95 8.47 → 0.26 s, 달성률 0 → 95% | 혼합 부하의 opt1에서 infer p95는 162 → 890 ms. 대기 감소가 더 큼 | `base_vision_*_hi`, `mix_opt1` |
| KV 예산 0.40 → 0.50 | KV 6.7만 → 15.6만 토큰, 긴 문맥 TTFT p95 74 → 37 s | VRAM 피크 44.5 → 47.6 GiB. 0.60은 옆 프로세스와 더하면 카드에 안 들어감 (§12) | `cfg_gmu_*` |
| image lease TTL 15초 | 죽은 worker의 작업을 15초 안에 회수. 강제 종료 실측은 신호 0.005초 → lease 15초 → 재처리 완료 29.2초, 유실 0 | TTL이 복구 29.2초의 약 절반. 더 줄이면 아직 돌고 있는 긴 이미지 작업을 죽은 것으로 보고 다시 넣을 위험이 커짐 | `fault_image_worker_crash` |
| image OOM guard | worker 재시작 0. 정상 768 작업은 장애 시각 6초 뒤에 이미 끝났고, 그 뒤에도 768 배치가 계속됨 | `cuda_oom` 로그는 52.2초. 2048 배치가 프로세스 상한 16.6 GiB에 걸린 뒤 4→2→1로 쪼개며 7번 OOM. 방어가 없으면 탐지(프로세스 종료)는 5.95초지만 재시작 3회 | `image-worker.jsonl`, `fault_oom_*` |
| AWQ, 예산 0.45 유지 | weight 14.25 → 5.20 GiB, KV 110,160 → 271,360 토큰. 같은 실행에서 TTFT p95 2.25 → 0.343 s, TPOT p95 77 → 55 ms, 달성 75% → 99% | 카드 피크 34.0 → 33.0 GiB. 품질 점수 없음. 1회 | 2026-11-05 `cfg_llm_bf16` vs `cfg_llm_awq` |
| AWQ, 예산 0.25 | 카드 피크 23.6 GiB, 엔진 11.47 GiB, TTFT p95 0.325 s, 달성 100% | KV 93,856으로 BF16 0.45보다 작음 | 같은 실행 `cfg_llm_awq_lowmem` |

**비용 관점.** 이번 혼합 부하(용량의 약 50/50/60%)에서는 정책을 모두 켜도 세 SLO가 동시에 성립하지 않습니다. GPU를 나누는 기준은 단독으로 목표를 지키는 구간입니다. LLM 약 4 req/s(knee 8 req/s는 TTFT 1.74 s), vision은 배치 시 약 29 img/s, image 0.3 job/s. 이 합을 한 카드에 실으면 경합이 납니다.

## 11. Model Version / Configuration 변경 영향

긴 프롬프트의 원본은 `results/a6000-full/report/results.md` §5와 `config_gmu.png`입니다. 그 시나리오의 도착률은 3.05 req/s, 출력은 256 토큰입니다. AWQ 세 단계의 원본은 [`results/awq-2026-11-05`](../results/awq-2026-11-05/report/results.md)입니다.

| 변경 | 측정 | 운영 판단 |
|---|---|---|
| gmu 0.40 → 0.50 | KV 66,736 → 155,728 토큰. running 최대 28 → 64, waiting 최대 120 → 82. TTFT p95 73.6 → 36.8 s, TPOT p95 63 → 113 ms. preempt 19 → 12. VRAM 44.5 → 47.6 GiB. KV 사용률 0.999 | 예산을 올리면 긴 문맥의 대기가 줄고 decode는 느려짐. 48 GB에서 0.50은 다른 모델과 공존할 여유가 거의 없음 |
| gmu 0.60 | LLM health check 실패. vision·redis·image worker는 살아 있음 | 세 모델이 올라간 상태에서 0.60은 이번 스택으로 기동하지 못함. 지연 비교는 없음 |
| BF16, gmu 0.45, 짧은 프롬프트 6.6 req/s | TTFT p95 0.82 s, TPOT p95 61 ms, 789 tok/s, KV 111,232, VRAM 45.3 GiB, SLO 달성 97% | 공존 예산 0.45에서 용량의 80% 부하는 TTFT 목표 안. 측정 후반(06:58:54–07:00:24 UTC)에 스택 밖 `python3`가 같은 GPU에서 0.88 GiB에서 12.40 GiB로 늘었음. SM 점유는 기록이 없어, 이 기준점이 간섭을 받지 않았다고 단정할 수 없음 |
| BF16 → AWQ, 예산 0.45 유지 | 2026-11-05 NVML GPU 0, 도착률 6.56 req/s, n=558, 각 1회. weight 14.25 → 5.20 GiB, KV 예약 5.88 → 14.49 GiB, KV 용량 110,160 → 271,360 토큰. 엔진 중앙값 21.58 → 20.89 GiB, 카드 피크 34.0 → 33.0 GiB. TTFT p95 2.25 → 0.343 s, TPOT p95 77 → 55 ms, 6.07 → 6.18 req/s, 777 → 791 tok/s, 달성 75% → 99%. AWQ 성공 557/558. 오류 1건은 gateway `upstream unavailable` | 예산을 유지하면 카드는 거의 비지 않고 아낀 weight가 KV가 됨. 지연 비교의 BF16은 이 실행의 2.25초. 11월 2일 GPU 1의 0.82초는 후반에 외부 프로세스가 12.4 GiB까지 커진 다른 측정 |
| AWQ + 예산 0.25 | 같은 도착률. KV 93,856 토큰(예약 5.01 GiB), 엔진 11.47 GiB, 카드 피크 23.6 GiB. TTFT p95 0.325 s, TPOT p95 55 ms, 6.24 req/s, 798 tok/s, 달성 100% | 예산을 내려야 카드가 비고, KV는 BF16 0.45보다 작아짐. 이 부하의 지연은 예산 0.45 AWQ와 비슷 |
| vLLM 기본값 0.90 | 측정 없음 | `fault_vram_overcommit`이 실행 전에 종료 |

11월 5일 비교가 도는 동안 vision worker 1.71 GiB, image worker 9.14 GiB, 스택 밖 `python` 중앙값 0.64 GiB가 같은 GPU에 올라 있었습니다. 트래픽은 LLM만 넣었습니다. 11월 2일의 약 17 GiB 점유와는 크기가 다릅니다. 품질 점수는 없습니다. 이 호스트의 NVML 6–7은 RTX PRO 5000 Blackwell입니다. `CUDA_DEVICE_ORDER=PCI_BUS_ID`로 NVML 0(A6000, 드라이버 580.178.04)에 고정한 측정입니다. 그 환경 변수가 없으면 CUDA 0이 Blackwell이 되고, 이 PyTorch는 `no kernel image is available for execution on the device`로 vLLM이 죽습니다. `configs/stack.gpu.yaml`에 같은 값을 넣었습니다.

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

A6000 숫자 네 개는 2026-11-05, GPU 2입니다. vLLM을 재시작하지 않는 시나리오만 돌렸고, 12.5분 만에 종료 코드 0이었습니다. CPU mock(`mock-final`, 2026-11-01)은 같은 시나리오의 동작 확인용입니다. 탐지 시각은 신호 이름이 다릅니다. GPU 강제 종료 0.005초는 metric scrape가 끊긴 시각이고, mock 0.91초는 heartbeat TTL입니다. 둘을 속도 비교로 읽으면 안 됩니다.

| 항목 | 강제 종료 mock / GPU | 입력 거절 mock / GPU | OOM 무방어 mock / GPU | OOM worker 방어 mock / GPU |
|---|---|---|---|---|
| 탐지 | 0.91초 / 0.005초 | 0.006초 / 0.013초 | 12.1초 / 5.95초 | 10.3초 / 52.2초 |
| 탐지 신호 | heartbeat / `metrics_down` | `rejected_400` / `rejected_400` | `oom_log` / `metrics_down` | `oom_log` / `cuda_oom` |
| 이후 첫 이미지 성공 | 6.0초 / 29.2초 | 2.0초 / 5.0초 | 2.5초 / 14.2초 | 2.3초 / 6.0초 |
| 유실 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| worker 재시작 | 1 / 1 | 0 / 0 | 3 / 3 | 0 / 0 |
| DLQ | 0 / 0 | 0 / 0 | 4 / 4 | 4 / 4 |

강제 종료의 GPU 흐름은 0.005초(`metrics_down`) → 15초(lease 회수) → 29.2초(재큐잉 작업 완료)입니다. 재시작 1회, 유실 0입니다. lease 15초가 29.2초의 약 절반입니다.

OOM worker 방어의 52.2초는 서비스가 멈춘 시각이 아닙니다. 장애 시각(t=20초) 이후 6초에 768 작업이 끝났고, 52초 뒤에야 2048 배치 4장의 `cuda_oom`이 남았습니다. 로그는 프로세스 상한 16.6 GiB에서 2 GiB 할당이 거절된 기록이고, 그때 GPU 여유는 7.4 GiB였습니다. 이어서 배치를 4→2→1로 나누며 OOM이 7번 났고, 한 장짜리는 DLQ로 갔습니다. 그 사이 worker 재시작은 0이고, OOM이 끝난 뒤 768 배치가 다시 완료됐습니다. 방어가 없으면 프로세스 종료가 5.95초에 보이지만 worker가 3번 죽고, 그때의 할당 시도는 8 GiB입니다. step 번호는 이 로그에 없습니다.

입력 거절은 400 4건이고 worker는 죽지 않았습니다. 네 경우 모두 대화·분석 성공률은 1.0입니다. 분석 p95는 0.78–1.02초입니다.

### 실측 중 발생한 장애: vLLM 예산 0.60

2026-11-02 설정 실험에서 예산을 0.50에서 0.60으로 올려 vLLM을 재시작했습니다. `fault_vram_overcommit`이 넣으려던 상황입니다. 인위적 0.90 주입은 돌리지 않았습니다. 아래 숫자는 `run/logs/llm.log`의 11-02 05:02 이후 기록입니다. 계정 경로는 인용하지 않습니다.

| 단계 | 내용 |
|---|---|
| 상황 | 다른 모델이 떠 있는 GPU에서 `gpu_memory_utilization` 0.50 → 0.60 재시작. 로그의 예산은 47.53 GiB × 0.60 = 28.52 GiB |
| 탐지 | readiness 실패. 같은 OOM이 05:02:11부터 약 25–38초 간격으로 반복. `gpu_memory_utilization (0.60)` 줄이 28번 |
| 분석 | KV를 잡다가 `torch.OutOfMemoryError`. 478 MiB를 요청한 시점의 여유는 376 MiB. 다른 프로세스 5.71 GiB + 15.62 GiB, 이 프로세스 25.82 GiB. 이웃 21.3 GiB와 예산 28.52 GiB의 합은 47.53 GiB를 넘음 |
| 복구 | suite가 05:17에 종료. 이후 실행은 예산 0.45로 GPU 1(BF16)과 GPU 2(장애 4종)에서 기동 |
| 드러난 약점 | 지수 backoff는 있었지만, 프로세스가 30초 넘게 살다 죽으면 backoff를 1초로 되돌렸음. 기동 중 OOM은 그 조건에 들어가 상한 없이 반복 |
| 재발 방지 | ① supervisor가 vLLM `start()` 전에 여유 VRAM과 예산을 비교하고, 부족하면 프로세스를 띄우지 않고 `start_refused` ② health를 통과한 뒤에만 backoff를 리셋하고, 재시작은 8회에서 `restart_gave_up` ③ 예산은 이웃 점유와 더해도 카드 안에 들어야 함. 0.60은 이 조건에서 탈락 |

### 실측 중 발생한 장애: 스택 밖 프로세스

같은 날 이어 돌린 실행(GPU 1, `cfg_llm_awq`)입니다. 예산은 0.45(47.53 GiB × 0.45 = 21.39 GiB)로, ①처럼 설정이 카드보다 큰 경우가 아닙니다. 숫자는 `llm.log` 11-02 07:01–07:15와 `runs/a6000-full/cfg_llm_bf16/metrics.csv`입니다.

| 단계 | 내용 |
|---|---|
| 상황 | BF16 측정 중 스택 밖 pid 1911417(`python3`)이 같은 GPU에 올라옴. metrics.csv는 06:58:54 UTC 0.88 GiB, 07:00:24 12.40 GiB. 이어진 AWQ 재시작의 OOM 메시지에서는 같은 pid가 17.36–17.38 GiB |
| 영향 | AWQ 전환 재시작이 KV 할당에서 OOM. `gpu_memory_utilization (0.45)` 줄이 07:01:09–07:15:46에 26번. 반복된 메시지는 534 MiB 요청, 여유 93.38 MiB. 첫 실패는 236 MiB 요청, 여유 75.31 MiB. 다른 프로세스는 vision 1.71 GiB, image 9.20 GiB, pid 1911417 |
| 탐지 | GPU exporter가 이 pid의 메모리를 `python3`로 기록. 당시 alert는 없었음. 사후에 metrics.csv와 `llm.log`로 원인을 구분 |
| 원인 | vLLM 예산은 총 VRAM 비율이라, 외부 점유로 여유가 줄면 같은 0.45도 기동하지 못함. BF16 엔진 pid 1911531은 metrics에서 `python3.11`이고 OOM 프로세스 목록에 없음. 스택은 내려간 뒤의 일이다 |
| 재발 방지 | ① `start_refused`는 시작 직전 한 시점만 봅니다. ② `ForeignGPUProcess` alert. 프로세스 이름이 `python3.11`이면 우리 엔진과 구분되지 않음. 이름만으로는 부족하고, exporter가 supervisor pid와 대조해야 함 ③ 공유 GPU에서는 측정 시작·종료의 프로세스 목록을 `environment.json`에 남길 것. ③은 아직 코드에 없음 |

①은 첫 시도 전에 거절됩니다. 이전 vLLM이 내려간 뒤의 여유는 약 47.5 − 21.3 = 26.2 GiB이고, 필요한 28.52 GiB보다 작습니다. ②는 재시작 요청(07:00:33) 시점의 외부 점유량이 기록에 없습니다. 마지막 기록은 07:00:24의 12.40 GiB라, 그때 여유가 약 24 GiB면 21.39 GiB 검사는 통과합니다. 확실한 것은 두 번째 시도(07:01:19, 이미 17.36 GiB) 전에는 거절된다는 점입니다. 로딩 중에 다른 사용자가 메모리를 늘리는 경우는 이 검사가 막지 못합니다. 그 경우는 재시작 상한(8회)과 `ForeignGPUProcess` alert가 맡습니다.

LLM을 30초 멈추는 `fault_llm_outage`는 A6000 숫자가 없습니다. mock에서는 유실 0, 탐지 0.90초였습니다.

지표 정의는 그대로입니다. `detected_by`는 장애 시점 이후 처음 관측된 신호와 그 시각입니다. 카운터는 장애 시점 값을 기준으로 증가분만 봅니다. 부하 구간이 끝날 때까지 처리되지 않은 job은 복구 후 다시 조회해 끝까지 추적하고, queue에서 사라진 경우만 `image_lost`로 셉니다.

## 13. 운영 자동화

| 항목 | 구현 | 기대 효과 |
|---|---|---|
| 배포 | Docker Compose + healthcheck + `restart: on-failure` + `init` / native supervisor | 한 명령으로 동일 환경 재현, 자동 복구 |
| 설정 | 정책은 runtime config(Redis, 1초 반영), 재시작이 필요한 값만 env | 무중단 정책 변경, 실험 자동화 |
| 검증 | 실험 suite를 코드로 정의(`bench/suite.py`), 결과·그래프 자동 생성 | 모델이나 설정 변경 전후를 같은 기준으로 비교 |
| CI | GitHub Actions: lint → unit test → compose 검증 → **CPU mock 스택에서 e2e + 장애 주입** | GPU 없이 회귀 검출(작업 유실, 스케줄링 동작) |
| 관측 | Prometheus alert 11종(`ForeignGPUProcess` 포함), Grafana 대시보드, JSON 로그 | 탐지 자동화 |

**개선 방향:** CD 단계에서는 GPU runner에서 `--suite quick`으로 성능 회귀를 점검하고, SLO를 통과할 때만 반영합니다.

## 14. 한계와 개선 방향

- **단일 노드, 단일 Redis:** HA가 없습니다. 운영에서는 Redis Sentinel이나 managed queue, gateway 다중화가 필요하고, in-flight 카운터도 공유 저장소로 옮겨야 합니다.
- **협력적 선점의 한계:** step 사이에서만 양보합니다. 저부하 이미지 p50 2.84 s / 20 step이면 step 하나가 약 140 ms입니다. opt2의 yield 평균은 0.68 s였고, 그 상태에서 LLM TTFT p95는 8.3 s로 1 s 목표 밖에 있습니다. MPS의 SM 비율 제한이나 GPU 분리와 비교 실험이 필요합니다.
- **이번 실측의 구멍:** `fault_llm_outage`와 인위적 `fault_vram_overcommit`(예산 0.90 주입)은 A6000에서 돌리지 않았습니다. 11월 2일 예산 0.60과 AWQ 재시작은 기동 OOM이라 그날의 지연 숫자가 없고, 둘 다 §12의 실측 장애입니다. H5는 11월 5일 같은 카드 비교로 채택했습니다. AWQ 비교는 1회입니다.
- **품질 평가 미실시:** AWQ와 해상도 정책의 품질 영향을 정량화하지 않았습니다. 다음 단계에서 LLM은 소규모 평가셋, 이미지는 CLIP score로 확인할 계획입니다.
- **부하 모델:** 합성 프롬프트와 Poisson 도착은 실제 트래픽의 시간대 패턴이나 길이 분포와 다릅니다. 운영 로그로 재보정해야 합니다.
- **측정 잡음:** 공용 서버의 다른 사용자 작업이 실제로 섞였습니다. `cfg_llm_bf16`(GPU 1) 후반, 06:58:54–07:00:24 UTC에 스택 밖 `python3`(pid 1911417)가 0.88 GiB에서 12.40 GiB까지 늘었고, 직후 AWQ 재시작 로그에서는 17.38 GiB였습니다. 이 프로세스가 SM을 얼마나 썼는지는 NVML 메모리 기록만으로는 알 수 없습니다. 그래서 11월 2일 BF16 기준점(TTFT p95 0.82초, TPOT 61 ms, 달성 97%)이 간섭을 받지 않았다고 배제하지 못합니다. 혼합 4단계는 11월 5일 3회로 범위를 적었습니다(§9). AWQ 비교와 그 밖의 시나리오는 1회입니다.
- **Tracing:** 단계별 시간은 응답과 로그로 수집했습니다. OpenTelemetry로 확장하면 GPU kernel 수준(Nsight)과 연결해 볼 수 있습니다.
- **Autoscaling:** GPU 1장 전제라 수평 확장 정책(queue 길이 기반 worker 증설, GPU 증설 기준)은 설계만 했습니다.

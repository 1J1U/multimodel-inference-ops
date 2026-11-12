# 실험 결과

| 폴더 | 내용 |
|---|---|
| `a6000-full/report/results.md` | 2026-11-02 본 실험과 11월 5일 장애 4종. Coverage 절에 아직 숫자 없는 시나리오를 적었습니다 |
| `awq-2026-11-05/report/results.md` | 2026-11-05 NVML GPU 0, BF16 0.45 / AWQ 0.45 / AWQ 0.25. 표 위 GPU 줄은 harness가 nvidia-smi 마지막 행만 찍은 것이고, 측정 카드는 A6000입니다 |
| `mix-repeats-2026-11-05/summary.csv` | 같은 날 혼합 4단계 3회. 11월 2일 표의 대체가 아니라 범위입니다 |
| `mock-final/report/results.md` | 2026-11-01 CPU mock. GPU 없음. 장애 시나리오의 동작 확인용이며 지연 절대값은 A6000과 비교하지 않습니다 |
| `a6000-full/environment.json` | GPU, driver, git commit, 실행 시각 |
| `a6000-full/caps.json` | baseline에서 계산한 workload별 용량(knee) |
| `runs/a6000-full/<scenario>/` | 시나리오별 raw CSV. `runs/`는 git에 올리지 않습니다 |

다시 분석하려면 `python -m bench.analyze results/a6000-full`를 실행하세요.

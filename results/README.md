# 실험 결과

| 폴더 | 내용 |
|---|---|
| `a6000-full/report/results.md` | 2026-11-02 본 실험(baseline, 혼합 부하, 과부하, 메모리 예산)과 11월 5일 장애 4종 |
| `awq-2026-11-05/report/results.md` | 2026-11-05 BF16과 AWQ 비교 (BF16 0.45, AWQ 0.45, AWQ 0.25). 표 위의 GPU 이름은 `nvidia-smi` 마지막 행이 찍힌 것이고, 측정한 카드는 A6000 |
| `mix-repeats-2026-11-05/summary.csv` | 2026-11-05 혼합 부하 4단계 3회 반복 |
| `mock-final/report/results.md` | 2026-11-01 CPU mock 실행. 장애 시나리오의 동작 확인용 |
| `a6000-full/environment.json` | GPU, driver, git commit, 실행 시각 |
| `a6000-full/caps.json` | baseline에서 계산한 workload별 용량(knee) |

시나리오별 raw CSV(`runs/`)는 용량이 커서 저장소에 올리지 않았습니다. 분석을 다시 하려면 `python -m bench.analyze results/a6000-full`을 실행합니다.

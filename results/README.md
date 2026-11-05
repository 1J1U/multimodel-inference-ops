# 실험 결과

| 폴더 | 내용 |
|---|---|
| `a6000-full/report/results.md` | 측정된 시나리오의 표·그래프. 끝의 Coverage 절에 미측정 시나리오를 적었습니다 |
| `mock-final/report/results.md` | 2026-11-01 CPU mock. GPU 없음. 장애 시나리오의 동작 확인용이며 지연 절대값은 A6000과 비교하지 않습니다 |
| `a6000-full/environment.json` | GPU, driver, git commit, 실행 시각 |
| `a6000-full/caps.json` | baseline에서 계산한 workload별 용량(knee) |
| `runs/a6000-full/<scenario>/` | 시나리오별 raw CSV. `runs/`는 git에 올리지 않습니다 |

다시 분석하려면 `python -m bench.analyze results/a6000-full`를 실행하세요.

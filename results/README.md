# 실험 결과

| 폴더 | 내용 |
|---|---|
| `a6000-full/report/results.md` | 전체 suite의 표와 그래프 (Technical Report가 인용하는 원본) |
| `a6000-full/<scenario>/` | 시나리오별 raw data: `requests.csv`, `metrics.csv`, `events.jsonl`, `scenario.json` |
| `a6000-full/environment.json` | GPU, driver, git commit, 실행 시각 |
| `a6000-full/caps.json` | baseline에서 계산한 workload별 용량(knee) |

다시 분석하려면 `python -m bench.analyze results/a6000-full`를 실행하세요.

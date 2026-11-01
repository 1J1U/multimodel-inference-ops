import pandas as pd
import pytest

from bench import stats, suite
from bench.run import resolve
from mmserve.common import runtime_config as rc
from mmserve.ops.supervisor import expand


def test_runtime_config_roundtrip(r):
    cfg = rc.RuntimeConfig(r, ttl=0)
    assert cfg.get("vision.max_batch") == 1
    rc.set_values(r, {"vision.max_batch": "16", "vision.max_wait_ms": 4})
    assert cfg.get("vision.max_batch") == 16 and cfg.get("vision.max_wait_ms") == 4.0
    with pytest.raises(KeyError):
        rc.set_values(r, {"no.such.key": 1})
    rc.reset(r)
    assert cfg.refresh()["vision.max_batch"] == 1


def test_resolve_expressions():
    caps = {"llm": {"cap": 8, "conc": 10}, "vision": {"cap": 40, "conc": 2}}
    assert resolve("0.5*cap.llm", caps) == 4
    assert resolve("conc.llm", caps) == 12
    assert resolve("conc.vision", caps) == 4  # floor
    assert resolve(3, caps) == 3


def _pt(rate, thr, p95):
    return {"n": 100, "rate": rate, "offered_rps": rate, "throughput_rps": thr, "lat_p95": p95, "lat_p50": p95 / 2}


def test_capacity_knee():
    pts = [_pt(1, 1, 1.0), _pt(2, 2, 1.2), _pt(4, 3.9, 2.5), _pt(8, 5.0, 9.0)]
    c = stats.capacity(pts, "llm")
    assert c["cap"] == 4 and c["conc"] == pytest.approx(5.0)
    assert stats.saturated(pts[-1], 1.0) and not stats.saturated(pts[1], 1.0)


def test_workload_summary_counts_and_window():
    df = pd.DataFrame([
        {"workload": "vision", "t_send": 1, "t_end": 1.1, "latency_s": 0.1, "status": "ok", "queue_ms": 1,
         "infer_ms": 20, "batch_size": 1},
        {"workload": "vision", "t_send": 6, "t_end": 6.2, "latency_s": 0.2, "status": "ok", "queue_ms": 1,
         "infer_ms": 20, "batch_size": 1},
        {"workload": "vision", "t_send": 7, "t_end": 7.0, "latency_s": 0.01, "status": "rejected", "queue_ms": None,
         "infer_ms": None, "batch_size": None},
    ])
    s = stats.workload_summary(df, "vision", duration_s=10, warmup_s=5)
    assert s["n"] == 2 and s["ok"] == 1 and s["rejected"] == 1
    assert s["throughput_rps"] == pytest.approx(1 / 5)
    assert s["slo_attainment"] == pytest.approx(0.5)


def test_suite_names_unique():
    names = [s["name"] for s in suite.build()]
    assert len(names) == len(set(names))


def test_env_expansion():
    env = {"A": "1"}
    assert expand("x ${A} ${B:-2} ${C:-}", env) == "x 1 2 "

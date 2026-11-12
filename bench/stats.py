"""Shared statistics helpers (used by the runner for capacity calibration and by analysis)."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

SLO_DEFAULT = {
    # see docs/TECHNICAL_REPORT.md section 5 for the rationale of each target
    "llm": {"ttft_p95_s": 1.0, "tpot_p95_s": 0.10},
    "vision": {"latency_p95_s": 0.25},
    "image": {"latency_p95_s": 30.0},
    "error_rate_max": 0.01,
}


def pct(x: pd.Series | list, q: float) -> float | None:
    s = pd.Series(x).dropna()
    if s.empty:
        return None
    return float(np.percentile(s, q))


def workload_summary(df: pd.DataFrame, workload: str, duration_s: float, warmup_s: float = 0.0,
                     slo: dict | None = None) -> dict[str, Any]:
    slo = slo or SLO_DEFAULT
    all_w = df[df["workload"] == workload]
    d = all_w[all_w["t_send"] >= warmup_s]
    n = len(d)
    if n == 0:
        return {"workload": workload, "n": 0}
    ok = d[d["status"] == "ok"]
    window = max(1e-9, duration_s - warmup_s)
    # departure rate inside the measurement window (falls below the arrival rate when saturated)
    done_in_window = all_w[(all_w["status"] == "ok") & (all_w["t_end"] >= warmup_s) & (all_w["t_end"] <= duration_s)]
    out: dict[str, Any] = {
        "workload": workload, "n": n, "ok": len(ok),
        "rejected": int((d["status"] == "rejected").sum()),
        "unavailable": int((d["status"] == "unavailable").sum()),
        "bad_request": int((d["status"] == "bad_request").sum()),
        "errors": int(d["status"].isin(["error", "timeout", "failed", "incomplete"]).sum()),
        "success_rate": len(ok) / n,
        "offered_rps": n / window,
        "throughput_rps": len(done_in_window) / window,
        "lat_p50": pct(ok["latency_s"], 50), "lat_p95": pct(ok["latency_s"], 95), "lat_p99": pct(ok["latency_s"], 99),
    }
    if workload == "llm":
        out.update(ttft_p50=pct(ok["ttft_s"], 50), ttft_p95=pct(ok["ttft_s"], 95), ttft_p99=pct(ok["ttft_s"], 99),
                   tpot_p50=pct(ok["tpot_s"], 50), tpot_p95=pct(ok["tpot_s"], 95),
                   tokens_per_s=float(done_in_window["out_tokens"].sum()) / window)
        good = ok[(ok["ttft_s"] <= slo["llm"]["ttft_p95_s"]) & (ok["tpot_s"] <= slo["llm"]["tpot_p95_s"])]
    elif workload == "vision":
        out.update(queue_ms_p95=pct(ok["queue_ms"], 95), infer_ms_p50=pct(ok["infer_ms"], 50),
                   infer_ms_p95=pct(ok["infer_ms"], 95), batch_mean=float(ok["batch_size"].mean()) if len(ok) else None)
        good = ok[ok["latency_s"] <= slo["vision"]["latency_p95_s"]]
    else:
        out.update(queue_wait_p50=pct(ok["queue_wait_s"], 50), queue_wait_p95=pct(ok["queue_wait_s"], 95),
                   infer_p50=pct(ok["infer_s"], 50), infer_p95=pct(ok["infer_s"], 95),
                   yield_mean=float(ok["yield_s"].mean()) if len(ok) else None,
                   requeued=int((d["requeues"].fillna(0) > 0).sum()) if "requeues" in d else 0)
        good = ok[ok["latency_s"] <= slo["image"]["latency_p95_s"]]
    # SLO attainment: share of *all offered* requests that succeeded within target
    out["slo_attainment"] = len(good) / n
    return out


def capacity(points: list[dict[str, Any]], workload: str) -> dict[str, float]:
    """Knee of a rate sweep: highest offered rate whose throughput keeps up (>=90%)
    and whose p95 latency stays within 3x the low-load p95 (i.e. before queueing explodes).

    Returns cap (req/s), and conc = typical in-flight requests at the knee
    (Little's law L = lambda * W, with W = median latency at the knee), used to size admission limits.
    """
    pts = sorted([p for p in points if p.get("n")], key=lambda p: p["rate"])
    if not pts:
        return {}
    key = "lat_p95"
    base = pts[0].get(key) or math.inf
    best = pts[0]
    for p in pts:
        lat = p.get(key)
        if lat is None:
            continue
        if p["throughput_rps"] >= 0.9 * p["offered_rps"] and lat <= 3.0 * base:
            best = p
    cap = float(best["rate"])
    conc = max(1.0, cap * (best.get("lat_p50") or 1.0))
    return {"cap": cap, "conc": conc, "low_load_p95": base, "knee_p95": best.get(key),
            "max_throughput": max(p["throughput_rps"] for p in pts)}


def saturated(p: dict[str, Any], base_p95: float | None) -> bool:
    """A sweep point far beyond the knee: stop sweeping higher rates for this workload."""
    if not p.get("n"):
        return False
    if p["throughput_rps"] < 0.75 * p["offered_rps"]:
        return True
    return bool(base_p95 and p.get("lat_p95") and p["lat_p95"] > 6.0 * base_p95)

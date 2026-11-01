"""Turn raw experiment output into tables and figures for the technical report.

    python -m bench.analyze runs/a6000            # writes runs/a6000/report/{results.md,summary.csv,*.png}

Figures follow simple rules: one y-axis per panel (multiple measures -> stacked
panels sharing the time axis), fixed colour per entity across all figures,
SLO targets drawn as dashed neutral lines.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import stats  # noqa: E402

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a897f", "#e4e3dd"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
WL_COLOR = {"llm": SERIES[0], "vision": SERIES[1], "image": SERIES[2]}
WL_NAME = {"llm": "LLM", "vision": "Vision", "image": "Image gen"}

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 160, "font.size": 9.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0, "legend.frameon": False,
    "axes.titleweight": "bold", "axes.titlesize": 10.5, "axes.titlecolor": INK,
})


# ------------------------------------------------------------------ loading
class Scenario:
    def __init__(self, d: Path):
        self.dir = d
        self.meta = json.loads((d / "scenario.json").read_text())
        self.name = self.meta["name"]
        self.phase = self.meta["phase"]
        self.t0 = float(self.meta["t0"])
        self.duration = float(self.meta["duration_s"])
        self.warmup = float(self.meta.get("warmup_s", 0))
        self.req = pd.read_csv(d / "requests.csv") if (d / "requests.csv").stat().st_size > 1 else pd.DataFrame()
        mp = d / "metrics.csv"
        self.m = pd.read_csv(mp) if mp.exists() else pd.DataFrame(columns=["ts", "source", "metric", "labels", "value"])
        if len(self.m):
            self.m["t"] = self.m["ts"] - self.t0
        self.events = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines()] \
            if (d / "events.jsonl").exists() else []

    def summary(self, w: str) -> dict[str, Any]:
        if self.req.empty or "workload" not in self.req:
            return {"workload": w, "n": 0}
        return stats.workload_summary(self.req, w, self.duration, self.warmup)

    def series(self, metric: str, source: str | None = None, label: dict | None = None, agg: str = "sum") -> pd.Series:
        m = self.m[self.m["metric"] == metric]
        if source:
            m = m[m["source"] == source]
        if label:
            for k, v in label.items():
                m = m[m["labels"].str.contains(f'"{k}": "{v}"', regex=False)]
        if m.empty:
            return pd.Series(dtype=float)
        return m.groupby("t")["value"].agg(agg)

    def gpu_stats(self) -> dict[str, float | None]:
        u = self.series("gpu_utilization_percent", "gpu", agg="mean")
        mem = self.series("gpu_memory_used_bytes", "gpu")
        u = u[(u.index >= self.warmup) & (u.index <= self.duration)]
        return {"gpu_util_mean": float(u.mean()) if len(u) else None,
                "vram_peak_gb": float(mem.max()) / 2**30 if len(mem) else None}

    def event_t(self, kind: str) -> list[float]:
        return [e["ts"] - self.t0 for e in self.events if e.get("kind") == kind]


def load(run: Path) -> dict[str, Scenario]:
    out = {}
    for d in sorted(run.iterdir()):
        if d.is_dir() and (d / "scenario.json").exists():
            try:
                out[d.name] = Scenario(d)
            except (OSError, ValueError, KeyError) as e:
                print(f"skip {d}: {e}")
    return out


def fmt(v: Any, digits: int = 3, scale: float = 1.0, suffix: str = "") -> str:
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return "–"
    if isinstance(v, (int, np.integer)):
        return f"{v}{suffix}"
    return f"{v * scale:.{digits}g}{suffix}"


def md_table(rows: list[dict], cols: list[tuple[str, str, Any]]) -> str:
    head = "| " + " | ".join(c[1] for c in cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    body = ""
    for r in rows:
        body += "| " + " | ".join(c[2](r) if callable(c[2]) else fmt(r.get(c[0])) for c in cols) + " |\n"
    return head + body


# ------------------------------------------------------------------ figures
def fig_baseline(S: dict[str, Scenario], out: Path, caps: dict) -> list[str]:
    files = []
    for w, unit in (("llm", "req/s"), ("vision", "img/s"), ("image", "jobs/s")):
        pts = []
        for sc in S.values():
            sw = sc.meta.get("sweep")
            if sw and sw[0] == w:
                s = sc.summary(w)
                s["rate"] = float(sw[1])
                pts.append(s)
        pts = sorted([p for p in pts if p.get("n")], key=lambda p: p["rate"])
        if not pts:
            continue
        rates = [p["rate"] for p in pts]
        panels = [("lat_p50", "p50 latency (s)"), ("lat_p95", "p95 latency (s)")]
        if w == "llm":
            panels = [("ttft_p95", "TTFT p95 (s)"), ("tpot_p95", "TPOT p95 (s)")]
        fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.0))
        for i, (k, lab) in enumerate(panels):
            ax[i].plot(rates, [p.get(k) for p in pts], marker="o", ms=5, color=WL_COLOR[w])
            ax[i].set_xlabel(f"offered load ({unit})")
            ax[i].set_title(lab, loc="left")
            slo = {("llm", "ttft_p95"): stats.SLO_DEFAULT["llm"]["ttft_p95_s"],
                   ("llm", "tpot_p95"): stats.SLO_DEFAULT["llm"]["tpot_p95_s"],
                   ("vision", "lat_p95"): stats.SLO_DEFAULT["vision"]["latency_p95_s"],
                   ("image", "lat_p95"): stats.SLO_DEFAULT["image"]["latency_p95_s"]}.get((w, k))
            if slo:
                ax[i].axhline(slo, ls="--", lw=1, color=MUTED)
                ax[i].annotate("SLO", (rates[0], slo), xytext=(2, 3), textcoords="offset points", color=MUTED,
                               fontsize=8)
            ax[i].set_ylim(bottom=0)
        ax[2].plot(rates, rates, ls=":", lw=1, color=MUTED)
        ax[2].plot(rates, [p["throughput_rps"] for p in pts], marker="o", ms=5, color=WL_COLOR[w])
        ax[2].set_title(f"achieved throughput ({unit})", loc="left")
        ax[2].set_xlabel(f"offered load ({unit})")
        if w in caps:
            for a in ax:
                a.axvline(caps[w]["cap"], color=INK2, lw=1, ls="-.")
            ax[2].annotate(f"knee = {caps[w]['cap']:g}", (caps[w]["cap"], 0), xytext=(4, 6),
                           textcoords="offset points", fontsize=8, color=INK2)
        fig.suptitle(f"Baseline (isolated): {WL_NAME[w]}", x=0.01, ha="left", fontweight="bold", color=INK)
        fig.tight_layout()
        f = f"baseline_{w}.png"
        fig.savefig(out / f)
        plt.close(fig)
        files.append(f)
    return files


def _isolated_ref(S: dict[str, Scenario], w: str, rate: float) -> dict | None:
    best, bd = None, 1e9
    for sc in S.values():
        sw = sc.meta.get("sweep")
        if sw and sw[0] == w and abs(float(sw[1]) - rate) < bd:
            best, bd = sc, abs(float(sw[1]) - rate)
    return best.summary(w) | {"scenario": best.name} if best else None


def fig_policies(S: dict[str, Scenario], names: list[str], out: Path, fname: str, title: str) -> str | None:
    names = [n for n in names if n in S]
    if not names:
        return None
    short = {"mix_naive": "naive", "mix_opt1_vision_batching": "+vision\nbatching",
             "mix_opt2_interactive_first": "+interactive\nfirst", "mix_opt3_image_batch2": "+image\nbatch 2",
             "overload_no_admission": "no\nadmission", "overload_admission": "admission\nlimits"}
    labels = [short.get(n, n) for n in names]
    metrics = [("llm", "ttft_p95", "LLM TTFT p95 (s)", stats.SLO_DEFAULT["llm"]["ttft_p95_s"]),
               ("llm", "tpot_p95", "LLM TPOT p95 (s)", stats.SLO_DEFAULT["llm"]["tpot_p95_s"]),
               ("vision", "lat_p95", "Vision p95 (s)", stats.SLO_DEFAULT["vision"]["latency_p95_s"]),
               ("image", "lat_p95", "Image job p95 (s)", stats.SLO_DEFAULT["image"]["latency_p95_s"]),
               ("image", "throughput_rps", "Image throughput (jobs/s)", None)]
    fig, ax = plt.subplots(1, len(metrics), figsize=(13, 3.1))
    for i, (w, k, lab, slo) in enumerate(metrics):
        vals = [S[n].summary(w).get(k) or 0 for n in names]
        ax[i].bar(range(len(names)), vals, color=[SERIES[j % len(SERIES)] for j in range(len(names))], width=0.65)
        ax[i].set_xticks(range(len(names)), labels, fontsize=7.5)
        ax[i].set_title(lab, loc="left", fontsize=9.5)
        ax[i].grid(axis="x", visible=False)
        for j, v in enumerate(vals):
            ax[i].annotate(f"{v:.3g}", (j, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7.5,
                           color=INK2)
        if slo:
            ax[i].axhline(slo, ls="--", lw=1, color=MUTED)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out / fname)
    plt.close(fig)
    return fname


def fig_timeline(sc: Scenario, out: Path) -> str:
    panels = []
    req = sc.req if not sc.req.empty else pd.DataFrame(columns=["workload", "t_end", "latency_s", "status"])

    def rolling_p95(w: str, col: str = "latency_s") -> pd.Series:
        d = req[(req["workload"] == w) & (req["status"] == "ok")].sort_values("t_end")
        if d.empty:
            return pd.Series(dtype=float)
        s = d.set_index(pd.to_timedelta(d["t_end"], unit="s"))[col].rolling("10s").quantile(0.95)
        s.index = s.index.total_seconds()
        return s

    panels.append(("GPU SM utilisation (%)", [("util", sc.series("gpu_utilization_percent", "gpu", agg="mean"),
                                               INK2)], (0, 105)))
    vram = sc.series("gpu_memory_used_bytes", "gpu") / 2**30
    panels.append(("GPU memory used (GiB)", [("used", vram, INK2)], None))
    llm_run = sc.series("vllm:num_requests_running", "llm")
    llm_wait = sc.series("vllm:num_requests_waiting", "llm")
    vq = sc.series("vision_queue_depth", "vision")
    panels.append(("Queues / in-flight", [("LLM running", llm_run, SERIES[0]), ("LLM waiting", llm_wait, SERIES[6]),
                                          ("vision queue", vq, SERIES[1]),
                                          ("image queued", sc.series("gw_image_queue", "gateway",
                                                                     {"state": "queued"}), SERIES[2])], None))
    panels.append(("Image worker", [("busy", sc.series("image_worker_busy", "image"), SERIES[2]),
                                    ("pressure level (0-2)", sc.series("gw_pressure_level", "gateway"), SERIES[3]),
                                    ("workers alive", sc.series("gw_image_workers_alive", "gateway"), INK2)],
                   (-0.1, 2.3)))
    panels.append(("Rolling p95 latency, 10 s window (s, log)", [
        ("LLM TTFT", rolling_p95("llm", "ttft_s"), SERIES[0]), ("vision", rolling_p95("vision"), SERIES[1]),
        ("image job", rolling_p95("image"), SERIES[2])], "log"))
    fig, ax = plt.subplots(len(panels), 1, figsize=(10, 1.75 * len(panels)), sharex=True)
    for a, (title, lines, ylim) in zip(ax, panels):
        for lab, s, c in lines:
            if s is not None and len(s):
                a.plot(s.index, s.values, label=lab, color=c, lw=1.6, drawstyle="steps-post" if "level" in lab
                       or "alive" in lab or "busy" in lab else "default")
        a.set_title(title, loc="left", fontsize=9)
        if ylim == "log":
            a.set_yscale("log")
        elif ylim:
            a.set_ylim(*ylim)
        if len(lines) > 1:
            a.legend(loc="upper right", fontsize=7.5, ncol=4)
        for t in sc.event_t("load_start"):
            a.axvline(t, color=MUTED, lw=0.8)
        for e in sc.events:
            if str(e.get("kind", "")).startswith("action_"):
                a.axvline(e["ts"] - sc.t0, color=SERIES[7], lw=1.2, ls="--")
    ax[-1].set_xlabel("time since load start (s)  (grey line = load start, red dashed = injected action)")
    t_max = sc.duration
    if not req.empty:
        t_max = max(t_max, float(req["t_end"].max()))
    if len(sc.m):
        t_max = max(t_max, float(sc.m["t"].max()))
    # one label per burst of actions (pre/post actions come in quick succession and would overlap)
    groups: list[list[dict]] = []
    for e in sorted((e for e in sc.events if str(e.get("kind", "")).startswith("action_")), key=lambda e: e["ts"]):
        if groups and e["ts"] - groups[-1][-1]["ts"] < 3.0:
            groups[-1].append(e)
        else:
            groups.append([e])
    for g in groups:
        t = g[0]["ts"] - sc.t0
        label = " → ".join(f"{e['kind'][7:]} {e.get('service', '')}" for e in g)
        right = t > 0.6 * (t_max + 2)
        ax[0].annotate(label, (t, 100), xytext=(-3 if right else 3, -10), textcoords="offset points",
                       fontsize=7.5, color=SERIES[7], ha="right" if right else "left",
                       bbox={"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85})
    ax[-1].set_xlim(-2, t_max + 2)
    ax[0].axvspan(sc.duration, t_max + 2, color="#f1f0ec", zorder=0)
    ax[0].annotate("drain", (sc.duration, 5), xytext=(3, 0), textcoords="offset points", fontsize=7.5, color=MUTED)
    fig.suptitle(f"{sc.name}: {sc.meta.get('description', '')}", x=0.01, ha="left", fontsize=9.5,
                 fontweight="bold", color=INK)
    fig.tight_layout()
    f = f"timeline_{sc.name}.png"
    fig.savefig(out / f)
    plt.close(fig)
    return f


def fig_vision_breakdown(S: dict[str, Scenario], names: list[str], out: Path) -> str | None:
    names = [n for n in names if n in S and not S[n].req.empty]
    if not names:
        return None
    rows = []
    for n in names:
        d = S[n].req
        d = d[(d["workload"] == "vision") & (d["status"] == "ok") & (d["t_send"] >= S[n].warmup)]
        if d.empty:
            continue
        q = float(np.percentile(d["queue_ms"].dropna(), 95)) if d["queue_ms"].notna().any() else 0
        inf = float(np.percentile(d["infer_ms"].dropna(), 95)) if d["infer_ms"].notna().any() else 0
        tot = float(np.percentile(d["latency_s"], 95)) * 1000
        rows.append((n, q, inf, max(0.0, tot - q - inf)))
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(8, 0.5 + 0.45 * len(rows)))
    y = np.arange(len(rows))
    left = np.zeros(len(rows))
    for j, (lab, col) in enumerate((("queue wait (p95)", SERIES[3]), ("GPU forward (p95)", SERIES[1]),
                                    ("network+gateway (rest of p95)", "#c3c2b7"))):
        v = np.array([r[j + 1] for r in rows])
        ax.barh(y, v, left=left, color=col, label=lab, height=0.6, edgecolor="white", linewidth=1)
        left += v
    ax.set_yticks(y, [r[0] for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("milliseconds (components are p95s, shown stacked for comparison)")
    ax.legend(loc="lower right", fontsize=7.5)
    ax.set_title("Where vision latency goes (H1)", loc="left")
    fig.tight_layout()
    f = "vision_breakdown.png"
    fig.savefig(out / f)
    plt.close(fig)
    return f


def fig_gmu(S: dict[str, Scenario], out: Path) -> tuple[str | None, list[dict]]:
    names = sorted([n for n in S if n.startswith("cfg_gmu_")])
    rows = []
    for n in names:
        sc = S[n]
        s = sc.summary("llm")
        wait = sc.series("vllm:num_requests_waiting", "llm")
        run = sc.series("vllm:num_requests_running", "llm")
        kv = sc.series("vllm:kv_cache_usage_perc", "llm")
        if kv.empty:
            kv = sc.series("vllm:gpu_cache_usage_perc", "llm")
        pre = sc.series("vllm:num_preemptions_total", "llm")
        blocks = None
        ci = sc.m[sc.m["metric"] == "vllm:cache_config_info"]
        if len(ci):
            lab = json.loads(ci.iloc[0]["labels"])
            try:
                blocks = int(lab.get("num_gpu_blocks")) * int(lab.get("block_size", 16))
            except (TypeError, ValueError):
                blocks = None
        rows.append({"scenario": n, "gmu": float(n.split("_")[-1]), "ttft_p95": s.get("ttft_p95"),
                     "tpot_p95": s.get("tpot_p95"), "tokens_per_s": s.get("tokens_per_s"),
                     "running_max": float(run.max()) if len(run) else None,
                     "waiting_max": float(wait.max()) if len(wait) else None,
                     "kv_usage_max": float(kv.max()) if len(kv) else None,
                     "preemptions": float(pre.max() - pre.min()) if len(pre) else None,
                     "kv_tokens": blocks, **sc.gpu_stats()})
    if not rows:
        return None, rows
    x = [r["gmu"] for r in rows]
    panels = [("ttft_p95", "TTFT p95 (s)"), ("running_max", "max running sequences"),
              ("waiting_max", "max waiting requests"), ("vram_peak_gb", "GPU memory peak (GiB)")]
    fig, ax = plt.subplots(1, 4, figsize=(12, 2.8))
    for a, (k, lab) in zip(ax, panels):
        a.plot(x, [r.get(k) or 0 for r in rows], marker="o", ms=5, color=SERIES[0])
        a.set_title(lab, loc="left", fontsize=9.5)
        a.set_xlabel("gpu_memory_utilization")
        a.set_ylim(bottom=0)
    fig.suptitle("vLLM memory budget vs. long-prompt load (H4)", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    f = "config_gmu.png"
    fig.savefig(out / f)
    plt.close(fig)
    return f, rows


def _first_after(series: pd.Series, t: float, cond) -> float | None:
    s = series[series.index > t]
    hit = s[cond(s)]
    return float(hit.index[0] - t) if len(hit) else None


def _oversized_at(sc: Scenario) -> float | None:
    ov = sc.meta.get("load", {}).get("image", {}).get("params", {}).get("oversized")
    return float(min(ov["at"])) if ov and ov.get("at") else None


def fault_metrics(sc: Scenario, recs: list[tuple[float, str, str]] | None = None) -> dict[str, Any]:
    """Detection / recovery / loss numbers for one fault scenario (None = not applicable / not observed)."""
    out: dict[str, Any] = {"scenario": sc.name}
    lo, hi = _window(sc)
    oom_logs = sorted(ts - sc.t0 for ts, svc, ev in (recs or []) if ev == "cuda_oom" and lo <= ts <= hi)
    acts = [e for e in sc.events if str(e.get("kind", "")).startswith("action_")
            and e.get("kind") not in ("action_restart_env",)]
    req = sc.req if not sc.req.empty else pd.DataFrame(columns=["workload", "status", "t_send", "t_end"])
    img = req[req["workload"] == "image"]
    llm = req[req["workload"] == "llm"]
    t_f = (acts[0]["ts"] - sc.t0) if acts else _oversized_at(sc)  # OOM scenarios: the poison input arrives
    if t_f is not None and t_f < 0:  # fault applied before the load window (pre-actions)
        t_f = 0.0
    out["fault_at_s"] = t_f
    if t_f is not None:
        def inc(metric: str, source: str) -> pd.Series:  # counter increase since the fault
            ser = sc.series(metric, source)
            if ser.empty:
                return ser
            before = ser[ser.index <= t_f]
            return ser - (float(before.iloc[-1]) if len(before) else 0.0)  # counter absent before = 0
        image_fault = any(a.get("service") == "image" for a in acts) or "oom" in sc.name or "vram" in sc.name
        llm_fault = any(a.get("service") == "llm" for a in acts)
        sig = {}
        if image_fault:
            sig["heartbeat_lost"] = _first_after(sc.series("gw_image_workers_alive", "gateway"), t_f, lambda x: x < 1)
            sig["metrics_down"] = _first_after(sc.series("scrape_up", "image"), t_f, lambda x: x < 1)
            sig["lease_reaped"] = _first_after(inc("gw_reaped_total", "gateway"), t_f, lambda x: x > 0)
            sig["oom_counter"] = _first_after(inc("image_oom_total", "image"), t_f, lambda x: x > 0)
            # an unhandled OOM kills the process before Prometheus scrapes the counter -> the log is the evidence
            sig["oom_log"] = next((t - t_f for t in oom_logs if t >= t_f), None)
            bad = img[(img["status"] == "bad_request") & (img["t_end"] >= t_f)] if len(img) else img
            sig["rejected_400"] = float(bad["t_end"].min() - t_f) if len(bad) else None
            sig["dead_lettered"] = _first_after(sc.series("gw_image_queue", "gateway", {"state": "dlq"}), t_f,
                                                lambda x: x > 0)
        if llm_fault:
            sig["circuit_open"] = _first_after(sc.series("gw_circuit_state", "gateway", {"backend": "llm"}), t_f,
                                               lambda x: x == 1)
            sig["llm_metrics_down"] = _first_after(sc.series("scrape_up", "llm"), t_f, lambda x: x < 1)
        seen = {k: v for k, v in sig.items() if v is not None}
        out["detected_by"] = ", ".join(f"{k}@{v:.1f}s" for k, v in sorted(seen.items(), key=lambda kv: kv[1])) or None
        out["detect_s"] = min(seen.values()) if seen else None
        ok_img_after = img[(img["status"] == "ok") & (img["t_end"] > t_f)]
        out["first_image_ok_after_s"] = float(ok_img_after["t_end"].min() - t_f) if len(ok_img_after) else None
        if "requeues" in img:
            rq = img[(img["requeues"].fillna(0) > 0) & (img["status"] == "ok")]
            out["requeued_jobs_done_after_s"] = float(rq["t_end"].max() - t_f) if len(rq) else None
    if len(img):
        out["image_submitted"] = len(img)
        out["image_ok"] = int((img["status"] == "ok").sum())
        out["image_rejected_400"] = int((img["status"] == "bad_request").sum())
        out["image_failed_dlq"] = int((img["status"] == "failed").sum())
        inc_ = img[img["status"] == "incomplete"]
        out["image_pending_at_window_end"] = len(inc_)
        post = sc.meta.get("post_recovery") or {}
        if post.get("checked"):
            out["image_done_after_recovery"] = post.get("done", 0)
            if post.get("done", 0) == post["checked"]:
                out["image_backlog_drained_after_recovery_s"] = post.get("waited_s")
            out["image_lost"] = post.get("missing", 0) + post.get("unknown", 0)
        else:  # no post-recovery check: count unresolved jobs conservatively as lost
            out["image_lost"] = len(inc_)
        out["image_requeued"] = int((img["requeues"].fillna(0) > 0).sum()) if "requeues" in img else 0
        ok = img[img["status"] == "ok"]
        out["image_p95_s"] = float(np.percentile(ok["latency_s"], 95)) if len(ok) else None
    rs = (sc.meta.get("restarts_during") or {}).get("image")
    if rs is None:  # fall back to metric-endpoint drops (misses workers that die before ever coming up)
        up = sc.series("scrape_up", "image")
        rs = int(((up.shift(1) == 1) & (up == 0)).sum()) if len(up) else None
    out["image_worker_restarts"] = rs
    out["oom_events_logged"] = len(oom_logs)
    if len(llm) and ("llm" in sc.name or any(a.get("service") == "llm" for a in acts)):
        out["llm_503_fast_fail"] = int((llm["status"] == "unavailable").sum())
        out["llm_errors_or_timeouts"] = int(llm["status"].isin(["error", "timeout"]).sum())
        ff = llm[llm["status"] == "unavailable"]  # fast-fail (breaker open) vs. streams cut by the crash itself
        out["llm_503_latency_p50_ms"] = float(ff["latency_s"].median() * 1000) if len(ff) else None
        starts = [e for e in acts if e["kind"] == "action_start" and e.get("service") == "llm"]
        if starts:
            healthy = starts[0]["ts"] - sc.t0  # the action returns once the server is healthy again
            out["llm_restart_took_s"] = starts[0].get("took_s")
            ok = llm[llm["status"] == "ok"].copy()
            ok["t_tok"] = ok["t_send"] + ok["ttft_s"].fillna(ok["latency_s"])
            ok_after = ok[ok["t_tok"] > healthy]
            if len(ok_after):
                first = float(ok_after["t_tok"].min())
                # gap between "backend healthy" and "users get tokens" = breaker cool-down + probe
                out["llm_first_token_after_healthy_s"] = first - healthy
                if t_f is not None:
                    out["llm_user_visible_outage_s"] = first - t_f
    vis = sc.summary("vision")
    if vis.get("n"):
        out["vision_success_rate"] = vis.get("success_rate")
        out["vision_p95_s"] = vis.get("lat_p95")
    out["dlq_at_end"] = sc.meta.get("gateway_state", {}).get("queue", {}).get("dlq")
    return out


KEY_EVENTS = ["cuda_oom", "generate_failed", "lease_expired", "circuit_opened", "request_rejected",
              "pressure_change", "batch_failed", "config_changed", "model_loaded", "redis_error"]
LOG_TABLE_SKIP = {"config_changed"}  # emitted twice per scenario by the harness itself: noise in the table


def load_log_records(run: Path) -> list[tuple[float, str, str]]:
    """(ts, service, event) for the key events in the collected JSON-lines service logs."""
    recs: list[tuple[float, str, str]] = []
    for f in sorted((run / "service_logs").glob("*.jsonl")):
        with open(f, errors="ignore") as fh:
            for line in fh:
                if '"event"' not in line:
                    continue
                try:
                    o = json.loads(line)
                except ValueError:
                    continue
                if o.get("event") in KEY_EVENTS:
                    recs.append((float(o.get("ts", 0)), o.get("service", f.stem), o["event"]))
    return recs


def _window(sc: Scenario) -> tuple[float, float]:
    t_end = sc.t0 + max(sc.duration, float(sc.req["t_end"].max()) if not sc.req.empty else 0) + 5
    return sc.t0 - 2, t_end


def log_events(recs: list[tuple[float, str, str]], S: dict[str, Scenario]) -> list[dict]:
    """Count key structured-log events inside each scenario's time window (log-based evidence)."""
    rows = []
    for sc in S.values():
        lo, hi = _window(sc)
        c: dict[str, int] = {}
        for ts, svc, ev in recs:
            if lo <= ts <= hi and ev not in LOG_TABLE_SKIP:
                c[f"{svc}:{ev}"] = c.get(f"{svc}:{ev}", 0) + 1
        if c:
            rows.append({"scenario": sc.name, **c})
    return rows


# ------------------------------------------------------------------ main
def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]
    run = Path(argv[0])
    out = run / "report"
    out.mkdir(exist_ok=True)
    S = load(run)
    caps = json.loads((run / "caps.json").read_text()) if (run / "caps.json").exists() else {}
    env = json.loads((run / "environment.json").read_text()) if (run / "environment.json").exists() else {}
    md: list[str] = [f"# Experiment results: `{run.name}`\n",
                     f"- GPU: `{(env.get('nvidia_smi') or 'n/a').splitlines()[-1] if env.get('nvidia_smi') else 'n/a'}`",
                     f"- git: `{env.get('git_commit')}`  time: {env.get('time')}\n",
                     "Latency = end-to-end at the client. LLM: TTFT/TPOT measured on the token stream. "
                     "Image: job created -> finished. Percentiles exclude the warm-up window.\n"]

    # summary table
    rows = []
    for sc in S.values():
        for w in ("llm", "vision", "image"):
            s = sc.summary(w)
            if s.get("n"):
                rows.append({"scenario": sc.name, "phase": sc.phase, **s, **sc.gpu_stats()})
    if rows:
        pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)

    # 1. baseline
    md.append("## 1. Baseline (isolated workloads)\n")
    if caps:
        md.append(md_table([{"w": w, **c} for w, c in caps.items()], [
            ("w", "workload", lambda r: WL_NAME.get(r["w"], r["w"])), ("cap", "knee capacity (req/s)", None),
            ("conc", "in-flight at knee", lambda r: fmt(r.get("conc"), 3)),
            ("low_load_p95", "p95 @ lowest load (s)", None), ("knee_p95", "p95 @ knee (s)", None),
            ("max_throughput", "max throughput (req/s)", None)]))
    for f in fig_baseline(S, out, caps):
        md.append(f"![{f}]({f})\n")
    base_rows = [r for r in rows if r["phase"] in ("baseline", "smoke")]
    if base_rows:
        md.append(md_table(base_rows, [
            ("scenario", "scenario", lambda r: r["scenario"]), ("workload", "wl", lambda r: r["workload"]),
            ("offered_rps", "offered/s", None), ("throughput_rps", "ok/s", None),
            ("success_rate", "success", lambda r: fmt(r.get("success_rate"), 3)),
            ("lat_p50", "p50 s", None), ("lat_p95", "p95 s", None), ("ttft_p95", "TTFT p95", None),
            ("tpot_p95", "TPOT p95", None), ("infer_ms_p95", "vision infer p95 ms", None),
            ("batch_mean", "vision batch", None), ("gpu_util_mean", "GPU util %", None),
            ("vram_peak_gb", "VRAM GiB", None)]))

    # 2/3. contention + optimisation
    mix = [n for n in ("mix_naive", "mix_opt1_vision_batching", "mix_opt2_interactive_first",
                       "mix_opt3_image_batch2") if n in S]
    if mix:
        md.append("## 2-3. Contention and optimisation (same mixed load, one change at a time)\n")
        f = fig_policies(S, mix, out, "policies.png", "Mixed load: naive -> optimised (p95, dashed = SLO)")
        if f:
            md.append(f"![{f}]({f})\n")
        mrows = []
        for n in mix:
            for w in ("llm", "vision", "image"):
                s = S[n].summary(w)
                if s.get("n"):
                    iso = _isolated_ref(S, w, S[n].meta.get("rates", {}).get(w, 0))
                    mrows.append({"scenario": n, **s, **S[n].gpu_stats(),
                                  "iso_p95": iso.get("lat_p95") if iso else None,
                                  "iso_scn": iso.get("scenario") if iso else None})
        md.append(md_table(mrows, [
            ("scenario", "scenario", lambda r: r["scenario"]), ("workload", "wl", lambda r: r["workload"]),
            ("offered_rps", "offered/s", None), ("success_rate", "success", None),
            ("lat_p95", "p95 s", None), ("iso_p95", "isolated p95 s", None),
            ("x", "x isolated", lambda r: fmt((r["lat_p95"] / r["iso_p95"]) if r.get("lat_p95") and r.get("iso_p95")
                                              else None, 3, suffix="x")),
            ("ttft_p95", "TTFT p95", None), ("tpot_p95", "TPOT p95", None), ("infer_ms_p95", "vis infer p95 ms", None),
            ("queue_ms_p95", "vis queue p95 ms", None), ("queue_wait_p95", "img queue p95 s", None),
            ("infer_p95", "img run p95 s", None), ("yield_mean", "img yield s", None),
            ("slo_attainment", "SLO attain.", None), ("gpu_util_mean", "GPU %", None)]))
        f = fig_vision_breakdown(S, [n for n in S if n.startswith("base_vision")][-2:] + mix, out)
        if f:
            md.append(f"![{f}]({f})\n")
        for n in mix:
            md.append(f"![timeline]({fig_timeline(S[n], out)})\n")

    # 4. overload
    ov = [n for n in ("overload_no_admission", "overload_admission") if n in S]
    if ov:
        md.append("## 4. Overload: admission control\n")
        orows = []
        for n in ov:
            for w in ("llm", "vision"):
                s = S[n].summary(w)
                if s.get("n"):
                    orows.append({"scenario": n, **s, "limit": S[n].meta["config"].get(f"gw.{w}_max_inflight")})
        md.append(md_table(orows, [
            ("scenario", "scenario", lambda r: r["scenario"]), ("workload", "wl", lambda r: r["workload"]),
            ("limit", "in-flight limit", lambda r: str(r.get("limit"))), ("offered_rps", "offered/s", None),
            ("throughput_rps", "ok/s", None), ("rejected", "429s", lambda r: str(r.get("rejected"))),
            ("lat_p50", "p50 s (admitted)", None), ("lat_p95", "p95 s (admitted)", None),
            ("ttft_p95", "TTFT p95", None), ("slo_attainment", "SLO attain. (of offered)", None)]))
        f = fig_policies(S, ov, out, "overload.png", "Overload at 1.5x capacity: without vs with admission control")
        if f:
            md.append(f"![{f}]({f})\n")

    # 5. config
    f, grows = fig_gmu(S, out)
    if grows:
        md.append("## 5. Configuration and model version\n")
        md.append(md_table(grows, [
            ("gmu", "gpu_mem_util", None), ("kv_tokens", "KV capacity (tokens)", None),
            ("ttft_p95", "TTFT p95 s", None), ("tpot_p95", "TPOT p95 s", None), ("tokens_per_s", "tok/s", None),
            ("running_max", "max running", None), ("waiting_max", "max waiting", None),
            ("kv_usage_max", "max KV usage", None), ("preemptions", "preemptions", None),
            ("vram_peak_gb", "VRAM peak GiB", None)]))
        if f:
            md.append(f"![{f}]({f})\n")
    ver = [n for n in ("cfg_llm_bf16", "cfg_llm_awq", "cfg_llm_awq_lowmem") if n in S]
    if ver:
        vrows = []
        for n in ver:
            s = S[n].summary("llm")
            pm = S[n].m[(S[n].m["metric"] == "gpu_process_memory_bytes")]
            ci = S[n].m[S[n].m["metric"] == "vllm:cache_config_info"]
            kv = None
            if len(ci):
                lab = json.loads(ci.iloc[0]["labels"])
                try:
                    kv = int(lab.get("num_gpu_blocks")) * int(lab.get("block_size", 16))
                except (TypeError, ValueError):
                    kv = None
            lp = pm[pm["labels"].str.contains("vllm|llm", regex=True)] if not pm.empty else pm
            vrows.append({"scenario": n, **s, **S[n].gpu_stats(), "kv_tokens": kv,
                          "gmu": S[n].meta.get("env_state", {}).get("llm", {}).get("VLLM_GPU_UTIL"),
                          "llm_proc_gb": float(lp["value"].max() / 2**30) if len(lp) else None})
        md.append(md_table(vrows, [
            ("scenario", "scenario", lambda r: r["scenario"]), ("offered_rps", "offered/s", None),
            ("throughput_rps", "ok/s", None), ("ttft_p50", "TTFT p50", None), ("ttft_p95", "TTFT p95", None),
            ("tpot_p50", "TPOT p50", None), ("tpot_p95", "TPOT p95", None), ("tokens_per_s", "tok/s", None),
            ("gmu", "gpu_mem_util", lambda r: str(r.get("gmu"))), ("kv_tokens", "KV capacity (tokens)", None),
            ("llm_proc_gb", "LLM process GiB", None), ("vram_peak_gb", "GPU mem peak GiB", None)]))

    # 6. faults
    recs = load_log_records(run)
    fl = [n for n in S if S[n].phase == "fault"]
    if fl:
        md.append("## 6. Fault injection\n")
        frows = [fault_metrics(S[n], recs) for n in fl]
        keys_ = [k for k in frows[0] if k != "scenario"]
        for r in frows[1:]:
            keys_ += [k for k in r if k not in keys_ and k != "scenario"]
        head = "| metric | " + " | ".join(r["scenario"].replace("fault_", "") for r in frows) + " |\n"
        head += "|---|" + "|".join("---" for _ in frows) + "|\n"
        body = "".join(f"| {k} | " + " | ".join(str(r.get(k)) if isinstance(r.get(k), str) else fmt(r.get(k))
                                                for r in frows) + " |\n" for k in keys_)
        md.append(head + body)
        for n in fl:
            md.append(f"![timeline]({fig_timeline(S[n], out)})\n")
    lrows = log_events(recs, S)
    if lrows:
        md.append("## 7. Log evidence (structured JSON logs, counts per scenario window)\n")
        cols = sorted({k for r in lrows for k in r if k != "scenario"})
        md.append(md_table(lrows, [("scenario", "scenario", lambda r: r["scenario"])] +
                           [(k, k, (lambda kk: lambda r: str(r.get(kk, "")))(k)) for k in cols]))
    (out / "results.md").write_text("\n".join(md))
    print(f"wrote {out / 'results.md'}")


if __name__ == "__main__":
    main()

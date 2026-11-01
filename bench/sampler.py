"""Background Prometheus-text scraper used during experiments.

Prometheus/Grafana are the live dashboards; for the *report* we do not want to
depend on them, so the runner samples every endpoint itself (default 1 s) and
stores a long-format CSV: ts, source, metric, labels, value.
Histogram buckets are dropped (``_sum``/``_count`` are kept) to keep files small.
"""
from __future__ import annotations

import csv
import json
import threading
import time
from pathlib import Path

import httpx
from prometheus_client.parser import text_string_to_metric_families

KEEP_PREFIXES = ("gw_", "vision_", "image_", "gpu_", "vllm:")


class Sampler:
    def __init__(self, targets: dict[str, str], out_csv: Path, interval: float = 1.0):
        self.targets = targets
        self.out_csv = out_csv
        self.interval = interval
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)
        self.errors: dict[str, int] = {}

    def start(self) -> "Sampler":
        self._th.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._th.join(timeout=10)

    def _run(self) -> None:
        with open(self.out_csv, "w", newline="") as f, httpx.Client(timeout=2.0) as client:
            w = csv.writer(f)
            w.writerow(["ts", "source", "metric", "labels", "value"])
            while not self._stop.is_set():
                t0 = time.time()
                for src, url in self.targets.items():
                    try:
                        text = client.get(url).text
                    except httpx.HTTPError:
                        self.errors[src] = self.errors.get(src, 0) + 1
                        w.writerow([round(t0, 3), src, "scrape_up", "{}", 0])
                        continue
                    w.writerow([round(t0, 3), src, "scrape_up", "{}", 1])
                    try:
                        fams = list(text_string_to_metric_families(text))
                    except ValueError:
                        continue
                    for fam in fams:
                        for s in fam.samples:
                            if not s.name.startswith(KEEP_PREFIXES) or s.name.endswith("_bucket") \
                                    or s.name.endswith("_created"):
                                continue
                            w.writerow([round(t0, 3), src, s.name, json.dumps(s.labels, sort_keys=True), s.value])
                f.flush()
                self._stop.wait(max(0.0, self.interval - (time.time() - t0)))

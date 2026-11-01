"""Generate configs/grafana/dashboards/mmserve.json (keeps the JSON reviewable as code)."""
import json

PANELS = [
    ("GPU SM utilisation (%)", ['max(gpu_utilization_percent)'], "percent"),
    ("GPU memory by process", ['sum by (process) (gpu_process_memory_bytes)', 'max(gpu_memory_total_bytes)'], "bytes"),
    ("LLM TTFT p50 / p95 (gateway)", ['histogram_quantile(0.5, sum(rate(gw_llm_ttft_seconds_bucket[30s])) by (le))',
                                      'histogram_quantile(0.95, sum(rate(gw_llm_ttft_seconds_bucket[30s])) by (le))'], "s"),
    ("LLM TPOT p95 (vLLM)", ['histogram_quantile(0.95, sum(rate(vllm:time_per_output_token_seconds_bucket[30s])) by (le))'], "s"),
    ("vLLM running / waiting", ['sum(vllm:num_requests_running)', 'sum(vllm:num_requests_waiting)'], "short"),
    ("vLLM KV cache usage", ['max(vllm:gpu_cache_usage_perc)', 'max(vllm:kv_cache_usage_perc)'], "percentunit"),
    ("Vision p95 latency (gateway)", ['histogram_quantile(0.95, sum(rate(gw_request_seconds_bucket{workload="vision"}[30s])) by (le))'], "s"),
    ("Vision batch size (mean) / queue", ['rate(vision_batch_size_sum[30s]) / rate(vision_batch_size_count[30s])', 'vision_queue_depth'], "short"),
    ("Image queue", ['gw_image_queue{state="queued"}', 'gw_image_queue{state="processing"}', 'gw_image_queue{state="dlq"}'], "short"),
    ("Image oldest queued age", ['gw_image_oldest_queued_age_seconds'], "s"),
    ("Interactive pressure / image worker", ['gw_pressure_level', 'image_worker_busy', 'gw_image_workers_alive'], "short"),
    ("Requests/s by workload & status", ['sum by (workload, status) (rate(gw_requests_total[30s]))'], "reqps"),
    ("Circuit breakers (0 closed, 1 open, 2 half-open)", ['gw_circuit_state'], "short"),
    ("Image job counters", ['gw_image_jobs'], "short"),
]


def panel(i, title, exprs, unit):
    return {
        "id": i + 1, "type": "timeseries", "title": title, "datasource": {"type": "prometheus", "uid": "prom"},
        "gridPos": {"h": 7, "w": 12, "x": (i % 2) * 12, "y": (i // 2) * 7},
        "fieldConfig": {"defaults": {"unit": unit, "custom": {"lineWidth": 2, "fillOpacity": 0}}, "overrides": []},
        "options": {"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}},
        "targets": [{"refId": chr(65 + j), "expr": e, "datasource": {"type": "prometheus", "uid": "prom"}}
                    for j, e in enumerate(exprs)],
    }


dash = {"uid": "mmserve", "title": "mmserve - multi-model inference", "schemaVersion": 39, "version": 1,
        "refresh": "5s", "time": {"from": "now-15m", "to": "now"}, "timezone": "browser",
        "panels": [panel(i, *p) for i, p in enumerate(PANELS)]}
with open("configs/grafana/dashboards/mmserve.json", "w") as f:
    json.dump(dash, f, indent=1)
print("wrote configs/grafana/dashboards/mmserve.json")

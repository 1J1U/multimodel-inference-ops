"""Experiment suite definition.

Each scenario = load (per-workload Poisson rate, bursts) + runtime policy config
+ optional service restarts (env changes) + optional fault actions.

Rates can be absolute numbers or expressions relative to the capacity measured in
the baseline phase, e.g. ``"0.5*cap.llm"``. This makes the suite portable across
GPUs: the same file produces comparable *relative* load on an A6000 or on a mock.

Phases follow the assignment's verification steps:
  1 baseline      isolated workloads, rate sweeps -> capacity, SLO feasibility
    batching      vision alone above its unbatched capacity, batching off vs on
  2 contention    all workloads together (naive policies) + image burst
  3 optimization  one change at a time on the same load (A/B against naive)
  4 overload      admission control on/off at 1.5x capacity
  5 config        vLLM memory budget sweep, model version (BF16 vs AWQ)
  6 faults        worker crash, OOM (unguarded vs guarded), LLM outage, mis-sized VRAM budget
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

DEFAULT_ENV = {
    "llm": {"VLLM_GPU_UTIL": "0.45", "LLM_MODEL": "Qwen/Qwen2.5-7B-Instruct"},
}

NAIVE = {
    "vision.max_batch": 1, "vision.max_wait_ms": 0,
    "image.max_batch": 1, "policy.interactive_first": 0,
    "image.oom_guard": 0, "gw.max_image_pixels": 0,
}
VISION_BATCHING = {"vision.max_batch": 16, "vision.max_wait_ms": 4}
# under pressure an image job yields up to 0.3 s after each ~0.15 s denoising step (~1/3 GPU duty),
# and nothing waits in the queue longer than 20 s (anti-starvation)
INTERACTIVE_FIRST = {"policy.interactive_first": 1, "image.max_defer_s": 20, "image.max_yield_per_step_s": 0.3}
# defense in depth against OOM: (1) reject oversized input at the gateway, (2) cap the image worker's
# VRAM so it cannot starve its neighbours, (3) catch OOM and split the batch, (4) tiled VAE decode
GUARDS = {"gw.max_image_pixels": 1024 * 1024, "image.mem_fraction": 0.35, "image.oom_guard": 1,
          "image.vae_tiling": 1}

LLM_P = {"prompt_tokens": 512, "max_tokens": 128}
IMG_P = {"width": 768, "height": 768, "steps": 20}

MIX = {"llm": {"rate": "0.5*cap.llm", "params": LLM_P},
       "vision": {"rate": "0.5*cap.vision"},
       "image": {"rate": "0.6*cap.image", "params": IMG_P, "bursts": [[30, 6]]}}


def _sc(name: str, phase: str, desc: str, load: dict, config: dict | None = None, duration: float = 120,
        env: dict | None = None, faults: list | None = None, hypothesis: str = "", **kw: Any) -> dict:
    return {"name": name, "phase": phase, "description": desc, "load": deepcopy(load),
            "config": {**NAIVE, **(config or {})}, "duration_s": duration, "env": env or {},
            "faults": faults or [], "hypothesis": hypothesis, **kw}


def build(sweeps: dict | None = None) -> list[dict]:
    # sweeps stop early once a point is clearly saturated (see stats.saturated)
    sw = {"llm": [1, 2, 4, 8, 12, 16], "vision": [10, 20, 40, 60, 80, 120], "image": [0.1, 0.2, 0.3, 0.4]}
    sw.update(sweeps or {})
    S: list[dict] = []
    S.append(_sc("smoke", "smoke", "all workloads at low rate; verifies the stack end-to-end",
                 {"llm": {"rate": 0.5, "params": LLM_P}, "vision": {"rate": 2}, "image": {"rate": 0.05, "params": IMG_P}},
                 duration=20))
    # ---------------------------------------------------------------- 1. baseline
    for r in sw["llm"]:
        S.append(_sc(f"base_llm_r{r}", "baseline", f"LLM only, {r} req/s (512 in / 128 out tokens)",
                     {"llm": {"rate": r, "params": LLM_P}}, duration=60, sweep=("llm", r)))
    for r in sw["vision"]:
        S.append(_sc(f"base_vision_r{r}", "baseline", f"vision only, {r} img/s, no batching",
                     {"vision": {"rate": r}}, duration=60, sweep=("vision", r)))
    for r in sw["image"]:
        S.append(_sc(f"base_image_r{r}", "baseline", f"image only, {r} jobs/s, 768x768x20 steps",
                     {"image": {"rate": r, "params": IMG_P}}, duration=90, sweep=("image", r)))
    S.append(_sc("base_vision_batched_hi", "batching", "vision only at 1.5x unbatched capacity, dynamic batching on",
                 {"vision": {"rate": "1.5*cap.vision"}}, config=VISION_BATCHING, duration=60,
                 hypothesis="Batching raises vision capacity (fewer, larger kernels)."))
    S.append(_sc("base_vision_unbatched_hi", "batching", "vision only at 1.5x unbatched capacity, batching off",
                 {"vision": {"rate": "1.5*cap.vision"}}, duration=60))
    # ---------------------------------------------------------------- 2. contention
    S.append(_sc("mix_naive", "contention",
                 "all workloads together at 50/50/60% of isolated capacity + burst of 6 image jobs at t=30s; naive policies",
                 MIX, duration=150,
                 hypothesis="H1: interactive latency inflates because diffusion kernels time-slice the SMs, "
                            "not because of queueing in our services."))
    # ---------------------------------------------------------------- 3. optimization (same load, one change at a time)
    S.append(_sc("mix_opt1_vision_batching", "optimization", "naive + vision dynamic batching", MIX,
                 config=VISION_BATCHING, duration=150))
    S.append(_sc("mix_opt2_interactive_first", "optimization",
                 "opt1 + interactive-first scheduling (pause/yield diffusion under LLM/vision pressure)", MIX,
                 config={**VISION_BATCHING, **INTERACTIVE_FIRST}, duration=150,
                 hypothesis="H2: yielding the GPU between denoising steps cuts LLM TPOT/vision p95 "
                            "at the cost of image job latency."))
    S.append(_sc("mix_opt3_image_batch2", "optimization", "opt2 + image batch up to 2 when allowed", MIX,
                 config={**VISION_BATCHING, **INTERACTIVE_FIRST, "image.max_batch": 2}, duration=150))
    # ---------------------------------------------------------------- 4. overload
    over = {"llm": {"rate": "1.5*cap.llm", "params": LLM_P}, "vision": {"rate": "1.5*cap.vision"}}
    S.append(_sc("overload_no_admission", "overload", "LLM+vision at 1.5x capacity, no admission control", over,
                 duration=90))
    S.append(_sc("overload_admission", "overload", "same load, gateway admission limits (429 when full)", over,
                 config={"gw.llm_max_inflight": "conc.llm", "gw.vision_max_inflight": "conc.vision"},
                 duration=90, hypothesis="H3: bounding in-flight work keeps admitted-request latency within SLO."))
    # Faults that do not restart vLLM run before the config block. The cfg_* scenarios
    # restart vLLM (gpu_memory_utilization / AWQ), which is where the A6000 suite died.
    # ---------------------------------------------------------------- 5. faults that keep the LLM process up
    light = {"llm": {"rate": "0.3*cap.llm", "params": LLM_P}, "vision": {"rate": "0.3*cap.vision"},
             "image": {"rate": "0.6*cap.image", "params": IMG_P}}
    S.append(_sc("fault_image_worker_crash", "fault", "SIGKILL the image worker at t=40s under load", light,
                 config={**VISION_BATCHING, **GUARDS}, duration=120, faults=[[40, "crash", "image"]],
                 hypothesis="Leases + reaper re-queue in-flight jobs (0 lost); restart policy restores the worker."))
    # 4 simultaneous 2048x2048 jobs; with image.max_batch=4 they form one batch whose activations
    # (UNet + fp32 VAE decode) exceed the VRAM left next to vLLM and the detector.
    big = {**light, "image": {**light["image"], "params": {**IMG_P, "oversized": {"width": 2048, "height": 2048,
                                                                                  "steps": 4, "at": [20, 20, 20, 20]}}}}
    S.append(_sc("fault_oom_unguarded", "fault", "4x 2048x2048 requests batched together; no validation, no OOM guard",
                 big, config={**VISION_BATCHING, "image.max_batch": 4}, duration=120,
                 hypothesis="Unhandled CUDA OOM crashes the worker; the jobs are retried -> crash loop until DLQ."))
    S.append(_sc("fault_oom_guarded", "fault", "same requests; layer 1 = input validation at the gateway (400)", big,
                 config={**VISION_BATCHING, **GUARDS, "image.max_batch": 4}, duration=120))
    S.append(_sc("fault_oom_worker_guard", "fault",
                 "same requests admitted (limit 2048^2); layer 2 = worker catches OOM and splits the batch", big,
                 config={**VISION_BATCHING, **GUARDS, "image.max_batch": 4, "gw.max_image_pixels": 2048 * 2048,
                         "image.vae_tiling": 0}, duration=120,
                 hypothesis="Defense in depth: even if an oversized batch reaches the GPU, the worker survives."))
    # ---------------------------------------------------------------- 6. configuration / model version
    long_llm = {"llm": {"rate": 3.0, "params": {"prompt_tokens": 3000, "max_tokens": 256}}}
    for gmu in ("0.40", "0.50", "0.60"):
        S.append(_sc(f"cfg_gmu_{gmu}", "config", f"vLLM gpu_memory_utilization={gmu}, long prompts (3k in / 256 out)",
                     long_llm, env={"llm": {"VLLM_GPU_UTIL": gmu}}, duration=90,
                     hypothesis="H4: KV-cache budget bounds concurrent sequences; too small -> waiting queue & TTFT, "
                                "too large -> no VRAM headroom for the other workloads."))
    S.append(_sc("cfg_llm_bf16", "config", "LLM BF16 at 0.8x capacity (reference for AWQ)",
                 {"llm": {"rate": "0.8*cap.llm", "params": LLM_P}}, duration=90))
    S.append(_sc("cfg_llm_awq", "config", "LLM AWQ-INT4 (Qwen2.5-7B-Instruct-AWQ) at the same load",
                 {"llm": {"rate": "0.8*cap.llm", "params": LLM_P}}, duration=90,
                 env={"llm": {"LLM_MODEL": "Qwen/Qwen2.5-7B-Instruct-AWQ"}},
                 hypothesis="H5: at the same gpu_memory_utilization vLLM still reserves the same VRAM - AWQ turns "
                            "the ~10 GB of saved weights into extra KV cache, not into free memory."))
    S.append(_sc("cfg_llm_awq_lowmem", "config", "LLM AWQ with gpu_memory_utilization=0.25 (budget cut by ~10 GB)",
                 {"llm": {"rate": "0.8*cap.llm", "params": LLM_P}}, duration=90,
                 env={"llm": {"LLM_MODEL": "Qwen/Qwen2.5-7B-Instruct-AWQ", "VLLM_GPU_UTIL": "0.25"}},
                 hypothesis="H5b: to actually free VRAM for co-located models, lower the budget together with AWQ."))
    # These two restart or stop vLLM, so they stay after the config block.
    # ---------------------------------------------------------------- 7. faults that touch the LLM process
    S.append(_sc("fault_llm_outage", "fault", "stop the LLM server for 30 s at t=20s", light,
                 config={**VISION_BATCHING, **GUARDS}, duration=120,
                 faults=[[20, "stop", "llm"], [50, "start", "llm"]],
                 hypothesis="Circuit breaker turns timeouts into fast 503s; vision/image keep their SLOs (isolation)."))
    S.append(_sc("fault_vram_overcommit", "fault",
                 "vLLM restarted with gpu_memory_utilization=0.90 (default) -> image worker cannot fit", light,
                 config={**VISION_BATCHING, **GUARDS}, duration=90,
                 pre=[["stop_graceful", "image"], ["restart_env", "llm", {"VLLM_GPU_UTIL": "0.90"}],
                      ["start_nowait", "image"]],
                 post=[["stop_graceful", "image"], ["restart_env", "llm", {}], ["start", "image"]], optional=True,
                 hypothesis="A default single-tenant setting breaks multi-tenancy: detect via restarts/heartbeats."))
    return S


QUICK_SCALE = {"duration": 0.25, "min_duration": 12}

"""Text-to-image backends: SDXL via diffusers (GPU) or a CPU mock."""
from __future__ import annotations

import os
import time
from typing import Callable

StepCallback = Callable[[int], None]


class OutOfMemory(RuntimeError):
    """Backend-neutral OOM signal (wraps torch.cuda.OutOfMemoryError / MockOOM)."""


class ImageBackend:
    name = "base"
    version = ""

    def generate(self, prompts: list[str], width: int, height: int, steps: int, guidance: float,
                 seeds: list[int], on_step: StepCallback | None = None) -> list:
        raise NotImplementedError

    def set_vae_tiling(self, on: bool) -> None:  # pragma: no cover - optional
        pass

    def set_mem_fraction(self, fraction: float) -> None:  # pragma: no cover - optional
        pass

    def release_memory(self) -> None:
        pass

    def memory(self) -> dict[str, float]:
        return {}


class SDXLBackend(ImageBackend):
    name = "diffusers-sdxl"

    def __init__(self, model_id: str):
        import diffusers
        import torch
        from diffusers import StableDiffusionXLPipeline

        self.torch = torch
        torch.backends.cuda.matmul.allow_tf32 = True
        pipe = StableDiffusionXLPipeline.from_pretrained(
            model_id, torch_dtype=torch.float16, variant="fp16", use_safetensors=True
        )
        pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe
        self._tiling = False
        self.version = f"diffusers=={diffusers.__version__}/{model_id}/fp16"
        # warm-up so the first measured request does not pay CUDA/cuDNN init
        self.generate(["warm-up"], 512, 512, 2, 5.0, [0])

    def set_vae_tiling(self, on: bool) -> None:
        if on != self._tiling:
            (self.pipe.enable_vae_tiling if on else self.pipe.disable_vae_tiling)()
            self._tiling = on

    def set_mem_fraction(self, fraction: float) -> None:
        # caching-allocator cap: allocations beyond it raise OOM *in this process only*,
        # instead of taking memory the detector / vLLM may need a moment later
        if fraction != getattr(self, "_fraction", None):
            self.torch.cuda.set_per_process_memory_fraction(fraction if fraction > 0 else 1.0)
            self._fraction = fraction

    def generate(self, prompts, width, height, steps, guidance, seeds, on_step=None):
        torch = self.torch
        gens = [torch.Generator(device="cuda").manual_seed(int(s)) for s in seeds]

        def _cb(pipe, step_index, timestep, callback_kwargs):
            if on_step is not None:
                on_step(step_index)
            return callback_kwargs

        try:
            with torch.inference_mode():
                out = self.pipe(prompt=prompts, width=width, height=height, num_inference_steps=steps,
                                guidance_scale=guidance, generator=gens, callback_on_step_end=_cb)
            return out.images
        except torch.cuda.OutOfMemoryError as e:
            raise OutOfMemory(str(e).splitlines()[0]) from e

    def release_memory(self) -> None:
        self.torch.cuda.empty_cache()

    def memory(self) -> dict[str, float]:
        t = self.torch
        return {"allocated": t.cuda.memory_allocated(), "reserved": t.cuda.memory_reserved(),
                "max_allocated": t.cuda.max_memory_allocated()}


class MockSDXL(ImageBackend):
    """Simulates step-wise denoising: time ~ steps * pixels * batch, VRAM ~ pixels * batch."""

    name = "mock-sdxl"
    version = "mock-sdxl"

    def __init__(self, redis_client):
        from mmserve.common import mockgpu

        self.r = redis_client
        self.mockgpu = mockgpu
        self.base_mem = int(7.5 * 1024**3)          # fp16 UNet + text encoders + VAE
        self.mem_per_mpix = int(3.2 * 1024**3)       # activations + fp32 VAE decode per megapixel
        self.step_s_per_mpix = float(os.environ.get("MOCK_IMAGE_STEP_S_PER_MPIX", "0.25"))
        # refuses to start if the GPU is already full (like a real CUDA OOM at model load)
        mockgpu.reserve(self.r, "image", self.base_mem, 0)
        self._tiling = False

    def set_vae_tiling(self, on: bool) -> None:
        self._tiling = on

    def set_mem_fraction(self, fraction: float) -> None:
        self._fraction = fraction

    def generate(self, prompts, width, height, steps, guidance, seeds, on_step=None):
        mpix = width * height / 1e6
        act = self.mem_per_mpix * mpix * len(prompts) * (0.35 if self._tiling else 1.0)
        cap = getattr(self, "_fraction", 0.0) * self.mockgpu.CAPACITY_BYTES
        if cap and self.base_mem + act > cap:
            raise OutOfMemory(f"CUDA out of memory (mock): {(self.base_mem + act) / 2**30:.1f} GiB exceeds the "
                              f"per-process cap of {cap / 2**30:.1f} GiB")
        try:
            self.mockgpu.reserve(self.r, "image", self.base_mem, int(act))
        except self.mockgpu.MockOOM as e:
            raise OutOfMemory(str(e)) from e
        try:
            for i in range(steps):
                with self.mockgpu.active(self.r, "image"):
                    time.sleep(self.step_s_per_mpix * mpix * (0.6 + 0.4 * len(prompts))
                               * self.mockgpu.slowdown(self.r, "image"))
                if on_step is not None:
                    on_step(i)
        finally:
            self.mockgpu.set_mem(self.r, "image", self.base_mem)
        return [None for _ in prompts]

    def memory(self) -> dict[str, float]:
        return {"allocated": self.base_mem, "reserved": self.base_mem, "max_allocated": self.base_mem}

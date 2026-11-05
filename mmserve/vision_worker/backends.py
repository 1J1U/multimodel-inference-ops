"""Vision (object detection) backends: real torchvision model on GPU, or CPU mock."""
from __future__ import annotations

import os
import time
from typing import Any


class VisionBackend:
    name = "base"

    def infer(self, images: list) -> list[list[dict[str, Any]]]:
        raise NotImplementedError

    def memory(self) -> dict[str, float]:
        return {}


class TorchvisionDetector(VisionBackend):
    """torchvision Faster R-CNN (ResNet-50 FPN v2, COCO). BSD-3-Clause."""

    name = "torchvision"

    def __init__(self, model_name: str = "fasterrcnn_resnet50_fpn_v2", min_size: int = 640, fp16: bool = True,
                 score_thresh: float = 0.5, topk: int = 20):
        import torch
        import torchvision
        from torchvision.models import detection

        self.torch = torch
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False  # variable batch sizes -> avoid re-tuning stalls
        builder = getattr(detection, model_name)
        # weights_enum = detection.get_model_weights(model_name)  # torchvision 0.20 moved this off detection
        from torchvision.models import get_model_weights
        weights_enum = get_model_weights(model_name)
        self.weights = weights_enum.DEFAULT
        self.categories = self.weights.meta["categories"]
        self.model = builder(weights=self.weights, min_size=min_size, max_size=min_size,
                             box_score_thresh=score_thresh).eval().to("cuda")
        self.fp16 = fp16
        self.topk = topk
        self.tvf = torchvision.transforms.functional
        self.version = f"torchvision=={torchvision.__version__}/{model_name}/{self.weights.name}"
        # warm-up: first CUDA calls are slow (context init, cuDNN heuristics)
        from PIL import Image
        dummy = Image.new("RGB", (640, 480))
        for bs in (1, 4):
            self.infer([dummy] * bs)

    def infer(self, images: list) -> list[list[dict[str, Any]]]:
        torch = self.torch
        tensors = [self.tvf.to_tensor(im).to("cuda", non_blocking=True) for im in images]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
            outs = self.model(tensors)
        results = []
        for o in outs:  # .cpu() synchronises -> timing includes GPU execution
            boxes, scores, labels = o["boxes"].float().cpu(), o["scores"].float().cpu(), o["labels"].cpu()
            dets = []
            for b, s, lab in list(zip(boxes.tolist(), scores.tolist(), labels.tolist()))[: self.topk]:
                dets.append({"label": self.categories[lab], "score": round(s, 4), "box": [round(v, 1) for v in b]})
            results.append(dets)
        return results

    def memory(self) -> dict[str, float]:
        t = self.torch
        return {"allocated": t.cuda.memory_allocated(), "reserved": t.cuda.memory_reserved(),
                "max_allocated": t.cuda.max_memory_allocated()}


class MockDetector(VisionBackend):
    """Simulated detector: fixed per-batch overhead + per-image cost, slowed by other mock GPU users."""

    name = "mock"

    def __init__(self, redis_client):
        from mmserve.common import mockgpu

        self.r = redis_client
        self.mockgpu = mockgpu
        self.base_s = float(os.environ.get("MOCK_VISION_BASE_S", "0.012"))
        self.per_image_s = float(os.environ.get("MOCK_VISION_PER_IMAGE_S", "0.004"))
        self.mem = int(1.6 * 1024**3)
        mockgpu.reserve(self.r, "vision", self.mem, 0)
        self.version = "mock-detector"

    def infer(self, images: list) -> list[list[dict[str, Any]]]:
        with self.mockgpu.active(self.r, "vision"):
            t = (self.base_s + self.per_image_s * len(images)) * self.mockgpu.slowdown(self.r, "vision")
            time.sleep(t)
        return [[{"label": "person", "score": 0.9, "box": [0, 0, 10, 10]}] for _ in images]

    def memory(self) -> dict[str, float]:
        return {"allocated": self.mem, "reserved": self.mem, "max_allocated": self.mem}

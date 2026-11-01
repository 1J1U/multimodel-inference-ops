"""Deterministic test data: LLM prompts, test images, image-generation prompts.

Everything is generated locally (no dataset download, no licensing issues) and
seeded, so two runs of the same scenario send exactly the same requests.
"""
from __future__ import annotations

import base64
import io
import random
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw

_WORDS = (
    "scene camera light shadow actor dialogue script storyboard frame cut audience cinema motion seat wind "
    "water scent effect sequence studio color grade lens focus angle close wide pan tilt zoom sound score "
    "tension climax opening ending character villain hero city night rain street chase quiet moment memory "
    "future past signal crowd stage director editor producer schedule budget render preview version review"
).split()

SYSTEM = ("You are an assistant for a cinema content production team. Answer concisely and use the "
          "context below when it is relevant.")

IMAGE_PROMPTS = [
    "storyboard frame, rainy neon street at night, cinematic wide shot",
    "concept art of a futuristic movie theater lobby, warm lighting",
    "a car chase through a desert canyon, dramatic dust, film still",
    "underwater scene with light rays and a school of fish, 4k render",
    "close-up portrait of an old sailor in a storm, film grain",
    "fantasy castle on a cliff at sunrise, matte painting",
    "a crowded festival in a city square, aerial view, vivid colors",
    "snowy mountain cabin at night, cozy window light, cinematic",
]


def _text(rng: random.Random, n_words: int) -> str:
    return " ".join(rng.choice(_WORDS) for _ in range(n_words))


def llm_requests(n: int, prompt_tokens: int, max_tokens: int, seed: int = 0, jitter: float = 0.25):
    """Prompts with ~``prompt_tokens`` tokens (+-jitter, 1 word ~ 1.3 tokens)."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        target = max(32, int(prompt_tokens * rng.uniform(1 - jitter, 1 + jitter)))
        ctx = _text(rng, int(target / 1.3))
        out.append({
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"Context: {ctx}\n\nWrite a short scene summary."}],
            "max_tokens": max_tokens, "temperature": 0.0, "ignore_eos": True, "stream": True,
        })
    return out


@lru_cache(maxsize=4)
def vision_images(n: int = 32, size: tuple[int, int] = (640, 480), seed: int = 0,
                  image_dir: str | None = None) -> list[str]:
    """Base64 JPEGs. Uses real images from ``image_dir`` if given, else synthetic scenes."""
    if image_dir:
        files = sorted([p for p in Path(image_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])[:n]
        out = []
        for p in files:
            im = Image.open(p).convert("RGB")
            im.thumbnail(size)
            b = io.BytesIO()
            im.save(b, "JPEG", quality=90)
            out.append(base64.b64encode(b.getvalue()).decode())
        if out:
            return out
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        im = Image.new("RGB", size, tuple(rng.randint(0, 255) for _ in range(3)))
        d = ImageDraw.Draw(im)
        for _ in range(rng.randint(3, 12)):
            x0, y0 = rng.randint(0, size[0] - 40), rng.randint(0, size[1] - 40)
            x1, y1 = x0 + rng.randint(20, 220), y0 + rng.randint(20, 220)
            col = tuple(rng.randint(0, 255) for _ in range(3))
            (d.rectangle if rng.random() < 0.5 else d.ellipse)([x0, y0, x1, y1], fill=col)
        b = io.BytesIO()
        im.save(b, "JPEG", quality=90)
        out.append(base64.b64encode(b.getvalue()).decode())
    return out


def image_requests(n: int, width: int, height: int, steps: int, seed: int = 0):
    rng = random.Random(seed)
    return [{"prompt": rng.choice(IMAGE_PROMPTS), "width": width, "height": height, "steps": steps,
             "guidance": 5.0, "seed": rng.randint(0, 2**31 - 1)} for _ in range(n)]

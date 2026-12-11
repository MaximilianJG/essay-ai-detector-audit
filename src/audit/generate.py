"""Local text generation with MLX (default: Qwen3.5-4B 4-bit, thinking mode off).

`model_id=None` means the main generator from the config; pass another MLX model id (e.g. the
unseen Llama generator) to use that instead. Loaded models are cached per id.
"""
from __future__ import annotations

import time

from audit.common import load_config

_MODELS: dict = {}


def get_model(model_id: str | None = None):
    model_id = model_id or load_config()["generator"]["model"]
    if model_id not in _MODELS:
        from mlx_lm import load
        _MODELS[model_id] = load(model_id)
    return _MODELS[model_id]


def chat(messages: list[dict], temperature: float, max_tokens: int, seed: int,
         top_p: float = 0.95, model_id: str | None = None) -> str:
    import mlx.core as mx
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    model, tok = get_model(model_id)
    prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                     enable_thinking=False)
    mx.random.seed(seed)
    out = generate(model, tok, prompt=prompt, max_tokens=max_tokens,
                   sampler=make_sampler(temp=temperature, top_p=top_p), verbose=False)
    return clean(out)


def clean(text: str) -> str:
    """Strip stray thinking tags and a leading title line; keep the essay itself unchanged."""
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    text = text.strip()
    lines = text.split("\n")
    first = lines[0].strip()
    if len(lines) > 1 and (first.startswith("#") or first.startswith("**") or
                           (len(first.split()) <= 10 and not first.endswith("."))):
        text = "\n".join(lines[1:]).strip()
    return text


def essay_messages(human: dict) -> list[dict]:
    """Same assignment, grade level and target length as the paired human essay."""
    grade = human.get("grade_level")
    who = f"a US student in grade {grade}" if grade else "a US middle or high school student"
    target = round(human["words"] / 10) * 10
    parts = [f"You are {who}. Write an essay for the assignment below.",
             f"Write about {target} words. Output only the essay text, with no title."]
    if human.get("source_text"):
        parts.append("Source text you have read:\n\"\"\"\n" + human["source_text"][:6000] + "\n\"\"\"")
    parts.append("Assignment:\n" + human["assignment"])
    return [{"role": "user", "content": "\n\n".join(parts)}]


class Timer:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.s = time.time() - self.t

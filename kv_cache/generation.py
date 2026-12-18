"""Greedy text generation with the real KV cache switched on or off."""
import time
from dataclasses import dataclass

import torch

from kv_cache.cache import extract_cache_shapes
from kv_cache.cache_manager import KVCacheTracker, StepRecord


@dataclass
class GenerationResult:
    use_cache: bool
    prompt_tokens: list
    new_tokens: list
    text: str
    step_ms: list
    steps: list
    total_seconds: float
    tokens_per_second: float
    cache_shapes: list | None

    @property
    def tokens_processed(self) -> int:
        return sum(s.computed for s in self.steps)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def generate(model, tokenizer, prompt: str, max_new_tokens: int = 40,
             use_cache: bool = True) -> GenerationResult:
    device = next(model.parameters()).device
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    prompt_len = ids.shape[1]
    prompt_tokens = [tokenizer.decode([t]) for t in ids[0].tolist()]

    tracker = KVCacheTracker(prompt_len)
    past, current = None, ids
    new_ids, step_ms = [], []

    _sync(device)
    start = time.perf_counter()
    for step in range(max_new_tokens):
        t0 = time.perf_counter()
        if use_cache:
            # Feed only the newest token; earlier K/V come from `past`.
            out = model(input_ids=current, past_key_values=past, use_cache=True)
            past = out.past_key_values
        else:
            # Feed the whole sequence again; nothing is reused.
            out = model(input_ids=ids, use_cache=False)
        next_id = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        _sync(device)
        step_ms.append((time.perf_counter() - t0) * 1000)

        tracker.record(step, use_cache)
        ids = torch.cat([ids, next_id], dim=1)
        current = next_id
        new_ids.append(int(next_id))
    total = time.perf_counter() - start

    return GenerationResult(
        use_cache=use_cache,
        prompt_tokens=prompt_tokens,
        new_tokens=[tokenizer.decode([t]) for t in new_ids],
        text=tokenizer.decode(new_ids),
        step_ms=step_ms,
        steps=tracker.records,
        total_seconds=total,
        tokens_per_second=len(new_ids) / total if total > 0 else 0.0,
        cache_shapes=extract_cache_shapes(past) if use_cache else None,
    )

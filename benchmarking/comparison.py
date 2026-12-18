"""Run cache ON vs OFF across several generation lengths."""
import pandas as pd

from kv_cache.generation import generate


def run_benchmark(model, tokenizer, prompt: str, lengths: list[int]) -> pd.DataFrame:
    generate(model, tokenizer, prompt, 2, True)  # warm-up so first timing is fair
    rows = []
    for n in lengths:
        for use_cache in (True, False):
            r = generate(model, tokenizer, prompt, n, use_cache)
            rows.append({
                "new_tokens": n,
                "mode": "KV Cache ON" if use_cache else "KV Cache OFF",
                "seconds": r.total_seconds,
                "tokens_per_second": r.tokens_per_second,
                "avg_step_ms": sum(r.step_ms) / len(r.step_ms),
                "tokens_processed": r.tokens_processed,
            })
    return pd.DataFrame(rows)

import numpy as np


def summarize_latency(step_ms: list) -> dict:
    arr = np.asarray(step_ms, dtype=float)
    return {
        "first_token_ms": float(arr[0]),
        "avg_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "max_ms": float(arr.max()),
    }

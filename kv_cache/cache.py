"""Helpers that describe the shape and size of a model's KV cache."""
from dataclasses import dataclass


@dataclass
class CacheInfo:
    num_layers: int
    num_heads: int
    head_dim: int
    hidden_size: int
    dtype_bytes: int = 4  # float32


def cache_info_from_config(config, dtype_bytes: int = 4) -> CacheInfo:
    layers = getattr(config, "num_hidden_layers", None) or config.n_layer
    heads = getattr(config, "num_attention_heads", None) or config.n_head
    hidden = getattr(config, "hidden_size", None) or config.n_embd
    return CacheInfo(layers, heads, hidden // heads, hidden, dtype_bytes)


def extract_cache_shapes(past):
    """Return [(key_shape, value_shape), ...] per layer, or None if unavailable.

    Different transformers versions expose the cache differently, so we try
    a few access patterns and fall back to None instead of failing.
    """
    if past is None:
        return None
    try:
        legacy = past.to_legacy_cache() if hasattr(past, "to_legacy_cache") else past
        return [(tuple(k.shape), tuple(v.shape)) for k, v in legacy]
    except Exception:
        pass
    try:
        return [(tuple(l.keys.shape), tuple(l.values.shape)) for l in past.layers]
    except Exception:
        return None

from kv_cache.cache import CacheInfo


def kv_bytes_per_token(info: CacheInfo) -> int:
    """Key + Value, for every layer and head."""
    return 2 * info.num_layers * info.num_heads * info.head_dim * info.dtype_bytes


def kv_cache_bytes(info: CacheInfo, seq_len: int) -> int:
    return kv_bytes_per_token(info) * seq_len


def format_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.2f} {unit}"
        n /= 1024

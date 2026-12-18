"""Bookkeeping: which context tokens were reused and which were computed."""
from dataclasses import dataclass


@dataclass
class StepRecord:
    step: int          # index of the generated token (0-based)
    context_len: int   # tokens visible to the model at this step
    reused: int        # tokens whose K/V came from the cache
    computed: int      # tokens whose K/V were computed in this step


class KVCacheTracker:
    def __init__(self, prompt_len: int):
        self.prompt_len = prompt_len
        self.records: list[StepRecord] = []

    def record(self, step: int, use_cache: bool) -> StepRecord:
        context = self.prompt_len + step
        if not use_cache or step == 0:
            # No cache: everything is recomputed. First step: the prompt is "prefilled".
            rec = StepRecord(step, context, 0, context)
        else:
            # Cache hit: only the newest token needs fresh Key and Value vectors.
            rec = StepRecord(step, context, context - 1, 1)
        self.records.append(rec)
        return rec

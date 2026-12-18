"""Allocates, grows and releases blocks for many requests."""
import math

from paged_attention.block_table import BlockTable
from paged_attention.memory_blocks import BlockPool


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        self.pool = BlockPool(num_blocks, block_size)
        self.block_size = block_size
        self.tables: dict[str, BlockTable] = {}

    def blocks_needed(self, n_tokens: int) -> int:
        return math.ceil(n_tokens / self.block_size)

    def can_allocate(self, n_tokens: int) -> bool:
        return self.blocks_needed(n_tokens) <= self.pool.num_free

    def add_request(self, rid: str, prompt_len: int) -> bool:
        """Reserve blocks for the prompt. All-or-nothing."""
        if not self.can_allocate(prompt_len):
            return False
        table = BlockTable(self.block_size)
        for _ in range(self.blocks_needed(prompt_len)):
            table.block_ids.append(self.pool.allocate())
        table.num_tokens = prompt_len
        self.tables[rid] = table
        return True

    def append_token(self, rid: str) -> bool:
        """Store one more token. Allocates a new block only when the last is full."""
        table = self.tables[rid]
        if table.needs_new_block():
            block_id = self.pool.allocate()
            if block_id is None:
                return False
            table.block_ids.append(block_id)
        table.num_tokens += 1
        return True

    def free_request(self, rid: str) -> int:
        table = self.tables.pop(rid)
        for block_id in table.block_ids:
            self.pool.release(block_id)
        return len(table.block_ids)

    def grid(self) -> list[dict]:
        """One cell per physical block: owner and how many slots are filled."""
        cells = [{"id": i, "owner": None, "filled": 0} for i in range(self.pool.num_blocks)]
        for rid, table in self.tables.items():
            for j, block_id in enumerate(table.block_ids):
                cells[block_id]["owner"] = rid
                cells[block_id]["filled"] = min(self.block_size, table.num_tokens - j * self.block_size)
        return cells

    def stats(self) -> dict:
        total = self.pool.num_blocks
        used = total - self.pool.num_free
        tokens = sum(t.num_tokens for t in self.tables.values())
        slots = used * self.block_size
        return {
            "total_blocks": total,
            "used_blocks": used,
            "free_blocks": self.pool.num_free,
            "tokens": tokens,
            "allocated_slots": slots,
            "wasted_slots": slots - tokens,
            "pool_usage": used / total if total else 0.0,
            "slot_efficiency": tokens / slots if slots else 1.0,
        }

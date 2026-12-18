"""Per-request block table: maps logical token positions to physical blocks."""


class BlockTable:
    def __init__(self, block_size: int):
        self.block_size = block_size
        self.block_ids: list[int] = []
        self.num_tokens = 0

    def needs_new_block(self) -> bool:
        return self.num_tokens == len(self.block_ids) * self.block_size

    def locate(self, position: int) -> tuple[int, int]:
        """Logical token position -> (physical block id, offset inside block)."""
        return self.block_ids[position // self.block_size], position % self.block_size

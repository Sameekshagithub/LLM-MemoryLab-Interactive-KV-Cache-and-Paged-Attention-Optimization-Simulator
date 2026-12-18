"""Physical memory: a pool of fixed-size blocks (pages)."""
from collections import deque
from dataclasses import dataclass


@dataclass
class PhysicalBlock:
    block_id: int
    block_size: int  # token slots per block


class BlockPool:
    def __init__(self, num_blocks: int, block_size: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.blocks = [PhysicalBlock(i, block_size) for i in range(num_blocks)]
        self._free = deque(range(num_blocks))

    @property
    def num_free(self) -> int:
        return len(self._free)

    def allocate(self):
        """Take any free block. Returns its id, or None when memory is full."""
        return self._free.popleft() if self._free else None

    def release(self, block_id: int) -> None:
        self._free.append(block_id)

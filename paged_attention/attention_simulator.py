"""Step-by-step multi-request simulation plus a numerical correctness check."""
from dataclasses import dataclass, field

import numpy as np

from paged_attention.block_manager import BlockManager


@dataclass
class SimRequest:
    rid: str
    arrival: int
    prompt_len: int
    gen_len: int


@dataclass
class Snapshot:
    step: int
    active: list
    waiting: list
    tables: dict      # rid -> list of physical block ids
    tokens: dict      # rid -> tokens stored
    grid: list
    stats: dict
    contiguous_reserved: int  # slots a contiguous allocator would reserve
    events: list = field(default_factory=list)


def simulate(requests, num_blocks: int, block_size: int, max_seq_len: int,
             max_steps: int = 1000) -> list[Snapshot]:
    """Each step: release finished requests, admit waiting ones, decode one token each."""
    mgr = BlockManager(num_blocks, block_size)
    pending = sorted(requests, key=lambda r: (r.arrival, r.rid))
    waiting: list[SimRequest] = []
    active: dict[str, SimRequest] = {}
    generated: dict[str, int] = {}
    snaps: list[Snapshot] = []

    for step in range(max_steps):
        events: list[str] = []

        for rid in [r for r in active if generated[r] >= active[r].gen_len]:
            freed = mgr.free_request(rid)
            events.append(f"Request {rid} finished and released {freed} blocks")
            del active[rid]

        while pending and pending[0].arrival <= step:
            req = pending.pop(0)
            if mgr.blocks_needed(req.prompt_len) > num_blocks:
                events.append(f"Request {req.rid} rejected: prompt can never fit in memory")
                continue
            waiting.append(req)
            events.append(f"Request {req.rid} arrived")

        newly_admitted = set()
        while waiting:
            req = waiting[0]
            if not mgr.add_request(req.rid, req.prompt_len):
                events.append(f"Request {req.rid} is waiting for free blocks")
                break
            waiting.pop(0)
            active[req.rid] = req
            generated[req.rid] = 0
            newly_admitted.add(req.rid)
            events.append(f"Request {req.rid} admitted with {len(mgr.tables[req.rid].block_ids)} blocks")

        for rid, req in active.items():
            if rid in newly_admitted or generated[rid] >= req.gen_len:
                continue
            if mgr.append_token(rid):
                generated[rid] += 1
            else:
                events.append(f"Request {rid} stalled: no free block")

        snaps.append(Snapshot(
            step=step,
            active=list(active),
            waiting=[r.rid for r in waiting],
            tables={rid: list(t.block_ids) for rid, t in mgr.tables.items()},
            tokens={rid: t.num_tokens for rid, t in mgr.tables.items()},
            grid=mgr.grid(),
            stats=mgr.stats(),
            contiguous_reserved=len(active) * max_seq_len,
            events=events,
        ))
        if not pending and not waiting and not active:
            break
    return snaps


def verify_paged_attention(seq_len: int = 21, block_size: int = 4, head_dim: int = 8, seed: int = 0) -> dict:
    """Show that attention over scattered blocks equals attention over contiguous memory."""
    rng = np.random.default_rng(seed)
    K = rng.normal(size=(seq_len, head_dim))
    V = rng.normal(size=(seq_len, head_dim))
    q = rng.normal(size=(head_dim,))
    scale = 1.0 / np.sqrt(head_dim)

    scores = (K @ q) * scale
    weights = np.exp(scores - scores.max())
    weights /= weights.sum()
    reference = weights @ V

    n_blocks = -(-seq_len // block_size)
    physical_ids = rng.permutation(n_blocks + 3)[:n_blocks]  # deliberately scattered
    pool_k = np.zeros((n_blocks + 3, block_size, head_dim))
    pool_v = np.zeros_like(pool_k)
    for pos in range(seq_len):
        pool_k[physical_ids[pos // block_size], pos % block_size] = K[pos]
        pool_v[physical_ids[pos // block_size], pos % block_size] = V[pos]

    block_scores = []
    for j, pid in enumerate(physical_ids):
        valid = min(block_size, seq_len - j * block_size)
        block_scores.append((pool_k[pid, :valid] @ q) * scale)
    flat = np.concatenate(block_scores)
    w = np.exp(flat - flat.max())
    w /= w.sum()

    out = np.zeros(head_dim)
    cursor = 0
    for j, pid in enumerate(physical_ids):
        valid = min(block_size, seq_len - j * block_size)
        out += w[cursor:cursor + valid] @ pool_v[pid, :valid]
        cursor += valid

    return {
        "max_abs_diff": float(np.abs(out - reference).max()),
        "block_table": [int(i) for i in physical_ids],
        "seq_len": seq_len,
        "block_size": block_size,
    }

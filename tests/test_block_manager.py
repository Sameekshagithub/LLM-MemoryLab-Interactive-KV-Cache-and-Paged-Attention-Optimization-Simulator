import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from paged_attention.attention_simulator import SimRequest, simulate, verify_paged_attention
from paged_attention.block_manager import BlockManager


def test_allocation_and_release():
    m = BlockManager(num_blocks=4, block_size=4)
    assert m.add_request("A", 5)            # needs 2 blocks
    assert m.stats()["used_blocks"] == 2
    for _ in range(3):
        assert m.append_token("A")          # 6, 7, 8 tokens: still 2 blocks
    assert m.stats()["used_blocks"] == 2
    assert m.append_token("A")              # 9th token opens a third block
    assert m.stats()["used_blocks"] == 3
    assert m.free_request("A") == 3
    assert m.stats()["free_blocks"] == 4


def test_out_of_memory_is_all_or_nothing():
    m = BlockManager(num_blocks=2, block_size=4)
    assert not m.add_request("A", 12)
    assert m.stats()["free_blocks"] == 2


def test_simulation_releases_everything():
    reqs = [SimRequest("A", 0, 6, 8), SimRequest("B", 1, 4, 5)]
    snaps = simulate(reqs, num_blocks=8, block_size=4, max_seq_len=32)
    assert snaps[-1].stats["used_blocks"] == 0


def test_paged_attention_matches_contiguous():
    assert verify_paged_attention()["max_abs_diff"] < 1e-10

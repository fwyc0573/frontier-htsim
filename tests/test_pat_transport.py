"""DP2 mixed RING/PAT transport expansion and two-rank _emit_ring_chain ordering."""

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO))

import htsim_runner as runner  # noqa: E402
from collective_sim_core.allgather_plan import RingTask, channel_stripes  # noqa: E402


PAT_MIN_CHUNK = 65_536
PAT_MAX_CHUNK = (4 << 20) // 8


def test_ring_only_tasks_match_channel_stripes():
    tasks = [
        RingTask(0, "LL", 0, (4_096,)),
        RingTask(1, "LL128", 1, (3_840,), algorithm="RING"),
        RingTask(2, "Simple", 0, (10 << 20, 3_000_000), algorithm="RING"),
    ]
    assert tasks[0].algorithm == "RING"
    assert runner._dp2_channel_work(tasks, 2) == channel_stripes(tasks, 2)
    assert runner._dp2_channel_work([], 2) == channel_stripes([], 2) == [[], []]


@pytest.mark.parametrize(
    ("stripe", "expected_chunk", "expected_sizes"),
    [
        (1, PAT_MIN_CHUNK, [1]),
        (PAT_MIN_CHUNK - 1, PAT_MIN_CHUNK, [PAT_MIN_CHUNK - 1]),
        (PAT_MIN_CHUNK, PAT_MIN_CHUNK, [PAT_MIN_CHUNK]),
        (PAT_MIN_CHUNK + 1, PAT_MIN_CHUNK, [PAT_MIN_CHUNK, 1]),
        (200_000, PAT_MIN_CHUNK, [PAT_MIN_CHUNK] * 3 + [3_392]),
        ((2 << 20) - 1, 65_536, [65_536] * 31 + [65_535]),
        (2 << 20, 131_072, [131_072] * 16),
        ((2 << 20) + 1, 131_072, [131_072] * 16 + [1]),
        ((4 << 20) - 1, 131_072, [131_072] * 31 + [131_071]),
        (4 << 20, 262_144, [262_144] * 16),
        ((4 << 20) + 1, 262_144, [262_144] * 16 + [1]),
        ((8 << 20) - 1, 262_144, [262_144] * 31 + [262_143]),
        (8 << 20, PAT_MAX_CHUNK, [PAT_MAX_CHUNK] * 16),
        ((8 << 20) + 1, PAT_MAX_CHUNK, [PAT_MAX_CHUNK] * 16 + [1]),
        ((16 << 20) + 37, PAT_MAX_CHUNK, [PAT_MAX_CHUNK] * 32 + [37]),
    ],
)
def test_pat_chunk_thresholds_and_exact_tails(stripe, expected_chunk, expected_sizes):
    task = RingTask(0, "Simple", 0, (stripe,), algorithm="PAT")
    work = runner._dp2_channel_work([task], 1)
    assert work == [[(size, "Simple") for size in expected_sizes]]
    assert sum(size for size, _ in work[0]) == stripe
    assert max(size for size, _ in work[0]) == min(stripe, expected_chunk)


def test_pat_sizes_each_channel_stripe_independently():
    # NCCL enqueue.cc:735-752,2295-2298 computes chunk size per channel from 2 * stripe.
    task = RingTask(0, "Simple", 0, (8 << 20, (2 << 20) - 1), algorithm="PAT")
    work = runner._dp2_channel_work([task], 2)
    assert work[0] == [(PAT_MAX_CHUNK, "Simple")] * 16
    assert work[1] == [(PAT_MIN_CHUNK, "Simple")] * 31 + [(PAT_MIN_CHUNK - 1, "Simple")]


def test_mixed_ring_and_pat_preserves_task_order_per_channel():
    tasks = [
        RingTask(0, "LL", 0, (4_096,)),
        RingTask(1, "Simple", 0, (131_072 + 17, 65_536 + 5), algorithm="PAT"),
        RingTask(2, "Simple", 0, (10 << 20, 3_000_000), algorithm="RING"),
        RingTask(3, "Simple", 1, (50_000,), algorithm="PAT"),
        RingTask(4, "LL128", 0, (3_840,), algorithm="RING"),
    ]
    work = runner._dp2_channel_work(tasks, 3)
    assert work == [
        [
            (4_096, "LL"),
            (65_536, "Simple"),
            (65_536, "Simple"),
            (17, "Simple"),
            (10 << 20, "Simple"),
            (3_840, "LL128"),
        ],
        [
            (65_536, "Simple"),
            (5, "Simple"),
            (3_000_000, "Simple"),
            (50_000, "Simple"),
        ],
        [],
    ]
    assert [sum(size for size, _ in ch) for ch in work] == [
        4_096 + 131_072 + 17 + (10 << 20) + 3_840,
        65_536 + 5 + 3_000_000 + 50_000,
        0,
    ]


def test_dp2_receives_before_next_chunk():
    tasks = [
        RingTask(0, "Simple", 0, (65_536 + 17, 1), algorithm="PAT"),
        RingTask(1, "Simple", 0, (2048,), algorithm="RING"),
    ]
    work = runner._dp2_channel_work(tasks, 2)
    flows, triggers = [], []
    runner._emit_ring_chain([[0, 8], [0, 8]], work, node_to_server={0: 0, 8: 1},
                            exclude_intra_server=True, nvlink_hop=None, flows=flows, triggers=triggers)
    assert len(triggers) == 4
    assert all(t.type == "barrier" and t.count == 2 for t in triggers)
    assert [f.size for f in flows] == [65536, 65536, 17, 17, 2048, 2048, 1, 1]
    assert all(flows[i].start == 0 for i in (0, 1, 6, 7))
    assert {f.trigger for f in flows[2:6]} == {t.id for t in triggers}
    for i in range(4):
        assert flows[i].src == flows[i ^ 1].dst
        assert flows[i + 2].trigger == flows[i].send_start_trigger == flows[i ^ 1].recv_done_trigger
    assert all(f.recv_done_trigger is None and f.send_start_trigger is None for f in flows[4:])

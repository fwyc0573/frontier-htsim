"""Host planner tests for two-channel DP2 PAT vs Ring all-gather selection."""
from pathlib import Path
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))

from collective_sim_core.allgather_plan import (
    FLT_MAX,
    NoEligibleRingProtocol,
    RingTask,
    _plan_runs,
    channel_stripes,
    channel_work,
    plan_allgather,
    select_ring_format,
)
from collective_sim_core.ranked_ring_plan import plan_uniform_grouped_allgather, ranked_ring_plan


H800_RING = {"LL": (11.6, 24), "LL128": (22.5, 44.2), "Simple": (22.4, 48)}
H800_PAT = (17.6, 36)
UNUSABLE_RING = {"LL": (FLT_MAX, 1), "LL128": (0, 0), "Simple": (0, 0)}


def _check_stripe_invariants(tasks, sizes, nchannels):
    assert sorted((t.issue_index, sum(t.stripes)) for t in tasks) == list(enumerate(sizes))
    assert all(0 <= t.first_channel and t.first_channel + len(t.stripes) <= nchannels for t in tasks)
    assert all(min(t.stripes) > 0 for t in tasks)
    stripes = channel_stripes(tasks, nchannels)
    assert len(stripes) == nchannels
    assert all(len(entry) == 2 and type(entry[0]) is int and type(entry[1]) is str
               for ch in stripes for entry in ch)
    assert sum(sum(ch) for ch in channel_work(tasks, nchannels)) == sum(sizes)


def test_ring_task_default_algorithm_and_keyword_only_pat_simple():
    task = RingTask(0, "LL", 0, (8192,))
    assert task.algorithm == "RING"
    assert task == RingTask(0, "LL", 0, (8192,), "RING")
    assert task != RingTask(0, "LL", 0, (8192,), "PAT")

    with pytest.raises(TypeError):
        plan_allgather([8192, 8192], 2, 2, H800_RING, H800_PAT)
    with pytest.raises(TypeError):
        list(_plan_runs([8192, 8192], 2, 2, H800_RING, H800_PAT))
    with pytest.raises(TypeError):
        ranked_ring_plan("allgather", [[8192, 8192]] * 2, 2, 2, H800_RING, True, H800_PAT)


def test_h800_primary_crossover_and_metadata_pat_selection():
    sizes_pat = [1856 * 1024, 8192, 8192]
    tasks_pat = plan_allgather(sizes_pat, 2, 2, H800_RING, pat_simple=H800_PAT)
    _check_stripe_invariants(tasks_pat, sizes_pat, 2)
    assert tasks_pat == [
        RingTask(1, "Simple", 0, (8192,), "PAT"),
        RingTask(2, "Simple", 0, (8192,), "PAT"),
        RingTask(0, "Simple", 0, (933888, 966656), "PAT"),
    ]
    assert channel_stripes(tasks_pat, 2) == [
        [(8192, "Simple"), (8192, "Simple"), (933888, "Simple")],
        [(966656, "Simple")],
    ]

    sizes_ring = [1920 * 1024, 8192, 8192]
    tasks_ring = plan_allgather(sizes_ring, 2, 2, H800_RING, pat_simple=H800_PAT)
    _check_stripe_invariants(tasks_ring, sizes_ring, 2)
    assert tasks_ring == [
        RingTask(1, "Simple", 0, (8192,), "PAT"),
        RingTask(2, "Simple", 0, (8192,), "PAT"),
        RingTask(0, "Simple", 0, (966656, 999424), "RING"),
    ]
    assert channel_stripes(tasks_ring, 2) == [
        [(8192, "Simple"), (8192, "Simple"), (966656, "Simple")],
        [(999424, "Simple")],
    ]

    # Uniform grouped ranked_ring_plan matches the host planner on eligible DP2 cross-server groups.
    plan_pat = ranked_ring_plan("allgather", [sizes_pat, sizes_pat], 2, 2, H800_RING, True, pat_simple=H800_PAT)
    plan_ring = ranked_ring_plan("allgather", [sizes_ring, sizes_ring], 2, 2, H800_RING, True, pat_simple=H800_PAT)
    assert plan_pat.mode == "uniform_grouped" and plan_pat.grouped_tasks == tuple(tasks_pat)
    assert plan_ring.mode == "uniform_grouped" and plan_ring.grouped_tasks == tuple(tasks_ring)


def test_h800_four_tensor_crossover_keeps_metadata_pat_and_flips_primary():
    for primary_kib, expected_primary_algo in [(1856, "PAT"), (1920, "RING")]:
        sizes = [primary_kib * 1024, 8192, 8192, 32768]
        tasks = plan_allgather(sizes, 2, 2, H800_RING, pat_simple=H800_PAT)
        _check_stripe_invariants(tasks, sizes, 2)
        assert [(t.issue_index, t.algorithm, t.protocol) for t in tasks] == [
            (1, "PAT", "Simple"),
            (2, "PAT", "Simple"),
            (3, "PAT", "Simple"),
            (0, expected_primary_algo, "Simple"),
        ]


def test_h800_one_and_two_task_controls_choose_ring_primary_at_1mib():
    one_mib = 1 << 20
    one_task = plan_allgather([one_mib], 2, 2, H800_RING, pat_simple=H800_PAT)
    assert one_task == plan_allgather([one_mib], 2, 2, H800_RING)
    assert one_task == [RingTask(0, "Simple", 0, (524288, 524288), "RING")]

    two_mixed = [one_mib, 8192]
    tasks_mixed = plan_allgather(two_mixed, 2, 2, H800_RING, pat_simple=H800_PAT)
    assert tasks_mixed == plan_allgather(two_mixed, 2, 2, H800_RING)
    assert tasks_mixed == [
        RingTask(1, "LL", 0, (8192,), "RING"),
        RingTask(0, "Simple", 0, (507904, 540672), "RING"),
    ]
    plan_mixed = ranked_ring_plan("allgather", [two_mixed, two_mixed], 2, 2, H800_RING, True, pat_simple=H800_PAT)
    assert plan_mixed == ranked_ring_plan("allgather", [two_mixed, two_mixed], 2, 2, H800_RING, True)

    two_equal = [one_mib, one_mib]
    tasks_equal = plan_allgather(two_equal, 2, 2, H800_RING, pat_simple=H800_PAT)
    assert tasks_equal == plan_allgather(two_equal, 2, 2, H800_RING)
    assert [(t.algorithm, t.protocol) for t in tasks_equal] == [("RING", "Simple"), ("RING", "Simple")]

    # Three-task group at 1 MiB crosses to waves=2 and selects PAT for primary and metadata.
    three_tasks = plan_allgather([one_mib, 8192, 8192], 2, 2, H800_RING, pat_simple=H800_PAT)
    assert [(t.issue_index, t.algorithm, t.protocol) for t in three_tasks] == [
        (1, "PAT", "Simple"),
        (2, "PAT", "Simple"),
        (0, "PAT", "Simple"),
    ]


def test_pat_uses_simple_weight_and_channel_threshold():
    # Simple threshold (512 * 64 = 32768) keeps 20000 B (traffic 40000 B) on one channel;
    # Ring LL threshold (512 * 8 * 2 = 8192) and 4x weight would split it across two channels.
    ll_record = {"LL": (10, 10), "LL128": (0, 0), "Simple": (0, 0)}
    simple_record = {"LL": (0, 0), "LL128": (0, 0), "Simple": (1, 100)}
    [ll_task] = plan_allgather([20000], 2, 2, ll_record)
    [simple_task] = plan_allgather([20000], 2, 2, simple_record)
    [pat_task] = plan_allgather([20000], 2, 2, ll_record, pat_simple=(1, 100))

    assert len(ll_task.stripes) == 2 and ll_task.protocol == "LL"
    assert pat_task.protocol == simple_task.protocol == "Simple"
    assert pat_task.first_channel == simple_task.first_channel == 0
    assert pat_task.stripes == simple_task.stripes == (20000,)
    assert pat_task.algorithm == "PAT" and simple_task.algorithm == "RING"


def test_pat_ring_exact_and_float32_ties_prefer_ring():
    # Exact tie at waves=2, traffic=1_000_000: Ring 20*2 + 20 = 60.0 == PAT 20*1 + 40 = 60.0.
    record = {"LL": (0, 0), "LL128": (0, 0), "Simple": (20, 50)}
    pat = (20, 25)
    for primary, expected in [(499_999, "PAT"), (500_000, "RING"), (500_001, "RING")]:
        tasks = plan_allgather([primary, 1, 1], 2, 2, record, pat_simple=pat)
        primary_task = next(t for t in tasks if t.issue_index == 0)
        assert primary_task.algorithm == expected and primary_task.protocol == "Simple"

    # Float32 narrowing tie: 100.0 + 2**-19 exceeds 100.0 in float64 but rounds to 100.0 in float32.
    f32_record = {"LL": (0, 0), "LL128": (0, 0), "Simple": (16, 100.0)}
    tie_tasks = plan_allgather([10_000_000, 1, 1], 2, 2, f32_record, pat_simple=(32, 100.0 + 2**-19))
    win_tasks = plan_allgather([10_000_000, 1, 1], 2, 2, f32_record, pat_simple=(32, 100.0 + 2**-16))
    assert next(t for t in tie_tasks if t.issue_index == 0).algorithm == "RING"
    assert next(t for t in win_tasks if t.issue_index == 0).algorithm == "PAT"


def test_pat_latency_batch_ceil_waves_div_8():
    # Identical bandwidth makes latency count decisive:
    # 16 tasks on 2 channels -> waves=8 -> PAT latCount=1 (50 < 80);
    # 17 tasks on 2 channels -> waves=9 -> PAT latCount=2 (100 > 90).
    record = {"LL": (0, 0), "LL128": (0, 0), "Simple": (10, 100)}
    pat = (50, 100)
    tasks_w8 = plan_allgather([1024] * 16, 2, 2, record, pat_simple=pat)
    tasks_w9 = plan_allgather([1024] * 17, 2, 2, record, pat_simple=pat)
    assert {t.algorithm for t in tasks_w8} == {"PAT"}
    assert {t.algorithm for t in tasks_w9} == {"RING"}


def test_select_ring_format_preserves_public_semantics():
    assert select_ring_format(32768, 2, H800_RING) == "LL"
    assert select_ring_format(2 * 1856 * 1024, 2, H800_RING) == "Simple"
    tie = {"Simple": (1, 100), "LL128": (1, 100), "LL": (1, 100)}
    for expected in ("LL", "LL128", "Simple"):
        assert select_ring_format(4096, 1, tie) == expected
        tie[expected] = (0, 0)
    with pytest.raises(NoEligibleRingProtocol):
        select_ring_format(8192, 1, UNUSABLE_RING)
    with pytest.raises(ValueError, match="protocol timing") as err:
        select_ring_format(10**40, 1, H800_RING)
    assert isinstance(err.value.__cause__, OverflowError)


def test_missing_or_ineligible_pat_entries_keep_ring_behavior():
    sizes = [1856 * 1024, 8192, 8192]
    ring_only = plan_allgather(sizes, 2, 2, H800_RING)
    assert ring_only == [
        RingTask(1, "LL", 0, (8192,), "RING"),
        RingTask(2, "LL", 0, (8192,), "RING"),
        RingTask(0, "Simple", 0, (917504, 983040), "RING"),
    ]
    assert plan_allgather(sizes, 2, 2, H800_RING, pat_simple=None) == ring_only
    for ineligible_pat in [(0, 0), (17.6, 0), (0, 1e-50), (0, 1e-37), (FLT_MAX, 1)]:
        assert plan_allgather(sizes, 2, 2, H800_RING, pat_simple=ineligible_pat) == ring_only
    assert plan_allgather(sizes, 2, 2, None, pat_simple=H800_PAT) == plan_allgather(sizes, 2, 2, None)


@pytest.mark.parametrize("op,rows,n,nchannels,record,cross_server", [
    ("allgather", [[1856 * 1024, 8192, 8192]] * 2, 2, 2, H800_RING, False),
    ("allgather", [[1856 * 1024, 8192, 8192]] * 4, 4, 2, H800_RING, True),
    ("allgather", [[1856 * 1024, 8192, 8192]] * 2, 2, 1, H800_RING, True),
    ("allgather", [[1856 * 1024, 8192, 8192]] * 2, 2, 4, H800_RING, True),
    ("allgather", [[1856 * 1024, 8192, 8192]] * 2, 2, 8, H800_RING, True),
    ("allgather", [[1856 * 1024, 8192, 8192]] * 2, 2, 2, None, True),
    ("allgather", [[1856 * 1024, 8192, 8192], [1856 * 1024, 8192, 4096]], 2, 2, H800_RING, True),
    ("reducescatter", [[1856 * 1024, 8192, 8192]] * 2, 2, 2, H800_RING, True),
    ("allgather", [[1856 * 1024]] * 2, 2, 2, H800_RING, True),
    ("allgather", [[0, 0, 0]] * 2, 2, 2, H800_RING, True),
])
def test_ineligible_ranked_ring_scopes_are_unchanged(op, rows, n, nchannels, record, cross_server):
    baseline = ranked_ring_plan(op, rows, n, nchannels, record, cross_server)
    with_pat = ranked_ring_plan(op, rows, n, nchannels, record, cross_server, pat_simple=H800_PAT)
    assert with_pat == baseline
    assert all(t.algorithm == "RING" for t in with_pat.grouped_tasks)


@pytest.mark.parametrize("n,nchannels,record,cross_server", [
    (2, 2, H800_RING, False),
    (4, 2, H800_RING, True),
    (2, 4, H800_RING, True),
    (2, 2, None, True),
])
def test_ineligible_uniform_grouped_helper_scopes_are_unchanged(n, nchannels, record, cross_server):
    sizes = [1856 * 1024, 8192, 8192]
    baseline = plan_uniform_grouped_allgather(sizes, n, nchannels, record, cross_server=cross_server)
    with_pat = plan_uniform_grouped_allgather(sizes, n, nchannels, record, cross_server=cross_server,
                                              pat_simple=H800_PAT)
    assert with_pat == baseline
    assert all(t.algorithm == "RING" for t in with_pat)


def test_unusable_ring_record_behavior_preserved_with_pat():
    rows = [[1856 * 1024, 8192, 8192]] * 2
    assert (ranked_ring_plan("allgather", rows, 2, 2, UNUSABLE_RING, False, pat_simple=H800_PAT)
            == ranked_ring_plan("allgather", rows, 2, 2, None, False))
    with pytest.raises(NoEligibleRingProtocol):
        ranked_ring_plan("allgather", rows, 2, 2, UNUSABLE_RING, True, pat_simple=H800_PAT)


@pytest.mark.parametrize("bad_pat", [
    "12", b"12", (17.6,), (17.6, 36, 0), (-1, 36), (17.6, -1),
    (True, 36), (17.6, False), (float("nan"), 36), (17.6, float("inf")), (10**400, 36),
])
def test_invalid_pat_simple_rejected(bad_pat):
    with pytest.raises(ValueError, match="pat_simple"):
        plan_allgather([8192, 8192], 2, 2, H800_RING, pat_simple=bad_pat)
    with pytest.raises(ValueError, match="pat_simple"):
        ranked_ring_plan("allgather", [[8192, 8192]] * 2, 2, 2, H800_RING, True, pat_simple=bad_pat)

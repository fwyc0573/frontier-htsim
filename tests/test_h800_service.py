"""Check H800 service accounting independently of transport execution."""

import pytest

from collective_sim_core import predictor
from collective_sim_core.h800_service import estimate_service_ms
from collective_sim_core.schema import Scenario


def rail(n, **changes):
    ranks = n if n != 32 else 4
    collective = dict(kind="allgather", domain_dims=["DP"], placement_order=["TP", "DP"],
                      allgather_model="nccl_ring", reducescatter_model="nccl_ring",
                      rank_tensor_bytes=[[524288, 2048, 2048]] * n, nchannels=16,
                      exclude_intra_server=True, use_triggers=True)
    if n == 32:
        collective.update(domain_dims=["EP"], participant_ranks=list(range(n)))
    return Scenario.from_dict(dict(scenario_profile="h800_rail", cluster=dict(servers=ranks, gpus_per_server=8),
                                  parallelism=dict(tp=8, dp=ranks), collective=collective | changes))


@pytest.mark.parametrize("n", [2, 4, 32])
def test_transport_is_retained(monkeypatch, n):
    sc = rail(n)
    raw = dict(expected_flows=2, finished_flows=2, makespan_us=42.0)
    monkeypatch.setattr(predictor, "run_htsim_runner", lambda **kwargs: raw)
    result = predictor.predict_collective_time(sc)
    b = result["breakdown"]
    assert b["raw_network_ms"] == 0.042
    assert b["service_ms"] > 0
    assert result["predicted_time_ms"] == max(b["network_ms"], b["intra_server_ms"]) + b["service_ms"]
    assert result["assumptions"]["protocol_source"] == ("tuning_record" if n == 2 else "unframed")


@pytest.mark.parametrize("n", [2, 4, 32])
@pytest.mark.parametrize("uneven", [True, False])
def test_reduce_scatter_shard_semantics(n, uneven):
    rows = [[8192]] * n
    if uneven:
        rows[0] = [4096]
    cost = estimate_service_ms(rail(n, kind="reducescatter", rank_tensor_bytes=rows))
    assert cost > 0
    if n == 32 and not uneven:
        scalar = rail(n, kind="reducescatter", tensor_bytes=8192, rank_tensor_bytes=None)
        assert estimate_service_ms(scalar) == cost


@pytest.mark.parametrize("changes", [
    dict(nchannels=8), dict(intra_server_combine_rule="sum"), dict(rank_tensor_bytes=[[1], [2]]),
    dict(rank_tensor_bytes=[[0, 0, 0], [0, 0, 0]]), dict(placement_order=["DP", "TP"]),
])
def test_uncalibrated_scenarios(changes):
    assert estimate_service_ms(rail(2, **changes)) == 0


def test_grouped_pat_transition():
    def cost(kib):
        return estimate_service_ms(rail(2, rank_tensor_bytes=[[kib * 1024, 4096, 4096]] * 2))
    assert cost(1856) > cost(1920)


def test_ragged_broadcast_work_includes_other_roots():
    large, small = [2**20, 4096, 4096], [8192, 32, 32]
    one = rail(4, rank_tensor_bytes=[large, small, small, small])
    two = rail(4, rank_tensor_bytes=[large, large, small, small])
    assert estimate_service_ms(two) > estimate_service_ms(one) > 0


@pytest.mark.parametrize("n", [2, 4, 32])
def test_uniform_spelling_does_not_change_pricing(n):
    ranked = rail(n)
    plain = rail(n, tensor_bytes=[524288, 2048, 2048], rank_tensor_bytes=None)
    assert ranked.allgather_group_diagnostics() == plain.allgather_group_diagnostics()
    assert estimate_service_ms(ranked) == estimate_service_ms(plain) > 0
    ranked_rs = rail(n, kind="reducescatter", rank_tensor_bytes=[[8192]] * n)
    for size in (8192, [8192]):
        plain_rs = rail(n, kind="reducescatter", tensor_bytes=size, rank_tensor_bytes=None)
        plain_rs.validate()
        assert estimate_service_ms(ranked_rs) == estimate_service_ms(plain_rs) > 0


def test_dp2_explicit_effective_channels():
    assert estimate_service_ms(rail(2, nchannels=2)) == estimate_service_ms(rail(2)) > 0


def test_ep32_world_layout():
    explicit = rail(32)
    world = Scenario.from_dict(dict(
        scenario_profile="h800_rail", cluster=dict(servers=4, gpus_per_server=8),
        parallelism=dict(ep=32), collective=dict(
            kind="allgather", domain_dims=["EP"], placement_order=["EP"],
            allgather_model="nccl_ring", rank_tensor_bytes=[[524288, 2048, 2048]] * 32,
            nchannels=16, use_triggers=True, exclude_intra_server=True)))
    assert estimate_service_ms(world) == estimate_service_ms(explicit) > 0

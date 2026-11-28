"""A named scenario profile supplies the hardware sections of `Scenario.from_dict`.

Precedence, field by field: the dataclass defaults, then the named profile, then
an explicit field of the scenario. The profile is built for the scenario's own
server count. Protocol and collective fields never come from a profile. These
tests need no simulator binary.
"""

from dataclasses import asdict
from pathlib import Path
import sys

import pytest


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from collective_sim_core import list_scenario_profiles  # noqa: E402
from collective_sim_core.schema import (  # noqa: E402
    CollectiveConfig,
    IntraServerConfig,
    NetworkConfig,
    TopologyConfig,
    Scenario,
)


def data(servers=2, profile=None, **sections):
    scenario = {
        "cluster": {"servers": servers, "gpus_per_server": 8},
        "parallelism": {"tp": 1, "cp": 1, "dp": 1, "ep": 8 * servers},
        "collective": {"kind": "allgather", "tensor_bytes": 1 << 20,
                       "domain_dims": ["ep"], "placement_order": ["tp", "cp", "dp", "ep"]},
        **sections,
    }
    if profile is not None:
        scenario["scenario_profile"] = profile
    return scenario


def test_without_a_profile_the_sections_are_the_explicit_fields_over_the_defaults():
    sc = Scenario.from_dict(data(topology={"servers_per_tor": 4}, network={"q": 256},
                                 intra_server={"nvlink_latency_us": 0.7}))
    assert sc.topology == TopologyConfig(servers_per_tor=4)
    assert sc.network == NetworkConfig(q=256)
    assert sc.intra_server == IntraServerConfig(nvlink_latency_us=0.7)


@pytest.mark.parametrize("servers, servers_per_tor", [(2, 2), (16, 8)])
def test_a_profile_supplies_the_hardware_sections_for_the_actual_server_count(servers, servers_per_tor):
    sc = Scenario.from_dict(data(servers=servers, profile="h800_rail"))
    assert sc.topology.servers_per_tor == servers_per_tor
    assert (sc.topology.spines, sc.topology.paths) == (8, 8)
    assert (sc.network.linkspeed_mbps, sc.network.cwnd) == (200_000, 32)
    assert sc.intra_server.model == "nvlink_analytic"
    assert (sc.intra_server.nvlink_one_way_bw_GBps, sc.intra_server.nvlink_latency_us) == (200.0, 0.6)


@pytest.mark.parametrize("profile", ["h800_rail", "h800_fattree"])
def test_both_h800_profiles_carry_the_h800_nic(profile):
    sc = Scenario.from_dict(data(profile=profile))
    assert (sc.network.linkspeed_mbps, sc.network.cwnd) == (200_000, 32)


def test_an_explicit_field_overrides_the_profile_and_the_rest_stays_from_the_profile():
    profiled = Scenario.from_dict(data(profile="h800_rail"))
    sc = Scenario.from_dict(data(profile="h800_rail", topology={"spines": 16},
                                 intra_server={"nvlink_one_way_bw_GBps": 300.0}))
    assert asdict(sc.topology) == {**asdict(profiled.topology), "spines": 16}
    assert asdict(sc.intra_server) == {**asdict(profiled.intra_server), "nvlink_one_way_bw_GBps": 300.0}
    assert sc.network == profiled.network


@pytest.mark.parametrize("network, cwnd", [
    ({}, 32),
    ({"linkspeed_mbps": 800_000}, 128),
    ({"linkspeed_mbps": 800_000, "cwnd": 40}, 40),
    ({"q": 256}, 32),
])
def test_the_window_is_derived_again_only_for_an_overriding_link_speed(network, cwnd):
    assert Scenario.from_dict(data(profile="h800_rail", network=network)).network.cwnd == cwnd


def test_collective_fields_never_come_from_a_profile():
    raw = data()["collective"]
    assert Scenario.from_dict(data(profile="h800_rail")).collective == CollectiveConfig(**raw)


def test_a_profile_for_a_different_server_width_is_rejected():
    scenario = data(profile="h800_rail")
    scenario["cluster"]["gpus_per_server"] = 4
    with pytest.raises(ValueError, match="describes servers with 8 GPUs; the cluster has 4"):
        Scenario.from_dict(scenario)


def test_an_unknown_profile_is_rejected():
    with pytest.raises(KeyError, match="unknown scenario profile 'b200_rail'"):
        Scenario.from_dict(data(profile="b200_rail"))


def test_the_h200_profile_is_registered_with_its_nvlink_values():
    assert "h200_rail" in list_scenario_profiles()
    sc = Scenario.from_dict(data(profile="h200_rail"))
    assert sc.intra_server == IntraServerConfig(model="nvlink_analytic", nvlink_one_way_bw_GBps=450.0,
                                                nvlink_latency_us=0.5, nvlink_efficiency=0.8)
    assert (sc.network.linkspeed_mbps, sc.network.cwnd) == (400_000, 64)

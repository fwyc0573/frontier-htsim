"""A scenario's hardware values reach htsim_ndp only in the form it reads.

Callers such as Frontier pass the topology, network and NVLink values as given. The
runner hands the counts to htsim_ndp as integer text, so `Scenario.validate` takes only
an integer there, and only a finite number for an NVLink term. The runner spec writes
each NVLink term as a float. These tests need no simulator binary.
"""

import json
from pathlib import Path
import re
import sys

import pytest


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from collective_sim_core.predictor import predict_collective_time  # noqa: E402
from collective_sim_core.schema import Scenario  # noqa: E402


def data(profile=None, **sections):
    scenario = {
        "cluster": {"servers": 2, "gpus_per_server": 8},
        "parallelism": {"tp": 1, "cp": 1, "dp": 1, "ep": 16},
        "collective": {"kind": "allgather", "tensor_bytes": 1 << 20, "exclude_intra_server": True,
                       "domain_dims": ["EP"], "placement_order": ["TP", "CP", "DP", "EP"]},
        **sections,
    }
    if profile is not None:
        scenario["scenario_profile"] = profile
    return scenario


COUNT_FIELDS = [("topology", name) for name in ("spines", "servers_per_tor", "paths", "podsize", "tor_down",
                                                 "tor_up", "fattree_oversub")] + [
    ("network", name) for name in ("linkspeed_mbps", "mtu", "q", "cwnd")]
COUNTS = [(section, name, value) for section, name in COUNT_FIELDS for value in (True, 2.5)] + [
    ("network", "mtu", "9216"), ("network", "linkspeed_mbps", "400000"), ("network", "linkspeed_mbps", 400000.0)]


@pytest.mark.parametrize("profile", [None, "h800_rail"])
@pytest.mark.parametrize(("section", "name", "value"), COUNTS)
def test_a_count_must_be_an_integer(profile, section, name, value):
    with pytest.raises(ValueError, match=f"^{section}.{name} must be an integer, got {re.escape(repr(value))}$"):
        Scenario.from_dict(data(profile, **{section: {name: value}})).validate()


# The window is derived from the speed only when no window is given; the speed is checked either way.
@pytest.mark.parametrize("profile", [None, "h800_rail"])
def test_a_speed_given_with_a_window_must_be_an_integer(profile):
    with pytest.raises(ValueError, match="^network.linkspeed_mbps must be an integer, got '400000'$"):
        Scenario.from_dict(data(profile, network={"linkspeed_mbps": "400000", "cwnd": 64})).validate()


@pytest.mark.parametrize("profile", [None, "h800_rail"])
def test_an_integer_speed_without_a_window_derives_the_window(profile):
    assert Scenario.from_dict(data(profile, network={"linkspeed_mbps": 800000})).network.cwnd == 128


@pytest.mark.parametrize(("name", "value"), [
    ("nvlink_latency_us", True), ("nvlink_efficiency", "0.8"), ("nvlink_one_way_bw_GBps", 10**400),
    ("nvlink_allreduce_launch_overhead_us", float("nan")), ("nvlink_alltoall_launch_overhead_us", float("inf")),
])
def test_an_nvlink_term_must_be_a_finite_number(name, value):
    with pytest.raises(ValueError, match=f"^intra_server.{name} must be a finite number, got "):
        Scenario.from_dict(data(intra_server={"model": "nvlink_analytic", name: value})).validate()


def test_a_rejected_value_stops_the_prediction_before_any_input_is_written(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "tm.cm").write_text("kept\n")
    with pytest.raises(ValueError, match="^network.q must be an integer, got True$"):
        predict_collective_time(data(network={"q": True}, runner={"out_dir": str(out)}))
    assert (out / "tm.cm").read_text() == "kept\n"


def test_the_runner_spec_writes_an_integer_nvlink_term_as_the_float_it_stands_for():
    def runner_spec(**terms):
        return json.dumps(Scenario.from_dict(data(intra_server={"model": "nvlink_analytic", **terms})).to_runner_spec())

    as_integers = runner_spec(nvlink_latency_us=2, nvlink_one_way_bw_GBps=450, nvlink_efficiency=1)
    assert as_integers == runner_spec(nvlink_latency_us=2.0, nvlink_one_way_bw_GBps=450.0, nvlink_efficiency=1.0)
    assert '"intra_server": {"nvlink_latency_us": 2.0, "nvlink_bw_GBps": 450.0}' in as_integers

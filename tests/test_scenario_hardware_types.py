"""A scenario's hardware values reach htsim_ndp only in the form it reads.

Callers such as Frontier pass the topology, network and NVLink values as given. The
runner hands the counts to htsim_ndp as integer text, so `Scenario.validate` takes only
an integer there, and only a finite number for an NVLink term. The runner spec writes each
delay as whole nanoseconds and each NVLink term as a float, and the prediction reports the
terms as those floats. These tests need no simulator binary.
"""

import json
from pathlib import Path
import re
import sys

import pytest


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from collective_sim_core.intra_server_model import estimate_intra_server_ms  # noqa: E402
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


ALLTOALL = {"kind": "alltoall", "tensor_bytes": 1 << 20, "exclude_intra_server": True,
            "domain_dims": ["EP"], "placement_order": ["TP", "CP", "DP", "EP"]}
ALLREDUCE = {**ALLTOALL, "kind": "allreduce"}
LAUNCH_TERMS = [(ALLREDUCE, "nvlink_allreduce_launch_overhead_us"), (ALLTOALL, "nvlink_alltoall_launch_overhead_us")]
# One 8-GPU server all-reducing 65536 bytes moves 2 * 7/8 of them per rank over NVLink.
LOCAL_ALLREDUCE = {"cluster": {"servers": 1, "gpus_per_server": 8}, "parallelism": {"tp": 1, "cp": 1, "dp": 1, "ep": 8},
                   "collective": {**ALLREDUCE, "tensor_bytes": 65536}}
LOCAL_BYTES_PER_RANK = 114688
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


def test_an_nvlink_time_beyond_float_range_stops_the_prediction_before_any_input_is_written(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "tm.cm").write_text("kept\n")
    terms = {"model": "nvlink_analytic", "nvlink_latency_us": 1e308, "nvlink_alltoall_launch_overhead_us": 1e308}
    with pytest.raises(ValueError, match="^the intra_server terms give a non-finite NVLink time, got inf ms$"):
        predict_collective_time(data(collective=ALLTOALL, intra_server=terms, runner={"out_dir": str(out)}))
    assert (out / "tm.cm").read_text() == "kept\n"


def test_the_runner_spec_writes_an_integer_nvlink_term_as_the_float_it_stands_for():
    def runner_spec(**terms):
        return json.dumps(Scenario.from_dict(data(intra_server={"model": "nvlink_analytic", **terms})).to_runner_spec())

    as_integers = runner_spec(nvlink_latency_us=2, nvlink_one_way_bw_GBps=450, nvlink_efficiency=1)
    assert as_integers == runner_spec(nvlink_latency_us=2.0, nvlink_one_way_bw_GBps=450.0, nvlink_efficiency=1.0)
    assert '"intra_server": {"nvlink_latency_us": 2.0, "nvlink_bw_GBps": 450.0}' in as_integers


def test_one_validated_value_gives_one_runner_spec_and_one_reported_term():
    def outputs(latency_ns, switch_latency_ns, nvlink_latency_us):
        scenario = Scenario.from_dict(data(
            collective=ALLTOALL, topology={"latency_ns": latency_ns, "switch_latency_ns": switch_latency_ns},
            intra_server={"model": "nvlink_analytic", "nvlink_latency_us": nvlink_latency_us}))
        return json.dumps(scenario.to_runner_spec()), json.dumps(estimate_intra_server_ms(scenario))

    spec, estimate = outputs(800.0, 1200.0, 2)
    assert (spec, estimate) == outputs(800, 1200, 2.0)
    assert '"latency_ns": 800, "switch_latency_ns": 1200' in spec
    assert '"nvlink_latency_us": 2.0,' in estimate


@pytest.mark.parametrize(("collective", "name"), LAUNCH_TERMS)
def test_an_integer_launch_overhead_gives_the_estimate_of_the_float_it_stands_for(collective, name):
    def estimate(overhead):
        scenario = Scenario.from_dict(data(collective=collective, intra_server={"model": "nvlink_analytic", name: overhead}))
        return json.dumps(estimate_intra_server_ms(scenario))

    assert estimate(3) == estimate(3.0)


@pytest.mark.parametrize(("collective", "name"), LAUNCH_TERMS)
@pytest.mark.parametrize("overhead", [int(1e308), 1e308], ids=["integer", "float"])
def test_a_launch_term_beyond_float_range_is_rejected_whatever_the_overhead_type(collective, name, overhead):
    scenario = Scenario.from_dict(data(collective=collective, intra_server={"model": "nvlink_analytic", name: overhead}))
    with pytest.raises(ValueError, match="^the intra_server terms give a non-finite NVLink time, got inf ms$"):
        estimate_intra_server_ms(scenario)


def local_allreduce(bw_GBps, efficiency):
    return Scenario.from_dict(data(**LOCAL_ALLREDUCE, intra_server={
        "model": "nvlink_analytic", "nvlink_one_way_bw_GBps": bw_GBps, "nvlink_efficiency": efficiency,
        "nvlink_latency_us": 0.0, "nvlink_allreduce_launch_overhead_us": 0.0}))


@pytest.mark.parametrize(("bw_GBps", "efficiency", "bw_Bps"), [(450.0, 1e-7, 45e3), (1e303, 1e-303, 1e9)])
def test_the_nvlink_transfer_runs_at_the_one_way_bandwidth_times_the_efficiency(bw_GBps, efficiency, bw_Bps):
    ms, assumptions = estimate_intra_server_ms(local_allreduce(bw_GBps, efficiency))
    assert assumptions["estimated_bytes_per_rank"] == LOCAL_BYTES_PER_RANK
    assert ms == pytest.approx(LOCAL_BYTES_PER_RANK / bw_Bps * 1e3, rel=1e-12)


@pytest.mark.parametrize(("bw_GBps", "efficiency", "bw_Bps"), [(1e308, 1.0, "inf"), (5e-324, 0.5, "0.0")])
def test_an_effective_nvlink_bandwidth_outside_float_range_is_rejected(bw_GBps, efficiency, bw_Bps):
    with pytest.raises(ValueError, match=f"^the intra_server terms give an effective NVLink bandwidth of {bw_Bps} B/s; "):
        estimate_intra_server_ms(local_allreduce(bw_GBps, efficiency))


def test_a_transfer_time_beyond_float_range_is_rejected():
    with pytest.raises(ValueError, match="^the intra_server terms give a non-finite NVLink time, got inf ms$"):
        estimate_intra_server_ms(local_allreduce(450.0, 1e-314))

"""The rail topology takes its link delays from the scenario.

`-rail` builds its links from the command line, so the scenario's `latency_ns` and
`switch_latency_ns` reach the simulator as `-hop_latency` and `-switch_latency` in
microseconds, and a microsecond field in the runner spec overrides them. The command
is captured before the simulator starts, but the runner still requires the built
binary (`cd sim && make -j"$(nproc)"`).
"""

import json
import sys
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO))

import htsim_runner  # noqa: E402
from collective_sim_core.schema import Scenario  # noqa: E402


pytestmark = pytest.mark.skipif(not htsim_runner.HTSIM_BIN.exists(), reason="htsim_ndp is not built")


class Launched(Exception):
    pass


def scenario(topology, *, servers=2, gpus_per_server=8, tensor_bytes=1 << 20):
    return Scenario.from_dict({
        "cluster": {"servers": servers, "gpus_per_server": gpus_per_server},
        "parallelism": {"tp": 1, "cp": 1, "dp": 1, "ep": servers * gpus_per_server},
        "collective": {"kind": "allgather", "tensor_bytes": tensor_bytes,
                       "domain_dims": ["EP"], "placement_order": ["TP", "CP", "DP", "EP"]},
        "topology": topology,
    })


def launched_command(tmp_path, monkeypatch, topology, **raw_topology):
    """The simulator command for a valid scenario whose runner spec then takes `raw_topology`."""
    spec = scenario(topology).to_runner_spec()
    spec["topology"].update(raw_topology)
    spec_path = tmp_path / "scenario.json"
    spec_path.write_text(json.dumps(spec))

    def launch(cmd, **_):
        raise Launched(cmd)

    monkeypatch.setattr(htsim_runner, "_run_with_heartbeat", launch)
    with pytest.raises(Launched) as launched:
        htsim_runner.main(["--spec", str(spec_path), "--out-dir", str(tmp_path / "out")])
    return launched.value.args[0]


def latency_flags(tmp_path, monkeypatch, *, latency_ns, switch_latency_ns, **raw_topology):
    cmd = launched_command(
        tmp_path, monkeypatch,
        {"kind": "rail", "latency_ns": latency_ns, "switch_latency_ns": switch_latency_ns}, **raw_topology)
    return {flag: float(cmd[cmd.index(flag) + 1]) for flag in ("-hop_latency", "-switch_latency")}


@pytest.mark.parametrize(("latency_ns", "switch_latency_ns"), [(800, 800), (1300, 2100), (0, 0)])
def test_the_scenario_delays_reach_the_rail_command(tmp_path, monkeypatch, latency_ns, switch_latency_ns):
    flags = latency_flags(tmp_path, monkeypatch, latency_ns=latency_ns, switch_latency_ns=switch_latency_ns)
    assert flags == {"-hop_latency": latency_ns / 1000, "-switch_latency": switch_latency_ns / 1000}


def test_a_microsecond_field_overrides_the_scenario_delay(tmp_path, monkeypatch):
    flags = latency_flags(tmp_path, monkeypatch, latency_ns=800, switch_latency_ns=800, hop_latency_us=2.5)
    assert flags == {"-hop_latency": 2.5, "-switch_latency": 0.8}


FAT_TREE = {"podsize": 16, "tor_down": 8, "tor_up": 8}


@pytest.mark.parametrize(("topology", "message"), [
    ({"kind": "rail", "latency_ns": -1000}, "latency_ns must be finite and >= 0"),
    ({"kind": "rail", "switch_latency_ns": float("nan")}, "switch_latency_ns must be finite and >= 0"),
    ({"kind": "fattree", **FAT_TREE, "latency_ns": 0}, "needs latency_ns > 0"),
    ({"kind": "fattree3", **FAT_TREE, "latency_ns": 0}, "needs latency_ns > 0"),
])
def test_the_scenario_rejects_a_delay_the_simulator_cannot_represent(topology, message):
    with pytest.raises(ValueError, match=message):
        scenario(topology).validate()


@pytest.mark.parametrize("raw_topology", [
    {"latency_ns": -1000},
    {"switch_latency_ns": -1},
    {"hop_latency_us": -1.0},
    {"hop_latency_us": float("nan")},
    {"switch_latency_us": float("inf")},
])
def test_a_negative_or_non_finite_raw_delay_is_rejected_before_launch(tmp_path, monkeypatch, raw_topology):
    with pytest.raises(ValueError, match="must be finite and >= 0"):
        launched_command(tmp_path, monkeypatch, {"kind": "rail"}, **raw_topology)


@pytest.mark.parametrize("kind", ["fattree", "fattree3"])
def test_a_fat_tree_rejects_a_zero_raw_link_delay_before_launch(tmp_path, monkeypatch, kind):
    topology = {"kind": kind, **FAT_TREE, "latency_ns": 800, "switch_latency_ns": 0}
    with pytest.raises(ValueError, match="needs latency_ns > 0"):
        launched_command(tmp_path, monkeypatch, topology, latency_ns=0)
    assert launched_command(tmp_path, monkeypatch, topology)


def test_a_rejected_delay_leaves_generated_rail_ocs_inputs_untouched(tmp_path):
    spec = scenario({"kind": "rail"}, gpus_per_server=2, tensor_bytes=1024).to_runner_spec()
    spec["topology"].update({"type": "rail_ocs", "spines": 2, "servers_per_tor": 2, "hop_latency_us": -1.0,
                             "rail_ocs": {"generate": True, "schedule": {"pairs": [[0, 1]]}}})
    spec_path = tmp_path / "scenario.json"
    spec_path.write_text(json.dumps(spec))
    out = tmp_path / "out"
    out.mkdir()
    inputs = [out / "rail_ocs.schedule", out / "rail_ocs.topo"]
    for path in inputs:
        path.write_text("kept\n")
    with pytest.raises(ValueError, match="hop_latency_us must be finite and >= 0"):
        htsim_runner.main(["--spec", str(spec_path), "--out-dir", str(out)])
    assert [path.read_text() for path in inputs] == ["kept\n", "kept\n"]

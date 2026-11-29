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


def run_runner(tmp_path, monkeypatch, spec, out, *cli):
    """The simulator command the runner would launch for `spec` and the CLI arguments `cli`."""
    spec_path = tmp_path / "scenario.json"
    spec_path.write_text(json.dumps(spec))

    def launch(cmd, **_):
        raise Launched(cmd)

    monkeypatch.setattr(htsim_runner, "_run_with_heartbeat", launch)
    with pytest.raises(Launched) as launched:
        htsim_runner.main(["--spec", str(spec_path), "--out-dir", str(out), *cli])
    return launched.value.args[0]


def launched_command(tmp_path, monkeypatch, topology, **raw_topology):
    """The simulator command for a valid scenario whose runner spec then takes `raw_topology`."""
    spec = scenario(topology).to_runner_spec()
    spec["topology"].update(raw_topology)
    return run_runner(tmp_path, monkeypatch, spec, tmp_path / "out")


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
WHOLE_NS = "must be a whole number of nanoseconds in 0..2147483647"
IN_US = "must be a number of microseconds in 0..2147483.647"


@pytest.mark.parametrize(("topology", "message"), [
    ({"kind": "rail", "latency_ns": -1000}, f"latency_ns {WHOLE_NS}"),
    ({"kind": "rail", "switch_latency_ns": float("nan")}, f"switch_latency_ns {WHOLE_NS}"),
    ({"kind": "rail", "switch_latency_ns": 2.5}, f"switch_latency_ns {WHOLE_NS}, got 2.5"),
    ({"kind": "rail", "latency_ns": True}, f"latency_ns {WHOLE_NS}, got True"),
    ({"kind": "rail", "latency_ns": "800"}, f"latency_ns {WHOLE_NS}, got '800'"),
    ({"kind": "rail", "switch_latency_ns": 2**31}, f"switch_latency_ns {WHOLE_NS}, got 2147483648"),
    ({"kind": "rail", "latency_ns": 10**400}, f"latency_ns {WHOLE_NS}, got 1000"),
    ({"kind": "fattree", **FAT_TREE, "latency_ns": 0.5}, f"latency_ns {WHOLE_NS}, got 0.5"),
    ({"kind": "fattree", **FAT_TREE, "latency_ns": None}, f"latency_ns {WHOLE_NS}, got None"),
    ({"kind": "fattree", **FAT_TREE, "latency_ns": 0}, "needs latency_ns > 0"),
    ({"kind": "fattree3", **FAT_TREE, "latency_ns": 0}, "needs latency_ns > 0"),
])
def test_the_scenario_rejects_a_delay_the_simulator_cannot_represent(topology, message):
    with pytest.raises(ValueError, match=message):
        scenario(topology).validate()


@pytest.mark.parametrize(("raw_topology", "message"), [
    ({"latency_ns": -1000}, f"latency_ns {WHOLE_NS}"),
    ({"switch_latency_ns": -1}, f"switch_latency_ns {WHOLE_NS}"),
    ({"latency_ns": 0.5}, f"latency_ns {WHOLE_NS}, got 0.5"),
    ({"latency_ns": True}, f"latency_ns {WHOLE_NS}, got True"),
    ({"switch_latency_ns": 2**31}, f"switch_latency_ns {WHOLE_NS}, got 2147483648"),
    ({"hop_latency_us": -1.0}, f"hop_latency_us {IN_US}, got -1.0"),
    ({"hop_latency_us": True}, f"hop_latency_us {IN_US}, got True"),
    ({"hop_latency_us": float("nan")}, f"hop_latency_us {IN_US}, got nan"),
    ({"switch_latency_us": float("inf")}, f"switch_latency_us {IN_US}, got inf"),
    ({"hop_latency_us": 1e20}, f"hop_latency_us {IN_US}, got 1e\\+20"),
    ({"switch_latency_us": 10**400}, f"switch_latency_us {IN_US}, got 1000"),
])
def test_a_raw_delay_the_simulator_cannot_represent_is_rejected_before_launch(
    tmp_path, monkeypatch, raw_topology, message,
):
    with pytest.raises(ValueError, match=message):
        launched_command(tmp_path, monkeypatch, {"kind": "rail"}, **raw_topology)


@pytest.mark.parametrize("left_out", ["omitted", "null"])
def test_a_topology_section_without_a_type_is_reported_missing_before_any_input_is_written(
    tmp_path, capsys, left_out,
):
    spec = scenario({"kind": "rail"}).to_runner_spec()
    if left_out == "omitted":
        del spec["topology"]["type"]
    else:
        spec["topology"]["type"] = None
    spec_path, out = tmp_path / "scenario.json", tmp_path / "out"
    spec_path.write_text(json.dumps(spec))
    out.mkdir()
    (out / "tm.cm").write_text("kept\n")
    assert htsim_runner.main(["--spec", str(spec_path), "--out-dir", str(out)]) == 2
    assert "missing required fields: ['topology']" in capsys.readouterr().err
    assert (out / "tm.cm").read_text() == "kept\n"


def test_a_scalar_topology_still_names_the_topology(tmp_path, monkeypatch):
    spec = scenario({"kind": "rail", "latency_ns": 1300}).to_runner_spec()
    section = spec.pop("topology")
    spec.update({key: value for key, value in section.items() if key != "type"}, topology=section["type"])
    cmd = run_runner(tmp_path, monkeypatch, spec, tmp_path / "out")
    assert float(cmd[cmd.index("-hop_latency") + 1]) == 1.3


def test_the_largest_delay_every_reader_holds_reaches_the_command(tmp_path, monkeypatch):
    flags = latency_flags(tmp_path, monkeypatch, latency_ns=2**31 - 1, switch_latency_ns=800)
    assert flags == {"-hop_latency": (2**31 - 1) / 1000, "-switch_latency": 0.8}
    flags = latency_flags(tmp_path, monkeypatch, latency_ns=800, switch_latency_ns=800,
                          switch_latency_us=(2**31 - 1) / 1000)
    assert flags == {"-hop_latency": 0.8, "-switch_latency": (2**31 - 1) / 1000}


@pytest.mark.parametrize("kind", ["fattree", "fattree3"])
def test_a_fat_tree_file_holds_a_whole_float_delay_as_an_integer(tmp_path, monkeypatch, kind):
    out = tmp_path / "out"
    spec = scenario({"kind": kind, **FAT_TREE}).to_runner_spec()
    spec["topology"].update(latency_ns=800.0, switch_latency_ns=1200.0)
    run_runner(tmp_path, monkeypatch, spec, out)
    [topo] = sorted(out.glob("*.topo"))
    delays = {line for line in topo.read_text().splitlines() if "Latency_ns" in line}
    assert delays == {"Downlink_Latency_ns 800", "Switch_Latency_ns 1200"}


@pytest.mark.parametrize("left_out", ["omitted", "null"])
def test_a_raw_delay_left_out_takes_the_runner_default(tmp_path, monkeypatch, left_out):
    """The runner spec reads a null field as an omitted one; both take the runner's 800 ns."""
    spec = scenario({"kind": "rail", "latency_ns": 1300, "switch_latency_ns": 2100}).to_runner_spec()
    for name in ("latency_ns", "switch_latency_ns"):
        if left_out == "omitted":
            del spec["topology"][name]
        else:
            spec["topology"][name] = None
    cmd = run_runner(tmp_path, monkeypatch, spec, tmp_path / "out")
    assert {flag: float(cmd[cmd.index(flag) + 1]) for flag in ("-hop_latency", "-switch_latency")} == {
        "-hop_latency": 0.8, "-switch_latency": 0.8}


@pytest.mark.parametrize(("nested", "hop_latency_us"), [("omitted", 1.3), ("null", 1.3), (0, 0.0)])
def test_a_raw_delay_left_out_takes_its_top_level_alias(tmp_path, monkeypatch, nested, hop_latency_us):
    """A null nested delay falls back to the legacy top-level field as an omitted one does; a set one wins."""
    spec = scenario({"kind": "rail"}).to_runner_spec()
    spec["latency_ns"] = 1300
    if nested == "omitted":
        del spec["topology"]["latency_ns"]
    else:
        spec["topology"]["latency_ns"] = None if nested == "null" else nested
    cmd = run_runner(tmp_path, monkeypatch, spec, tmp_path / "out")
    assert float(cmd[cmd.index("-hop_latency") + 1]) == hop_latency_us


@pytest.mark.parametrize("kind", ["fattree", "fattree3"])
def test_a_fat_tree_rejects_a_zero_raw_link_delay_before_launch(tmp_path, monkeypatch, kind):
    topology = {"kind": kind, **FAT_TREE, "latency_ns": 800, "switch_latency_ns": 0}
    with pytest.raises(ValueError, match="needs latency_ns > 0"):
        launched_command(tmp_path, monkeypatch, topology, latency_ns=0)
    assert launched_command(tmp_path, monkeypatch, topology)


def rail_ocs_spec(rail_ocs, **raw_topology):
    """A runner spec that generates its RailOCS schedule and topology files."""
    spec = scenario({"kind": "rail", "latency_ns": 1300, "switch_latency_ns": 2100},
                    gpus_per_server=2, tensor_bytes=1024).to_runner_spec()
    spec["topology"].update({"type": "rail_ocs", "spines": 2, "servers_per_tor": 2, **raw_topology,
                             "rail_ocs": {"generate": True, "schedule": {"pairs": [[0, 1]]}, **rail_ocs}})
    return spec


@pytest.mark.parametrize(("rail_ocs", "raw_topology", "message"), [
    ({}, {"hop_latency_us": -1.0}, f"hop_latency_us {IN_US}, got -1.0"),
    ({}, {"latency_ns": 0.5}, f"latency_ns {WHOLE_NS}, got 0.5"),
    ({"link_latency_ns": -1}, {}, f"rail_ocs.link_latency_ns {WHOLE_NS}"),
    ({"switch_latency_ns": -1}, {}, f"rail_ocs.switch_latency_ns {WHOLE_NS}"),
    ({"switch_latency_ns": 0.5}, {}, f"rail_ocs.switch_latency_ns {WHOLE_NS}, got 0.5"),
    ({"ocs_link_latency_ns": float("inf")}, {}, f"rail_ocs.ocs_link_latency_ns {WHOLE_NS}"),
])
def test_a_rejected_delay_leaves_generated_rail_ocs_inputs_untouched(
    tmp_path, monkeypatch, rail_ocs, raw_topology, message,
):
    out = tmp_path / "out"
    out.mkdir()
    inputs = [out / "rail_ocs.schedule", out / "rail_ocs.topo"]
    for path in inputs:
        path.write_text("kept\n")
    with pytest.raises(ValueError, match=message):
        run_runner(tmp_path, monkeypatch, rail_ocs_spec(rail_ocs, **raw_topology), out)
    assert [path.read_text() for path in inputs] == ["kept\n", "kept\n"]


def mixnet_spec(**mixnet):
    spec = scenario({"kind": "rail"}).to_runner_spec()
    spec["topology"].update({"type": "mixnet", "mixnet": {
        "eps_topo_file": "eps.topo", "ocs_schedule_file": "ocs.schedule", "ocs_planes": 1, **mixnet}})
    return spec


MIXNET_INPUTS = ("tm.cm", "ep_group.map", "mixnet.topo")


@pytest.mark.parametrize(("mixnet", "message"), [
    ({"ocs_link_latency_ns": 0.5}, f"mixnet.ocs_link_latency_ns {WHOLE_NS}, got 0.5"),
    ({"ocs_switch_latency_ns": -1}, f"mixnet.ocs_switch_latency_ns {WHOLE_NS}, got -1"),
    ({"ocs_link_latency_ns": True}, f"mixnet.ocs_link_latency_ns {WHOLE_NS}, got True"),
    ({"ocs_switch_latency_ns": 2**31}, f"mixnet.ocs_switch_latency_ns {WHOLE_NS}, got 2147483648"),
    ({"ocs_link_latency_ns": False}, f"mixnet.ocs_link_latency_ns {WHOLE_NS}, got False"),
    ({"ocs_switch_latency_ns": ""}, f"mixnet.ocs_switch_latency_ns {WHOLE_NS}, got ''"),
])
def test_a_rejected_mixnet_delay_leaves_its_inputs_untouched(tmp_path, monkeypatch, mixnet, message):
    out = tmp_path / "out"
    out.mkdir()
    for name in MIXNET_INPUTS:
        (out / name).write_text("kept\n")
    with pytest.raises(ValueError, match=message):
        run_runner(tmp_path, monkeypatch, mixnet_spec(**mixnet), out)
    assert [(out / name).read_text() for name in MIXNET_INPUTS] == ["kept\n"] * len(MIXNET_INPUTS)


@pytest.mark.parametrize(("mixnet", "written"), [
    ({}, ("0", "0")),
    ({"ocs_link_latency_ns": None, "ocs_switch_latency_ns": 0}, ("0", "0")),
    ({"ocs_link_latency_ns": 77, "ocs_switch_latency_ns": 800.0}, ("77", "800")),
])
def test_the_mixnet_topology_takes_its_ocs_delays_or_zero_to_reuse_the_hop_delays(
    tmp_path, monkeypatch, mixnet, written,
):
    out = tmp_path / "out"
    run_runner(tmp_path, monkeypatch, mixnet_spec(**mixnet), out)
    fields = dict(line.split() for line in (out / "mixnet.topo").read_text().splitlines() if len(line.split()) == 2)
    assert (fields["OcsLinkLatencyNs"], fields["OcsSwitchLatencyNs"]) == written


def test_an_explicit_cli_zero_ocs_delay_reuses_the_hop_delays_over_a_spec_delay(tmp_path, monkeypatch):
    out = tmp_path / "out"
    run_runner(tmp_path, monkeypatch, mixnet_spec(ocs_link_latency_ns=77, ocs_switch_latency_ns=77), out,
               "--mixnet-ocs-link-latency-ns", "0", "--mixnet-ocs-switch-latency-ns", "0")
    fields = dict(line.split() for line in (out / "mixnet.topo").read_text().splitlines() if len(line.split()) == 2)
    assert (fields["OcsLinkLatencyNs"], fields["OcsSwitchLatencyNs"]) == ("0", "0")


def test_the_generated_rail_ocs_topology_takes_the_resolved_delays(tmp_path, monkeypatch):
    """An unset or null RailOCS link delay takes the scenario's; a set one, zero included, is written as given."""
    out = tmp_path / "out"
    run_runner(tmp_path, monkeypatch, rail_ocs_spec({"switch_latency_ns": None, "ocs_link_latency_ns": 77}), out)
    fields = dict(line.split() for line in (out / "rail_ocs.topo").read_text().splitlines() if len(line.split()) == 2)
    assert {name: fields[name] for name in ("LinkLatencyNs", "SwitchLatencyNs", "OcsLinkLatencyNs", "OcsSwitchLatencyNs")} == {
        "LinkLatencyNs": "1300", "SwitchLatencyNs": "2100", "OcsLinkLatencyNs": "77", "OcsSwitchLatencyNs": "0"}

"""`network.rail_selection` names the NIC a server sends a cross-server flow through.

A node is one GPU with its NIC, and the NICs with one index form a rail. With `sender_gpu`,
the default, a flow leaves through the sending GPU's own NIC. With `receiver_gpu` it leaves
through the sending server's NIC with the receiving GPU's index, so both ends are on one rail.
Only the source node of a cross-server flow moves; everything else in the traffic matrix stays.
The value is a hardware property: a named profile supplies it and an explicit field overrides
it. `receiver_gpu` is not defined for MixNet, and a fabric read from a file must have the
job's server size. The traffic-matrix and scenario cases run without the simulator; the
runner and timing cases skip unless it has been built (`cd sim && make -j"$(nproc)"`).
"""

import json
import os
import re
import resource
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[1]
SIMULATOR = REPO / "sim/datacenter/htsim_ndp"
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO))

import htsim_runner  # noqa: E402
from htsim_runner import CollectiveSpec, generate_tm_from_spec  # noqa: E402
from collective_sim_core import list_scenario_profiles  # noqa: E402
from collective_sim_core.predictor import predict_collective_time  # noqa: E402
from collective_sim_core.schema import NetworkConfig, Scenario  # noqa: E402


SERVERS, GPUS = 2, 8
NODES = SERVERS * GPUS
needs_simulator = pytest.mark.skipif(not SIMULATOR.exists(), reason="htsim_ndp has not been built")
RECEIVED = re.compile(r"^Flow \S+ flow_id (\d+) received at (\S+)$")


def matrix_lines(out_dir, kind, nchannels, **rail_selection):
    spec = CollectiveSpec(
        collective_type=kind, domain_dims=("EP",), placement_order=("TP", "CP", "DP", "EP"),
        exclude_intra_server=True, use_triggers=True, allgather_model="nccl_ring",
        reducescatter_model="nccl_ring", nchannels=nchannels, nvlink_hop=(1.0, 100.0),
    )
    path, _ = generate_tm_from_spec(
        out_dir, spec=spec, nodes=NODES, servers=SERVERS, gpus_per_server=GPUS,
        tp=1, cp=1, dp=1, ep=NODES, tensor_bytes=1_000_000 * nchannels, seed=0, **rail_selection)
    return path.read_text().splitlines()


def endpoints(line):
    """The two nodes of a flow line, or None for any other line of a traffic matrix."""
    pair = line.split()[0] if line else ""
    return tuple(map(int, pair.split("->"))) if "->" in pair else None


def crosses_servers(pair):
    return pair is not None and pair[0] // GPUS != pair[1] // GPUS


def cross_server_pairs(lines):
    return {pair for pair in map(endpoints, lines) if crosses_servers(pair)}


def scenario_data(profile=None, **sections):
    data = {
        "cluster": {"servers": SERVERS, "gpus_per_server": GPUS},
        "parallelism": {"tp": 1, "cp": 1, "dp": 1, "ep": NODES},
        "collective": {
            "kind": "allgather", "tensor_bytes": 1_000_000, "domain_dims": ["EP"],
            "placement_order": ["TP", "CP", "DP", "EP"], "exclude_intra_server": True,
            "use_triggers": True, "allgather_model": "nccl_ring", "nchannels": 1,
        },
        **sections,
    }
    if profile is not None:
        data["scenario_profile"] = profile
    return data


@pytest.mark.parametrize("kind", ["allgather", "reducescatter", "alltoall"])
@pytest.mark.parametrize("nchannels", [1, 8])
def test_the_sender_gpu_matrix_is_the_matrix_without_the_setting(tmp_path, kind, nchannels):
    assert (matrix_lines(tmp_path / "set", kind, nchannels, rail_selection="sender_gpu")
            == matrix_lines(tmp_path / "unset", kind, nchannels))


@pytest.mark.parametrize("kind", ["allgather", "reducescatter", "alltoall"])
@pytest.mark.parametrize("nchannels", [1, 8])
def test_receiver_gpu_moves_only_the_source_of_a_cross_server_flow(tmp_path, kind, nchannels):
    sender = matrix_lines(tmp_path / "sender", kind, nchannels, rail_selection="sender_gpu")
    receiver = matrix_lines(tmp_path / "receiver", kind, nchannels, rail_selection="receiver_gpu")
    assert cross_server_pairs(sender)

    def on_receiver_rail(line):
        pair = endpoints(line)
        if not crosses_servers(pair):
            return line
        src, dst = pair
        return line.replace(f"{src}->{dst}", f"{src // GPUS * GPUS + dst % GPUS}->{dst}", 1)

    assert receiver == [on_receiver_rail(line) for line in sender]
    assert all(src % GPUS == dst % GPUS for src, dst in cross_server_pairs(receiver))


def test_an_edge_between_unequal_gpu_indices_takes_the_receiver_rail_in_both_directions(tmp_path):
    # One ring over two servers crosses between GPU 7 of one server and GPU 0 of the other,
    # once in each direction.
    assert cross_server_pairs(matrix_lines(tmp_path / "sender", "allgather", 1,
                                           rail_selection="sender_gpu")) == {(7, 8), (15, 0)}
    assert cross_server_pairs(matrix_lines(tmp_path / "receiver", "allgather", 1,
                                           rail_selection="receiver_gpu")) == {(0, 8), (8, 0)}


def test_all_to_all_covers_every_index_pair_and_each_lands_on_the_receiver_rail(tmp_path):
    sender = cross_server_pairs(matrix_lines(tmp_path / "sender", "alltoall", 1, rail_selection="sender_gpu"))
    receiver = cross_server_pairs(matrix_lines(tmp_path / "receiver", "alltoall", 1, rail_selection="receiver_gpu"))
    assert {(src % GPUS, dst % GPUS) for src, dst in sender} == {(s, d) for s in range(GPUS) for d in range(GPUS)}
    assert receiver == {(server * GPUS + dst % GPUS, dst) for dst in range(NODES)
                        for server in range(SERVERS) if server != dst // GPUS}


def test_the_default_is_sender_gpu_and_only_the_h200_profile_names_receiver_gpu():
    assert NetworkConfig().rail_selection == "sender_gpu"
    assert Scenario.from_dict(scenario_data()).network.rail_selection == "sender_gpu"
    selections = {name: Scenario.from_dict(scenario_data(profile=name)).network.rail_selection
                  for name in list_scenario_profiles()}
    assert selections.pop("h200_rail") == "receiver_gpu"
    assert selections["h800_rail"] == "sender_gpu" and set(selections.values()) == {"sender_gpu"}


@pytest.mark.parametrize(("profile", "explicit"), [
    ("h200_rail", "sender_gpu"), ("h800_rail", "receiver_gpu"), (None, "receiver_gpu"),
])
def test_an_explicit_rail_selection_stands_over_the_profile(profile, explicit):
    sc = Scenario.from_dict(scenario_data(profile=profile, network={"rail_selection": explicit}))
    assert sc.network.rail_selection == explicit
    assert sc.to_runner_spec()["network"]["rail_selection"] == explicit
    if profile is not None:
        profiled = Scenario.from_dict(scenario_data(profile=profile))
        assert sc.network == replace(profiled.network, rail_selection=explicit)


@pytest.mark.parametrize("unknown", ["nearest", "", None, 0, ["receiver_gpu"]])
def test_the_scenario_rejects_an_unknown_rail_selection(unknown):
    sc = Scenario.from_dict(scenario_data(network={"rail_selection": unknown}))
    with pytest.raises(ValueError, match=r"^network\.rail_selection must be one of sender_gpu\|receiver_gpu, got "):
        sc.validate()


class Launched(Exception):
    pass


def runner_matrix(tmp_path, monkeypatch, spec, *cli):
    """The traffic matrix the runner writes for `spec` and `cli`, captured before the simulator starts."""
    spec_path = tmp_path / "scenario.json"
    spec_path.write_text(json.dumps(spec))

    def launch(cmd, **_):
        raise Launched(cmd)

    monkeypatch.setattr(htsim_runner, "_run_with_heartbeat", launch)
    with pytest.raises(Launched):
        htsim_runner.main(["--spec", str(spec_path), "--out-dir", str(tmp_path / "out"), *cli])
    return (tmp_path / "out" / "tm.cm").read_text().splitlines()


@needs_simulator
@pytest.mark.parametrize(("profile", "crossings"), [
    ("h200_rail", {(0, 8), (8, 0)}), ("h800_rail", {(7, 8), (15, 0)}), (None, {(7, 8), (15, 0)}),
])
def test_the_runner_takes_the_rail_selection_of_the_scenario(tmp_path, monkeypatch, profile, crossings):
    spec = Scenario.from_dict(scenario_data(profile=profile)).to_runner_spec()
    assert cross_server_pairs(runner_matrix(tmp_path, monkeypatch, spec)) == crossings


@needs_simulator
def test_a_command_line_rail_selection_stands_over_the_spec(tmp_path, monkeypatch):
    spec = Scenario.from_dict(scenario_data(profile="h200_rail")).to_runner_spec()
    lines = runner_matrix(tmp_path, monkeypatch, spec, "--rail-selection", "sender_gpu")
    assert cross_server_pairs(lines) == {(7, 8), (15, 0)}


@needs_simulator
def test_the_runner_reads_a_null_rail_selection_as_an_unset_field(tmp_path, monkeypatch):
    # The runner reads a null in this field as an unset field; a scenario rejects it.
    unset = Scenario.from_dict(scenario_data()).to_runner_spec()
    del unset["network"]["rail_selection"]
    null = json.loads(json.dumps(unset))
    null["network"]["rail_selection"] = None

    def matrix(name, spec):
        (tmp_path / name).mkdir()
        return runner_matrix(tmp_path / name, monkeypatch, spec)

    lines = matrix("null", null)
    assert lines == matrix("unset", unset)
    assert cross_server_pairs(lines) == {(7, 8), (15, 0)}


@needs_simulator
def test_receiver_gpu_names_the_host_nic_on_a_fat_tree_too(tmp_path, monkeypatch):
    spec = Scenario.from_dict(scenario_data(
        topology={"kind": "fattree"}, network={"rail_selection": "receiver_gpu"})).to_runner_spec()
    assert cross_server_pairs(runner_matrix(tmp_path, monkeypatch, spec)) == {(0, 8), (8, 0)}


def test_the_runner_rejects_receiver_gpu_on_mixnet_before_writing_a_matrix(tmp_path, capsys):
    # MixNet picks the gateway node of a flow between two groups itself.
    spec = Scenario.from_dict(scenario_data(network={"rail_selection": "receiver_gpu"})).to_runner_spec()
    spec["topology"]["type"] = "mixnet"
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match=r"^network\.rail_selection=receiver_gpu is not defined for topology=mixnet$"):
        htsim_runner.main(["--spec", str(path), "--out-dir", str(tmp_path / "out")])
    assert not list(tmp_path.rglob("*.cm"))
    # sender_gpu stays available: the run goes on to ask for MixNet's own inputs.
    spec["network"]["rail_selection"] = "sender_gpu"
    path.write_text(json.dumps(spec))
    assert htsim_runner.main(["--spec", str(path), "--out-dir", str(tmp_path / "out")]) == 2
    assert "topology=mixnet requires" in capsys.readouterr().err


# One fabric of two eight-GPU servers per file kind; `{size}` is where the file states its server size.
RAIL_SCHEDULE = "slot 0\nplane 0 0-4 3-5 1-6 2-7\nplane 1 3-4 0-5 1-7 2-6\n"
POD_SCHEDULE = "slot 0\n" + "".join(
    f"plane {plane} " + " ".join(f"{tor}-{8 + (tor + plane) % 8}" for tor in range(8)) + "\n" for plane in range(8))
FABRIC_FILES = {
    "rail3": ("rail3_topo_file", "Type Rail3\nPods 2\nPodsize 8\n{size}ServersPerTor 1\nTorUp 1\nAggCount 1\nAggUp 1\n", {}),
    "rail_ocs": ("ocs_topo_file",
                 "Type RailOCS\nServers 2\n{size}Planes 2\nLinkSpeedGbps 400\nSlotUs 5\nScheduleFile {rail}\n",
                 {"rail": RAIL_SCHEDULE}),
    "rail_ocs3": ("ocs3_topo_file",
                  "Type RailOCS3\nPods 2\nPodsize 8\n{size}ServersPerTor 1\nTorUp 1\nTrunkPortsPerPod 8\n"
                  "AggOcsPlanes 1\nCoreOcsPlanes 8\nAggOcsScheduleFile {agg}\nCoreOcsScheduleFile {core}\n"
                  "LinkSpeedGbps 400\nOcsNoDrop 1\nSlotUs 5\n",
                  {"agg": POD_SCHEDULE.split("plane 1")[0], "core": POD_SCHEDULE}),
}
STATES_EIGHT = b"GpusPerServer 8\n"
# The simulator's readers take eight from each of these: they read bytes, end a line only at a
# line feed, and convert the value with `(uint32_t)std::stoul`.
READ_AS_EIGHT = {
    "stated": STATES_EIGHT,
    "restated": b"GpusPerServer 4\n" + STATES_EIGHT,
    "indented_four": b" GpusPerServer 4\n" + STATES_EIGHT,
    "crlf": b"GpusPerServer 8\r\n",
    "carriage_return_in_a_comment": STATES_EIGHT + b"# comment\rGpusPerServer 4\n",
    "non_utf8_comment": b"# caf\xe9\n" + STATES_EIGHT,
    "plus_sign": b"GpusPerServer +8\n",
    "tab_before_the_value": b"GpusPerServer \t8\n",
    "beyond_32_bits": b"GpusPerServer 4294967304\n",
    "negative": b"GpusPerServer -4294967288\n",
    "negative_beyond_signed_64_bits": b"GpusPerServer -18446744073709551608\n",
    "zero_padded_past_python_digit_limit": b"GpusPerServer " + b"0" * 4300 + b"8\n",
    "followed_by_a_non_ascii_digit": "GpusPerServer 8\u0660\n".encode(),
}
OCS_READ_AS_EIGHT = {
    "unstated": b"", "only_indented_four": b" GpusPerServer 4\n", "tab_separated_four": b"GpusPerServer\t4\n",
}
# (topology, name, file text, the job's gpus_per_server, which is also the size the simulator reads)
ACCEPTED = [
    *((topology, name, text, 8) for topology in FABRIC_FILES for name, text in READ_AS_EIGHT.items()),
    *((topology, name, text, 8) for topology in ("rail_ocs", "rail_ocs3") for name, text in OCS_READ_AS_EIGHT.items()),
    ("rail3", "four_gpu_job", b"GpusPerServer 4\n", 4),
]
REJECTED = [
    *((topology, f"four_gpu_job_{name}", text, 4, "has GpusPerServer 8, but the job has gpus_per_server=4")
      for topology, name, text, gpus_per_server in ACCEPTED if gpus_per_server == 8),
    *((topology, name, text, 8, "has GpusPerServer 4, but the job has gpus_per_server=8")
      for topology in FABRIC_FILES for name, text in (
          ("restated_as_four", STATES_EIGHT + b"GpusPerServer 4\n"),
          ("carriage_return_inside_a_line", b"GpusPerServer 4\rGpusPerServer 8\n"))),
    ("rail3", "unstated", b"", 8, "does not state GpusPerServer"),
    ("rail3", "only_indented", b" GpusPerServer 8\n", 8, "does not state GpusPerServer"),
    ("rail3", "tab_separated", b"GpusPerServer\t8\n", 8, "does not state GpusPerServer"),
    ("rail_ocs", "two_spaces", b"GpusPerServer  8\n", 8, "has an unreadable line 'GpusPerServer  8'"),
    ("rail_ocs3", "no_value", b"GpusPerServer\n", 8, "has an unreadable line 'GpusPerServer'"),
    ("rail3", "full_width_digit", "GpusPerServer \uff18\n".encode(), 8,
     "has an unreadable line 'GpusPerServer \uff18'"),
    ("rail_ocs", "beyond_unsigned_long_before_eight", b"GpusPerServer 18446744073709551616\n" + STATES_EIGHT, 8,
     "has an unreadable line 'GpusPerServer 18446744073709551616'"),
    ("rail3", "beyond_python_digit_limit", b"GpusPerServer " + b"9" * 4301 + b"\n", 8,
     "has an unreadable line 'GpusPerServer " + "9" * 66 + "' (the first 80 of 4315 bytes)"),
]


def fabric_cases(cases):
    return [pytest.param(topology, *rest, id=f"{topology}-{name}") for topology, name, *rest in cases]


RAIL_SELECTIONS = ["sender_gpu", "receiver_gpu"]


def one_transfer_on_a_fabric_file(tmp_path, topology, declaration, gpus_per_server, rail_selection):
    """A raw runner spec of one transfer from GPU 3 of the first server to node 12, and its fabric file."""
    file_field, text, schedules = FABRIC_FILES[topology]
    paths = {}
    for name, schedule in schedules.items():
        paths[name] = tmp_path / f"{name}.schedule"
        paths[name].write_text(schedule)
    fabric = tmp_path / "fabric.topo"
    fabric.write_bytes(text.format(size="{size}", **paths).encode().replace(b"{size}", declaration))
    spec = {
        "job": {"nodes": NODES, "servers": NODES // gpus_per_server, "gpus_per_server": gpus_per_server},
        "parallel": {"tp": 1, "ep": NODES},
        "collective": {"type": "p2p", "domain_dims": ["EP"], "placement_order": ["EP"],
                       "participant_ranks": [3, 12], "tensor_bytes": 1024},
        "topology": {"type": topology, "spines": 2, file_field: str(fabric),
                     "latency_ns": 800, "switch_latency_ns": 800},
        "runner": {"paths": 1, "heartbeat_s": 0, "print_args": False, "stop_on_finished": True, "build": False},
        "sim": {"end_us": 200},
        "network": {"rail_selection": rail_selection},
    }
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(spec))
    return path, fabric


@needs_simulator
@pytest.mark.parametrize("rail_selection", RAIL_SELECTIONS)
@pytest.mark.parametrize(("topology", "declaration", "gpus_per_server"), fabric_cases(ACCEPTED))
def test_the_runner_reads_the_server_size_of_a_fabric_file_as_the_simulator_does(
    tmp_path, monkeypatch, topology, declaration, gpus_per_server, rail_selection,
):
    path, fabric = one_transfer_on_a_fabric_file(tmp_path, topology, declaration, gpus_per_server, rail_selection)
    monkeypatch.chdir(tmp_path)
    assert htsim_runner.main(["--spec", str(path), "--out-dir", str(tmp_path / "out")]) == 0
    log = (tmp_path / "out" / "run.out").read_text()
    loaded = re.search(r"topo loaded: .*\bgpus_per_server=(\d+)", log)
    assert int(loaded.group(1)) == htsim_runner._fabric_file_server_size(topology, str(fabric)) == gpus_per_server
    assert len([line for line in log.splitlines() if RECEIVED.match(line)]) == 1
    # Under receiver_gpu, GPU 3's server sends through its NIC with node 12's local index.
    source = {"sender_gpu": 3, "receiver_gpu": 12 % gpus_per_server}[rail_selection]
    flows = (tmp_path / "out" / "tm.cm").read_text().splitlines()
    assert {pair for pair in map(endpoints, flows) if pair is not None} == {(source, 12)}


@needs_simulator
@pytest.mark.parametrize("rail_selection", RAIL_SELECTIONS)
@pytest.mark.parametrize(("topology", "declaration", "gpus_per_server", "reason"), fabric_cases(REJECTED))
def test_a_fabric_file_with_another_server_size_is_rejected_before_writing_an_input(
    tmp_path, topology, declaration, gpus_per_server, reason, rail_selection,
):
    # The same nodes would be on other servers, and so on other rails, in the simulator.
    path, fabric = one_transfer_on_a_fabric_file(tmp_path, topology, declaration, gpus_per_server, rail_selection)
    with pytest.raises(ValueError, match=f"^{re.escape(f'topology={topology} file {fabric} {reason}')}$"):
        htsim_runner.main(["--spec", str(path), "--out-dir", str(tmp_path / "out")])
    assert not [made for made in (tmp_path / "out").rglob("*") if made.is_file()]


# Traces only the read, in a process of its own, whatever the test process traces.
READ_PEAK = """\
import sys, tracemalloc
sys.path.insert(0, sys.argv[1])
import htsim_runner
tracemalloc.start()
size = htsim_runner._fabric_file_server_size("rail3", sys.argv[2])
print(size, tracemalloc.get_traced_memory()[1])
"""


def read_peak(fabric):
    """The server size the runner reads from a fabric file, and the peak memory of the read."""
    child = subprocess.run([sys.executable, "-I", "-B", "-c", READ_PEAK, str(REPO), str(fabric)],
                           capture_output=True, text=True, check=True)
    size, peak = map(int, child.stdout.split())
    return size, peak


# Lines the readers read past: they keep no more of a line than its key and the value of a key
# they know, so text of any length around those is a valid file.
IGNORED_LINES = {
    "comment": lambda length: b"# " + b"x" * length,
    "other_key": lambda length: b"GpusPerServerX " + b"x" * length,
    "declaration_tail": lambda length: b"GpusPerServer 4 " + b"x" * length,
    "declaration_of_many_fields": lambda length: b"GpusPerServer 4" + b" xy" * (length // 3),
}
# Declarations of eight whose value the readers compute as they read it, so a value of any length
# is a valid file.
LONG_VALUES = {
    "zero_padded": lambda length: b"GpusPerServer " + b"0" * length + b"8",
    "followed_by_nul_bytes": lambda length: b"GpusPerServer 8" + bytes(length),
}


@pytest.mark.parametrize("kind", IGNORED_LINES)
def test_the_runner_keeps_only_the_key_and_value_of_a_line(tmp_path, kind):
    line = IGNORED_LINES[kind](8 << 20)
    fabric = tmp_path / "fabric.topo"
    fabric.write_bytes(b"GpusPerServer 4\n" + (line + b"\n") * 2 + STATES_EIGHT)
    size, peak = read_peak(fabric)
    assert size == 8
    assert peak < len(line) // 10


@pytest.mark.parametrize("kind", LONG_VALUES)
def test_the_runner_reads_a_value_without_keeping_it(tmp_path, kind):
    line = LONG_VALUES[kind](8 << 20)
    fabric = tmp_path / "fabric.topo"
    fabric.write_bytes(b"GpusPerServer 4\n" + line + b"\n")
    size, peak = read_peak(fabric)
    assert size == 8
    assert peak < len(line) // 10


# Each fabric file kind's simulator flag and the name its reader gives in messages.
SIMULATOR_FABRIC_FILE = {"rail3": ("-rail3_topo", "Rail3"), "rail_ocs": ("-ocs_topo", "RailOCS"),
                         "rail_ocs3": ("-ocs3_topo", "RailOCS3")}
# The simulator starts in about 48 MiB of address space, so it cannot hold a value this long.
SIMULATOR_ADDRESS_SPACE = 96 << 20
LINE_BEYOND_THE_ADDRESS_SPACE = 128 << 20


def load_in_the_simulator(tmp_path, topology, fabric):
    def limit_address_space():
        resource.setrlimit(resource.RLIMIT_AS, (SIMULATOR_ADDRESS_SPACE, SIMULATOR_ADDRESS_SPACE))
    flag = SIMULATOR_FABRIC_FILE[topology][0]
    return subprocess.run([str(SIMULATOR), flag, str(fabric), "-strat", "ecmp", "-paths", "1", "-nodes", str(NODES)],
                          cwd=tmp_path, capture_output=True, text=True, preexec_fn=limit_address_space, timeout=60)


def append_line(fabric, start, length, end):
    """Appends `start`, `length` zero bytes left as a hole in the file, and `end`."""
    with fabric.open("r+b") as stream:
        stream.seek(0, os.SEEK_END)
        stream.write(start)
        stream.seek(length, os.SEEK_CUR)
        stream.write(end)


@needs_simulator
@pytest.mark.parametrize("start", [b"# ", b"GpusPerServerX ", b"GpusPerServer 4 "],
                         ids=["comment", "other_key", "declaration_tail"])
@pytest.mark.parametrize("topology", FABRIC_FILES)
def test_the_simulator_reads_past_ignored_text_longer_than_its_address_space(tmp_path, topology, start):
    # The runner checks the last declaration, so the simulator must reach it.
    _, fabric = one_transfer_on_a_fabric_file(tmp_path, topology, b"GpusPerServer 4\n", 8, "sender_gpu")
    append_line(fabric, start, LINE_BEYOND_THE_ADDRESS_SPACE, b"\n" + STATES_EIGHT)
    run = load_in_the_simulator(tmp_path, topology, fabric)
    assert re.search(r"topo loaded: .*\bgpus_per_server=8\b", run.stdout)


@needs_simulator
@pytest.mark.parametrize("topology", FABRIC_FILES)
def test_the_simulator_rejects_a_fabric_file_it_cannot_read_to_the_end(tmp_path, topology):
    # A read that fails before the end would leave settings the runner did not check; reading a
    # directory fails at once.
    stopped = load_in_the_simulator(tmp_path, topology, tmp_path)
    assert stopped.returncode == 1
    name = SIMULATOR_FABRIC_FILE[topology][1]
    assert f"{name} config: reading stopped before the end of the input" in stopped.stderr.splitlines()
    assert "topo loaded" not in stopped.stdout


@needs_simulator
@pytest.mark.parametrize("topology", FABRIC_FILES)
def test_the_simulator_names_a_kept_value_longer_than_its_address_space(tmp_path, topology):
    # A reader keeps a decimal-fraction or text value whole.
    _, fabric = one_transfer_on_a_fabric_file(tmp_path, topology, STATES_EIGHT, 8, "sender_gpu")
    append_line(fabric, b"LinkSpeedGbps ", LINE_BEYOND_THE_ADDRESS_SPACE, b"\n")
    stopped = load_in_the_simulator(tmp_path, topology, fabric)
    assert stopped.returncode == 1
    name = SIMULATOR_FABRIC_FILE[topology][1]
    assert f"{name} config: std::bad_alloc" in stopped.stderr.splitlines()
    assert "topo loaded" not in stopped.stdout


# A key that each fabric file of the kind states, with its line in `FABRIC_FILES`.
STATED_KEY = {"rail3": b"Pods 2", "rail_ocs": b"Servers 2", "rail_ocs3": b"Pods 2"}


@needs_simulator
@pytest.mark.parametrize("topology", FABRIC_FILES)
def test_the_simulator_rejects_a_known_key_without_a_value(tmp_path, topology):
    _, fabric = one_transfer_on_a_fabric_file(tmp_path, topology, STATES_EIGHT, 8, "sender_gpu")
    stated = STATED_KEY[topology]
    key = stated.split()[0]
    fabric.write_bytes(fabric.read_bytes().replace(stated + b"\n", key + b"\n"))
    stopped = load_in_the_simulator(tmp_path, topology, fabric)
    assert stopped.returncode == 1
    name = SIMULATOR_FABRIC_FILE[topology][1]
    assert f"{name} config: {key.decode()} requires a value" in stopped.stderr.splitlines()
    assert "topo loaded" not in stopped.stdout


@needs_simulator
@pytest.mark.parametrize("topology", FABRIC_FILES)
@pytest.mark.parametrize("kind", LONG_VALUES)
def test_the_simulator_reads_an_unsigned_value_longer_than_its_address_space(tmp_path, topology, kind):
    declaration = b"GpusPerServer 4\n" + LONG_VALUES[kind](SIMULATOR_ADDRESS_SPACE) + b"\n"
    _, fabric = one_transfer_on_a_fabric_file(tmp_path, topology, declaration, 8, "sender_gpu")
    run = load_in_the_simulator(tmp_path, topology, fabric)
    assert run.returncode == 0
    assert re.search(r"topo loaded: .*\bgpus_per_server=8\b", run.stdout)


@needs_simulator
@pytest.mark.parametrize("topology", ["rail_ocs", "rail_ocs3"])
def test_the_simulator_names_why_it_rejects_a_long_queue_type(tmp_path, topology):
    # Whether a value this close to the address space fits is up to the allocator, so the run ends
    # with the queue type rejected or with the reader's allocation failure, never with a signal.
    name = SIMULATOR_FABRIC_FILE[topology][1]
    for length in (8 << 20, 24 << 20, 32 << 20):
        declaration = STATES_EIGHT + b"OcsQueueType " + b"x" * length + b"\n"
        _, fabric = one_transfer_on_a_fabric_file(tmp_path, topology, declaration, 8, "sender_gpu")
        run = load_in_the_simulator(tmp_path, topology, fabric)
        assert run.returncode == 1 and "topo loaded" not in run.stdout
        reasons = {f"{name} config: invalid OcsQueueType (supported: fifo|composite|random)",
                   f"{name} config: std::bad_alloc"}
        assert reasons & set(run.stderr.splitlines())


@needs_simulator
def test_a_fabric_file_that_is_not_a_regular_file_is_rejected_before_writing_an_input(tmp_path):
    # The runner reads the file first, so a pipe would reach the simulator empty.
    path, fabric = one_transfer_on_a_fabric_file(tmp_path, "rail3", STATES_EIGHT, 8, "sender_gpu")
    spec = json.loads(path.read_text())
    spec["topology"]["rail3_topo_file"] = "/dev/stdin"
    path.write_text(json.dumps(spec))
    run = subprocess.run([sys.executable, str(REPO / "htsim_runner.py"), "--spec", str(path),
                          "--out-dir", str(tmp_path / "out")], cwd=tmp_path, input=fabric.read_bytes(),
                         capture_output=True)
    assert run.stderr.decode().splitlines()[-1] == "ValueError: topology=rail3 file /dev/stdin is not a regular file"
    assert not [made for made in (tmp_path / "out").rglob("*") if made.is_file()]


@pytest.mark.parametrize("unknown", ["nearest", "", 0])
def test_the_runner_rejects_an_unknown_rail_selection_before_writing_a_matrix(tmp_path, unknown):
    spec = Scenario.from_dict(scenario_data()).to_runner_spec()
    spec["network"]["rail_selection"] = unknown
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match=r"^network\.rail_selection must be one of sender_gpu\|receiver_gpu, got "):
        htsim_runner.main(["--spec", str(path), "--out-dir", str(tmp_path / "out")])
    assert not list(tmp_path.rglob("*.cm"))


@needs_simulator
def test_a_first_crossing_on_one_rail_arrives_before_one_through_a_spine(tmp_path):
    # The ring's only cross-server hops join GPU 7 and GPU 0. With the sender's rail each
    # crosses from rail 7 to rail 0 through a spine switch; with the receiver's rail both
    # ends are on rail 0 and share one switch. The ACK returns on the same two nodes, so
    # every flow still finishes. Later steps also share that rail's ports with the ACKs of
    # the opposite crossing, so only the first arrival is ordered by path length alone.
    def arrivals_us(rail_selection):
        out_dir = tmp_path / rail_selection
        result = predict_collective_time(Scenario.from_dict(scenario_data(
            topology={"kind": "rail", "spines": GPUS}, network={"rail_selection": rail_selection},
            intra_server={"model": "nvlink_analytic", "nvlink_one_way_bw_GBps": 200.0,
                          "nvlink_latency_us": 1.0, "nvlink_efficiency": 0.5},
            runner={"out_dir": str(out_dir)})), repo_root=REPO)
        assert result["raw_runner_payload"]["rail_selection"] == rail_selection
        return {int(m.group(1)): float(m.group(2))
                for m in map(RECEIVED.match, (out_dir / "run.out").read_text().splitlines()) if m}

    sender, receiver = arrivals_us("sender_gpu"), arrivals_us("receiver_gpu")
    assert len(sender) == len(receiver) == NODES * (NODES - 1)
    # Flow 8 is position 7's first step, the crossing from GPU 7 to GPU 0 of the next server.
    assert 0 < receiver[8] < sender[8]

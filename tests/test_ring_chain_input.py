"""Cross-server nccl_ring all-gather and reduce-scatter run as per-hop chains.

A rank sends its steps on a channel in order, step s carries the data its predecessor
sent in step s-1, and a hop inside one server is a timed local transfer that htsim runs
for the NVLink hop time. A local copy waits for the sender's previous copy to end; a
network send only waits for its turn. Every channel whose next hop from a sender stays in its server shares that
sender's NVLink egress. The channels split the payload into exact byte stripes, and a
channel left without bytes emits no flow. The traffic-matrix cases run without the simulator; the
timing case skips unless it has been built (`cd sim && make -j"$(nproc)"`).
"""

import json
import math
import re
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[1]
SIMULATOR = REPO / "sim/datacenter/htsim_ndp"
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO))

import htsim_runner  # noqa: E402
from htsim_runner import CollectiveSpec, generate_tm_from_spec  # noqa: E402
from collective_sim_core.intra_server_model import estimate_intra_server_ms  # noqa: E402
from collective_sim_core.predictor import predict_collective_time  # noqa: E402
from collective_sim_core.schema import Scenario  # noqa: E402


CHUNK = 1_000_000
NVLINK_LATENCY_US = 1.0
NVLINK_BW_GBPS = 100.0
FINISHED = re.compile(r"^Flow (\S+) flow_id (\d+) finished at (\S+) ")
RECEIVED = re.compile(r"^Flow \S+ flow_id (\d+) received at (\S+)$")


def hop_ps(shared_channels):
    return round((NVLINK_LATENCY_US + CHUNK * shared_channels / (NVLINK_BW_GBPS * 1e3)) * 1e6)


def read_matrix(path):
    flows, triggers = [], {}
    for tokens in (line.split() for line in path.read_text().splitlines()):
        if tokens and "->" in tokens[0]:
            src, dst = map(int, tokens[0].split("->"))
            flows.append({"src": src, "dst": dst, **dict(zip(tokens[1::2], map(int, tokens[2::2])))})
        elif tokens[:1] == ["trigger"]:
            triggers[int(tokens[2])] = " ".join(tokens[3:])
    return flows, triggers


def matrix(tmp_path, *, kind="allgather", servers=2, gpus=2, nchannels=1,
           nvlink_hop=(NVLINK_LATENCY_US, NVLINK_BW_GBPS), exclude_intra_server=True,
           tensor_bytes=None):
    nodes = servers * gpus
    spec = CollectiveSpec(
        collective_type=kind, domain_dims=("EP",), placement_order=("TP", "CP", "DP", "EP"),
        exclude_intra_server=exclude_intra_server, use_triggers=True,
        allgather_model="nccl_ring", reducescatter_model="nccl_ring",
        nchannels=nchannels, nvlink_hop=nvlink_hop,
    )
    path, count = generate_tm_from_spec(
        tmp_path, spec=spec, nodes=nodes, servers=servers, gpus_per_server=gpus,
        tp=1, cp=1, dp=1, ep=nodes,
        tensor_bytes=CHUNK * nchannels if tensor_bytes is None else tensor_bytes, seed=0)
    flows, triggers = read_matrix(path)
    assert count == len(flows)
    return flows, triggers


def is_local(flow, gpus):
    return flow["src"] // gpus == flow["dst"] // gpus


@pytest.mark.parametrize("kind", ["allgather", "reducescatter"])
@pytest.mark.parametrize(("servers", "gpus"), [(2, 2), (4, 1)])
def test_each_step_waits_for_its_data_and_for_the_senders_previous_step(tmp_path, kind, servers, gpus):
    # With one GPU per server every predecessor is a network flow, whose steps can arrive
    # out of order; each gate still names the one step that carries its data.
    flows, triggers = matrix(tmp_path, kind=kind, servers=servers, gpus=gpus)
    n = 4

    def step(flow):
        return (flow["id"] - 1) // n

    assert len(flows) == n * (n - 1) and len(triggers) == n * (n - 2)
    assert set(triggers.values()) == {"barrier count 2"}
    assert [f.get("start") for f in flows[:n]] == [0] * n
    for flow in flows[n:]:
        # A local copy has to end before the sender's next one; a network send only has to start.
        through = "send_done_trigger" if is_local(flow, gpus) else "send_start_trigger"
        [arrival] = [f for f in flows if f.get("recv_done_trigger") == flow["trigger"]]
        [previous] = [f for f in flows if f.get(through) == flow["trigger"]]
        assert arrival["dst"] == flow["src"]
        assert step(arrival) == step(previous) == step(flow) - 1
        assert (previous["src"], previous["dst"]) == (flow["src"], flow["dst"])
    assert all("send_done_trigger" not in f for f in flows if not is_local(f, gpus))
    assert all("send_start_trigger" not in f for f in flows if is_local(f, gpus))
    for flow in flows:
        assert flow["size"] == CHUNK
        assert flow.get("intra_server_ps") == (hop_ps(1) if is_local(flow, gpus) else None)


@pytest.mark.parametrize(("nchannels", "shared"), [(8, 7), (16, 14)])
def test_channels_share_the_sender_nvlink_egress(tmp_path, nchannels, shared):
    flows, _ = matrix(tmp_path, gpus=8, nchannels=nchannels)
    local = [f for f in flows if is_local(f, 8)]
    assert len(local) == nchannels * 14 * 15 and {f["intra_server_ps"] for f in local} == {hop_ps(shared)}
    assert all("intra_server_ps" not in f for f in flows if not is_local(f, 8))


def bytes_sent_per_step(flows, n):
    sent = Counter()
    for flow in flows:
        sent[(flow["id"] - 1) % (n * (n - 1)) // n, flow["src"]] += flow["size"]
    return sent


@pytest.mark.parametrize("servers", [2, 1])
@pytest.mark.parametrize("tensor_bytes", [1, 5, 8264, 16 * CHUNK + 3])
def test_channel_stripes_carry_exactly_the_payload(tmp_path, servers, tensor_bytes):
    n = servers * 8
    flows, _ = matrix(tmp_path, servers=servers, gpus=8, nchannels=16,
                      tensor_bytes=tensor_bytes, exclude_intra_server=False)
    assert len(flows) == min(16, tensor_bytes) * n * (n - 1) and all(f["size"] > 0 for f in flows)
    assert set(bytes_sent_per_step(flows, n).values()) == {tensor_bytes}


def test_local_hop_time_uses_the_stripe_bytes_of_the_sharing_channels(tmp_path):
    # 8264 bytes on 16 channels give 8 stripes of 517 and 8 of 516. Each sender leaves its
    # server on two channels, one of each size, so its NVLink egress carries 8264 - 1033 bytes.
    flows, _ = matrix(tmp_path, gpus=8, nchannels=16, tensor_bytes=8264)
    hop = round((NVLINK_LATENCY_US + 7231 / (NVLINK_BW_GBPS * 1e3)) * 1e6)
    assert {f["intra_server_ps"] for f in flows if is_local(f, 8)} == {hop}


def test_without_an_nvlink_model_local_hops_take_no_time(tmp_path):
    flows, _ = matrix(tmp_path, nvlink_hop=None)
    assert [f["intra_server_ps"] for f in flows if is_local(f, 2)] == [0] * 6


def test_network_local_hops_stay_chained_flows(tmp_path):
    flows, triggers = matrix(tmp_path, nvlink_hop=None, exclude_intra_server=False)
    assert all("intra_server_ps" not in f and f["size"] == CHUNK for f in flows)
    assert len(triggers) == 8 and set(triggers.values()) == {"barrier count 2"}


def test_one_server_group_keeps_step_barriers(tmp_path):
    flows, triggers = matrix(tmp_path, servers=1, gpus=4)
    assert {t.split()[0] for t in triggers.values()} == {"barrier"}
    assert all("intra_server_ps" not in f for f in flows)


def scenario(out_dir, *, servers, gpus):
    return Scenario.from_dict({
        "cluster": {"servers": servers, "gpus_per_server": gpus},
        "parallelism": {"tp": 1, "cp": 1, "dp": 1, "ep": servers * gpus},
        "collective": {
            "kind": "allgather", "tensor_bytes": CHUNK, "domain_dims": ["EP"],
            "placement_order": ["TP", "CP", "DP", "EP"], "exclude_intra_server": True,
            "use_triggers": True, "allgather_model": "nccl_ring", "nchannels": 1,
        },
        "intra_server": {
            "model": "nvlink_analytic", "nvlink_one_way_bw_GBps": NVLINK_BW_GBPS / 0.5,
            "nvlink_latency_us": NVLINK_LATENCY_US, "nvlink_efficiency": 0.5,
        },
        "topology": {"kind": "rail", "spines": gpus},
        "runner": {"out_dir": str(out_dir)},
    })


def test_analytic_nvlink_time_is_not_added_twice(tmp_path):
    spans_servers = scenario(tmp_path, servers=2, gpus=2)
    assert spans_servers.to_runner_spec()["intra_server"] == {
        "nvlink_latency_us": NVLINK_LATENCY_US, "nvlink_bw_GBps": NVLINK_BW_GBPS}
    assert estimate_intra_server_ms(spans_servers)[0] == 0.0
    assert estimate_intra_server_ms(scenario(tmp_path, servers=1, gpus=4))[0] > 0.0


@pytest.mark.parametrize("hop", [
    {"nvlink_latency_us": -1.0}, {"nvlink_latency_us": math.nan}, {"nvlink_latency_us": math.inf},
    {"nvlink_one_way_bw_GBps": 0.0}, {"nvlink_one_way_bw_GBps": math.nan}, {"nvlink_one_way_bw_GBps": math.inf},
])
def test_the_scenario_rejects_an_invalid_local_hop(tmp_path, hop):
    sc = scenario(tmp_path, servers=2, gpus=2)
    with pytest.raises(ValueError, match="intra_server.nvlink"):
        replace(sc, intra_server=replace(sc.intra_server, **hop)).validate()


def test_the_scenario_accepts_a_zero_hop_latency(tmp_path):
    sc = scenario(tmp_path, servers=2, gpus=2)
    replace(sc, intra_server=replace(sc.intra_server, nvlink_latency_us=0.0)).validate()


@pytest.mark.parametrize(("latency_us", "bw_GBps"), [
    (-1.0, NVLINK_BW_GBPS), (math.nan, NVLINK_BW_GBPS), (math.inf, NVLINK_BW_GBPS),
    (NVLINK_LATENCY_US, 0.0), (NVLINK_LATENCY_US, math.nan), (NVLINK_LATENCY_US, math.inf),
    (NVLINK_LATENCY_US, None),
])
def test_the_runner_rejects_an_invalid_local_hop_before_writing_a_matrix(tmp_path, latency_us, bw_GBps):
    spec = scenario(tmp_path, servers=2, gpus=2).to_runner_spec()
    spec["intra_server"] = {"nvlink_latency_us": latency_us, "nvlink_bw_GBps": bw_GBps}
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(spec))
    assert htsim_runner.main(["--spec", str(path), "--out-dir", str(tmp_path / "out")]) == 2
    assert not list(tmp_path.rglob("*.cm"))


def test_the_runner_rejects_a_local_hop_beyond_the_picosecond_count_before_writing_a_matrix(tmp_path):
    spec = scenario(tmp_path, servers=2, gpus=2).to_runner_spec()
    spec["intra_server"] = {"nvlink_latency_us": 1e20, "nvlink_bw_GBps": NVLINK_BW_GBPS}
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="^a local hop of 1e\\+20 us exceeds the 64-bit picosecond count"):
        htsim_runner.main(["--spec", str(path), "--out-dir", str(tmp_path / "out")])
    assert not list(tmp_path.rglob("*.cm"))


def test_a_local_hop_inside_the_picosecond_count_is_written_as_it_is(tmp_path):
    flows, _ = matrix(tmp_path, nvlink_hop=(1.8e13, NVLINK_BW_GBPS))
    hops = {f["intra_server_ps"] for f in flows if "intra_server_ps" in f}
    assert hops == {round((1.8e13 + CHUNK / (NVLINK_BW_GBPS * 1e3)) * 1e6)}


@pytest.mark.skipif(not SIMULATOR.exists(), reason="htsim_ndp has not been built")
def test_local_hops_run_for_their_hop_time(tmp_path):
    result = predict_collective_time(scenario(tmp_path, servers=2, gpus=2), repo_root=REPO)
    finished, received = {}, {}
    for line in (tmp_path / "run.out").read_text().splitlines():
        match = FINISHED.match(line)
        if match:
            finished[int(match.group(2))] = (match.group(1), float(match.group(3)))
        match = RECEIVED.match(line)
        if match:
            received[int(match.group(1))] = float(match.group(2))
    assert len(finished) == len(received) == 12
    assert finished[1] == ("intra_0_1", hop_ps(1) / 1e6) and finished[3] == ("intra_2_3", hop_ps(1) / 1e6)
    # A local hop arrives when it ends; a network flow arrives before its sender has the last ACK.
    assert all((received[i] == t) == name.startswith("intra_") and received[i] <= t
               for i, (name, t) in finished.items())
    last_arrival_us = max(received.values())
    assert result["breakdown"]["intra_server_ms"] == 0.0
    assert result["predicted_time_ms"] == pytest.approx(last_arrival_us / 1000.0)
    drain_us = max(t for _, t in finished.values()) - last_arrival_us
    assert result["raw_runner_payload"]["sender_drain_us"] == pytest.approx(drain_us)


@pytest.mark.skipif(not SIMULATOR.exists(), reason="htsim_ndp has not been built")
def test_local_copies_of_one_sender_and_channel_never_overlap(tmp_path):
    # Two servers of eight GPUs and a payload large enough that a network hop outlasts a
    # local one, so several steps reach a sender while it is still copying.
    spec = scenario(tmp_path, servers=2, gpus=8)
    predict_collective_time(replace(spec, collective=replace(spec.collective, nchannels=16, tensor_bytes=4 * CHUNK)),
                            repo_root=REPO)
    n = 16
    duration = {}
    for tokens in (line.split() for line in (tmp_path / "tm.cm").read_text().splitlines()):
        if tokens and "->" in tokens[0] and "intra_server_ps" in tokens:
            fields = dict(zip(tokens[1::2], map(int, tokens[2::2])))
            duration[fields["id"]] = fields["intra_server_ps"] / 1e6
    end = {int(m.group(2)): float(m.group(3))
           for m in map(FINISHED.match, (tmp_path / "run.out").read_text().splitlines()) if m}
    assert len(end) == 16 * n * (n - 1) and len(duration) == 16 * 14 * (n - 1)
    for flow, hop in duration.items():
        if (flow - 1) % (n * (n - 1)) >= n:
            # The same channel and position one step earlier. htsim prints six digits.
            assert end[flow] - hop >= end[flow - n] - 2e-5 * end[flow]

"""The receive completion of an NDP flow fires its trigger exactly once.

A ring step starts when the rank has received the previous step, so the chain
needs the receiver's completion, not the sender's cumulative ACK. These tests
run the CPU simulator on a hand-written traffic matrix and skip unless it has
been built (`cd sim && make -j"$(nproc)"`).
"""

from pathlib import Path
import re
import subprocess
import sys

import pytest


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO))

from collective_sim_core.predictor import predict_collective_time  # noqa: E402
from collective_sim_core.runner import run_htsim_runner  # noqa: E402
from collective_sim_core.schema import Scenario  # noqa: E402

SIMULATOR = REPO / "sim/datacenter/htsim_ndp"
FINISHED = re.compile(r"flow_id (\d+) finished at ([0-9.eE+-]+) ")
RECEIVED = re.compile(r"flow_id (\d+) received at ([0-9.eE+-]+)$", re.MULTILINE)
STARTED = re.compile(r"^startflow (\S+) .* at ([0-9.eE+-]+)$", re.MULTILINE)

needs_simulator = pytest.mark.skipif(not SIMULATOR.exists(), reason="htsim_ndp is not built")


def run(tmp_path, tm_lines, *, end_us=2000, options=()):
    tm = tmp_path / "tm.cm"
    tm.write_text("\n".join(tm_lines) + "\n")
    out = subprocess.run(
        [str(SIMULATOR), "-rail", "2", "8", "8", "2", "-nodes", "16", "-tm", str(tm),
         "-o", str(tmp_path / "run"), "-linkspeed", "400000", "-mtu", "9216", "-q", "64",
         "-cwnd", "64", "-queue_type", "composite", "-strat", "ecmp", "-paths", "8",
         "-end", str(end_us), *options],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    ).stdout
    return {int(m.group(1)): float(m.group(2)) for m in FINISHED.finditer(out)}, out


CHAIN = [
    "Nodes 16", "Connections 2", "Triggers 1",
    "0->8 id 1 start 0 size 1000000 recv_done_trigger 1",
    "8->0 id 2 trigger 1 size 1000000",
    "trigger id 1 oneshot",
]


@needs_simulator
def test_native_senders_read_back_wide_flow_sizes_and_fire_the_barrier(tmp_path):
    # NDP reports cumulative ACKs in whole packets. Align sizes so the logged counts are exact.
    mtu = 9216
    sizes = [(threshold // mtu + 1) * mtu for threshold in (2**31, 2**32)]
    finished, out = run(tmp_path, ["Nodes 16", "Connections 2", "Triggers 1",
        f"0->8 id 1 start 0 size {sizes[0]} send_done_trigger 1",
        f"8->0 id 2 trigger 1 size {sizes[1]}\r", "trigger id 1 barrier count 1"], end_us=400_000)
    acknowledged = re.findall(r"flow_id (\d+) finished at \S+ total bytes (\d+)", out)
    assert acknowledged == [(str(i), str(size)) for i, size in enumerate(sizes, 1)]
    started = {m.group(1): float(m.group(2)) for m in STARTED.finditer(out)}
    assert out.count("Trigger 1 fired") == 1
    assert started["ndp_8_0"] == finished[1] < finished[2]


@needs_simulator
@pytest.mark.parametrize("size", [str(1 << 64), "-1", "123oops"])
def test_native_reader_rejects_invalid_unsigned_flow_sizes(tmp_path, size):
    with pytest.raises(subprocess.CalledProcessError) as exc:
        run(tmp_path, ["Nodes 16", "Connections 1", f"0->8 id 1 start 0 size {size}"])
    assert f"unsigned 64-bit byte count at line 3: {size}" in exc.value.stderr


@needs_simulator
@pytest.mark.parametrize("suffix", ["", " size"], ids=["omitted", "bare-size-token"])
def test_native_reader_requires_an_explicit_flow_size(tmp_path, suffix):
    with pytest.raises(subprocess.CalledProcessError) as exc:
        run(tmp_path, ["Nodes 16", "Connections 1", f"0->1 id 1 start 0 intra_server_ps 1000{suffix}"])
    assert "Missing flow size at line 3" in exc.value.stderr


@needs_simulator
@pytest.mark.parametrize("size", [0, 2**64 - 1])
def test_timed_local_transfer_reads_back_unsigned_size_limits(tmp_path, size):
    _, out = run(tmp_path, ["Nodes 16", "Connections 1", f"0->1 id 1 start 0 intra_server_ps 1000 size {size}"])
    assert re.search(rf"flow_id 1 finished at \S+ total bytes {size}$", out, re.MULTILINE)


@needs_simulator
def test_a_receive_completion_fires_its_trigger_once_and_starts_the_next_flow(tmp_path):
    finished, out = run(tmp_path, CHAIN)
    assert out.count("Trigger 1 fired") == 1
    assert set(finished) == {1, 2}
    assert finished[2] > finished[1]


@needs_simulator
def test_every_flow_reports_its_receive_completion_once_before_its_sender_finishes(tmp_path):
    # Flow 2 has no receive trigger and still reports the arrival of its last byte.
    finished, out = run(tmp_path, CHAIN)
    received = [(int(m.group(1)), float(m.group(2))) for m in RECEIVED.finditer(out)]
    assert sorted(flow for flow, _ in received) == [1, 2]
    assert all(at < finished[flow] for flow, at in received)


@needs_simulator
@pytest.mark.parametrize("collective", [
    {"kind": "p2p", "tensor_bytes": 1_000_000},
    {"kind": "alltoall", "tensor_bytes": 100_000, "use_triggers": True},
    {"kind": "allreduce", "tensor_bytes": 1_000_000, "use_triggers": True},
], ids=lambda c: c["kind"])
def test_a_collective_completes_at_its_last_data_arrival(tmp_path, collective):
    result = predict_collective_time(Scenario.from_dict({
        "cluster": {"servers": 2, "gpus_per_server": 2},
        "parallelism": {"tp": 1, "cp": 1, "dp": 1, "ep": 4},
        "collective": {"domain_dims": ["EP"], "placement_order": ["TP", "CP", "DP", "EP"],
                       "participant_ranks": [1, 2] if collective["kind"] == "p2p" else None, **collective},
        "topology": {"kind": "rail", "spines": 2},
        "runner": {"out_dir": str(tmp_path)},
    }), repo_root=REPO)
    out = (tmp_path / "run.out").read_text()
    received = {int(m.group(1)): float(m.group(2)) for m in RECEIVED.finditer(out)}
    finished = {int(m.group(1)): float(m.group(2)) for m in FINISHED.finditer(out)}
    assert received.keys() == finished.keys() and finished
    payload = result["raw_runner_payload"]
    assert payload["makespan_us"] == pytest.approx(max(received.values()))
    assert payload["sender_drain_us"] == pytest.approx(max(finished.values()) - max(received.values()))
    assert payload["sender_drain_us"] > 0.0


# Rank 8 forwards what rank 0 sends it. Rank 0's step 1 is one packet and arrives before
# its step 0. Step s of rank 8 waits for step s-1 of rank 0 and for its own step s-1.
OUT_OF_ORDER = [
    "Nodes 16", "Connections 5", "Triggers 2",
    "0->8 id 1 start 0 size 1000000 recv_done_trigger 1",
    "0->8 id 2 start 0 size 1000 recv_done_trigger 2",
    "8->0 id 3 start 0 size 1000000 send_start_trigger 1",
    "8->1 id 4 trigger 1 size 1000000 send_start_trigger 2",
    "8->2 id 5 trigger 2 size 1000000",
    "trigger id 1 barrier count 2",
    "trigger id 2 barrier count 2",
]


@needs_simulator
def test_a_step_waits_for_its_own_data_when_a_later_step_arrives_first(tmp_path):
    finished, out = run(tmp_path, OUT_OF_ORDER)
    received = {int(m.group(1)): float(m.group(2)) for m in RECEIVED.finditer(out)}
    started = {m.group(1): float(m.group(2)) for m in STARTED.finditer(out)}
    assert set(finished) == {1, 2, 3, 4, 5}
    assert received[2] < received[1]
    # Neither later step starts on the early arrival. Both start when step 0 arrives:
    # step 2 needs step 1 to have started, not to have been acknowledged.
    assert started["ndp_8_1"] == started["ndp_8_2"] == pytest.approx(received[1])
    assert started["ndp_8_2"] < finished[4]


# A wire hop of 6 ms puts the first ACK of flow 1 at 24 ms, after the 20 ms timeout has
# retransmitted its only packet; the ACK of the copy returns at 44 ms. Flow 2 starts at
# 30 ms and finishes at 54 ms. Flow 3 waits for both senders.
DELAYED_ACK = [
    "Nodes 16", "Connections 3", "Triggers 1",
    "0->8 id 1 start 0 size 1000 send_done_trigger 1",
    "1->9 id 2 start 30000000000 size 1000 send_done_trigger 1",
    "8->0 id 3 trigger 1 size 1000",
    "trigger id 1 barrier count 2",
]


@needs_simulator
def test_a_retransmitted_last_packet_finishes_its_sender_once(tmp_path):
    finished, out = run(tmp_path, DELAYED_ACK, end_us=200000,
                        options=("-hop_latency", "6000", "-switch_latency", "0"))
    started = {m.group(1): float(m.group(2)) for m in STARTED.finditer(out)}
    assert out.count("flow_id 1 finished at") == 1 and finished[1] == pytest.approx(24000, rel=1e-3)
    assert finished[2] == pytest.approx(54000, rel=1e-3)
    assert started["ndp_8_0"] == pytest.approx(finished[2])


# Four large and four two-packet flows share a lossless rail fabric. The cumulative ACK of a
# small flow's last packet can overtake the individual ACK of its first packet.
ACK_OVERTAKEN = [
    "Nodes 16", "Connections 8",
    "1->4 id 1 start 0 size 400000", "5->8 id 2 start 0 size 400000",
    "9->12 id 3 start 0 size 400000", "13->0 id 4 start 0 size 400000",
    "0->5 id 5 start 0 size 18432", "4->9 id 6 start 0 size 18432",
    "8->13 id 7 start 0 size 18432", "12->1 id 8 start 0 size 18432",
]


@needs_simulator
def test_a_finished_sender_retransmits_nothing(tmp_path):
    tm = tmp_path / "tm.cm"
    tm.write_text("\n".join(ACK_OVERTAKEN) + "\n")
    out = subprocess.run(
        [str(SIMULATOR), "-rail", "4", "2", "4", "4", "-nodes", "16", "-tm", str(tm),
         "-o", str(tmp_path / "run"), "-linkspeed", "400000", "-mtu", "9216", "-q", "512",
         "-cwnd", "64", "-queue_type", "lossless", "-strat", "ecmp", "-paths", "2", "-end", "200000"],
        cwd=tmp_path, capture_output=True, text=True, check=True,
    ).stdout
    assert sorted(int(m.group(1)) for m in FINISHED.finditer(out)) == list(range(1, 9))
    assert "Rtx: 0 " in out and "RTO" not in out


@needs_simulator
def test_a_truncated_run_reports_no_sender_drain(tmp_path):
    spec = Scenario.from_dict({
        "cluster": {"servers": 2, "gpus_per_server": 2},
        "parallelism": {"tp": 1, "cp": 1, "dp": 1, "ep": 4},
        "collective": {"kind": "allgather", "tensor_bytes": 1024, "nchannels": 1, "use_triggers": True,
                       "domain_dims": ["EP"], "placement_order": ["TP", "CP", "DP", "EP"]},
        "topology": {"kind": "rail", "spines": 2},
        "runner": {"end_us": 7},
    }).to_runner_spec()
    payload = run_htsim_runner(repo_root=REPO, spec=spec, out_dir=str(tmp_path))
    assert 0 < payload["finished_flows"] < payload["expected_flows"]
    assert payload["sender_drain_us"] is None

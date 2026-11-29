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
from collective_sim_core.schema import Scenario  # noqa: E402

SIMULATOR = REPO / "sim/datacenter/htsim_ndp"
FINISHED = re.compile(r"flow_id (\d+) finished at ([0-9.eE+-]+) ")
RECEIVED = re.compile(r"flow_id (\d+) received at ([0-9.eE+-]+)$", re.MULTILINE)

needs_simulator = pytest.mark.skipif(not SIMULATOR.exists(), reason="htsim_ndp is not built")


def run(tmp_path, tm_lines):
    tm = tmp_path / "tm.cm"
    tm.write_text("\n".join(tm_lines) + "\n")
    out = subprocess.run(
        [str(SIMULATOR), "-rail", "2", "8", "8", "2", "-nodes", "16", "-tm", str(tm),
         "-o", str(tmp_path / "run"), "-linkspeed", "400000", "-mtu", "9216", "-q", "64",
         "-cwnd", "64", "-queue_type", "composite", "-strat", "ecmp", "-paths", "8", "-end", "2000"],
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

"""The receive completion of an NDP flow fires its trigger exactly once.

A ring step starts when the rank has received the previous step, so the chain
needs the receiver's completion, not the sender's cumulative ACK. These tests
run the CPU simulator on a hand-written traffic matrix and skip unless it has
been built (`cd sim && make -j"$(nproc)"`).
"""

from pathlib import Path
import re
import subprocess

import pytest


REPO = Path(__file__).resolve().parents[1]
SIMULATOR = REPO / "sim/datacenter/htsim_ndp"
FINISHED = re.compile(r"flow_id (\d+) finished at ([0-9.eE+-]+) ")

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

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


def latency_flags(tmp_path, monkeypatch, *, latency_ns, switch_latency_ns, **overrides_us):
    spec = Scenario.from_dict({
        "cluster": {"servers": 2, "gpus_per_server": 8},
        "parallelism": {"tp": 1, "cp": 1, "dp": 1, "ep": 16},
        "collective": {"kind": "allgather", "tensor_bytes": 1 << 20,
                       "domain_dims": ["EP"], "placement_order": ["TP", "CP", "DP", "EP"]},
        "topology": {"kind": "rail", "latency_ns": latency_ns, "switch_latency_ns": switch_latency_ns},
    }).to_runner_spec()
    spec["topology"].update(overrides_us)
    spec_path = tmp_path / "scenario.json"
    spec_path.write_text(json.dumps(spec))

    def launch(cmd, **_):
        raise Launched(cmd)

    monkeypatch.setattr(htsim_runner, "_run_with_heartbeat", launch)
    with pytest.raises(Launched) as launched:
        htsim_runner.main(["--spec", str(spec_path), "--out-dir", str(tmp_path / "out")])
    cmd = launched.value.args[0]
    return {flag: float(cmd[cmd.index(flag) + 1]) for flag in ("-hop_latency", "-switch_latency")}


@pytest.mark.parametrize(("latency_ns", "switch_latency_ns"), [(800, 800), (1300, 2100), (0, 0)])
def test_the_scenario_delays_reach_the_rail_command(tmp_path, monkeypatch, latency_ns, switch_latency_ns):
    flags = latency_flags(tmp_path, monkeypatch, latency_ns=latency_ns, switch_latency_ns=switch_latency_ns)
    assert flags == {"-hop_latency": latency_ns / 1000, "-switch_latency": switch_latency_ns / 1000}


def test_a_microsecond_field_overrides_the_scenario_delay(tmp_path, monkeypatch):
    flags = latency_flags(tmp_path, monkeypatch, latency_ns=800, switch_latency_ns=800, hop_latency_us=2.5)
    assert flags == {"-hop_latency": 2.5, "-switch_latency": 0.8}

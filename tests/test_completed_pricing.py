"""htsim prices a collective only after every flow of its workload finished.

A run that stops at its time horizon with a flow outstanding must raise rather
than return its partial makespan. A workload without flows is an explicit no-op.
The runner counts distinct flow ids, so a repeated finish line cannot stand in
for a missing flow. These tests need no simulator binary.
"""

from pathlib import Path
import sys

import pytest


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO))

from htsim_runner import _parse_finished_times  # noqa: E402
from collective_sim_core import predictor  # noqa: E402
from collective_sim_core.schema import Scenario  # noqa: E402


def ep16_allgather(out_dir):
    return Scenario.from_dict({
        "cluster": {"servers": 2, "gpus_per_server": 8},
        "parallelism": {"tp": 1, "cp": 1, "dp": 1, "ep": 16},
        "collective": {"kind": "allgather", "tensor_bytes": 8264, "domain_dims": ["EP"],
                       "placement_order": ["TP", "CP", "DP", "EP"], "allgather_model": "nccl_ring"},
        "runner": {"out_dir": str(out_dir)},
    })


def predict(monkeypatch, tmp_path, payload):
    monkeypatch.setattr(predictor, "run_htsim_runner", lambda **_: payload)
    return predictor.predict_collective_time(ep16_allgather(tmp_path), repo_root=REPO)


def test_an_unfinished_workload_raises(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="finished 1 of 2 flows"):
        predict(monkeypatch, tmp_path, {"expected_flows": 2, "finished_flows": 1, "makespan_us": 13.0})


def test_a_finished_workload_prices_its_makespan(monkeypatch, tmp_path):
    result = predict(monkeypatch, tmp_path, {"expected_flows": 2, "finished_flows": 2, "makespan_us": 13.0})
    assert result["breakdown"]["raw_network_ms"] == pytest.approx(0.013)


def test_a_workload_without_flows_takes_no_network_time(monkeypatch, tmp_path):
    result = predict(monkeypatch, tmp_path, {"expected_flows": 0, "finished_flows": 0, "makespan_us": 0.0})
    assert result["breakdown"]["raw_network_ms"] == 0.0


def test_a_repeated_finish_line_counts_one_flow(tmp_path):
    out = tmp_path / "run.out"
    out.write_text(
        "Flow ndp_0_8 flow_id 1 finished at 9.5 total bytes 9216\n"
        "Flow ndp_0_8 flow_id 1 finished at 11.0 total bytes 9216\n"
        "Flow intra_8_9 flow_id 2 finished at 10.0 total bytes 512\n"
    )
    assert _parse_finished_times(out) == (2, 11.0)

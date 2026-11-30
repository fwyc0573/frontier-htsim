"""htsim prices a collective only after every flow of its workload finished.

A run that stops at its time horizon with a flow outstanding must raise rather
than return its partial makespan. A workload without flows is an explicit no-op.
The runner counts distinct flow ids, both for the price and for stopping a run
early, so a repeated finish line cannot stand in for a missing flow. The runner
takes only an end time htsim_ndp reads as a horizon, since an end time of 0 runs
without one, and only a heartbeat interval of whole seconds, where 0 turns the
progress heartbeat off. These tests need no simulator binary.
"""

import json
from pathlib import Path
import sys
import time

import pytest


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO))

import htsim_runner  # noqa: E402
from htsim_runner import _parse_completion_times, _run_with_heartbeat  # noqa: E402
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
        "Flow ndp_0_8 flow_id 1 received at 9.0\n"
        "Flow ndp_0_8 flow_id 1 finished at 9.5 total bytes 9216\n"
        "Flow ndp_0_8 flow_id 1 finished at 11.0 total bytes 9216\n"
        "Flow intra_8_9 flow_id 2 received at 10.0\n"
        "Flow intra_8_9 flow_id 2 finished at 10.0 total bytes 512\n"
    )
    assert _parse_completion_times(out, expected_flows=2) == (2, 10.0, 1.0)


def test_the_workload_completes_at_the_last_arrival_not_at_the_last_ack(tmp_path):
    out = tmp_path / "run.out"
    out.write_text(
        "Flow ndp_0_8 flow_id 1 received at 5.0\n"
        "Flow intra_8_9 flow_id 2 received at 6.0\n"
        "Flow intra_8_9 flow_id 2 finished at 6.0 total bytes 512\n"
        "Flow ndp_0_8 flow_id 1 finished at 7.5 total bytes 9216\n"
    )
    assert _parse_completion_times(out, expected_flows=2) == (2, 6.0, 1.5)


def test_an_output_without_received_lines_is_rejected(tmp_path):
    # A simulator built before the received line existed would otherwise be priced at the last ACK.
    out = tmp_path / "run.out"
    out.write_text("Flow ndp_0_8 flow_id 1 finished at 9.5 total bytes 9216\n")
    with pytest.raises(RuntimeError, match="1 finished flows have no received line"):
        _parse_completion_times(out, expected_flows=1)


def test_an_early_stop_waits_for_every_distinct_flow(tmp_path):
    # Flow 1 reports twice before flow 2 finishes; the run must go on until flow 2 has finished.
    script = (
        "import time\n"
        "print('Flow a flow_id 1 received at 1.0', flush=True)\n"
        "print('Flow a flow_id 1 finished at 1.0 total bytes 1', flush=True)\n"
        "print('Flow a flow_id 1 finished at 2.0 total bytes 1', flush=True)\n"
        "time.sleep(1.0)\n"
        "print('Flow b flow_id 2 received at 3.0', flush=True)\n"
        "print('Flow b flow_id 2 finished at 3.0 total bytes 1', flush=True)\n"
        "time.sleep(60)\n"
    )
    out = tmp_path / "run.out"
    start = time.monotonic()
    _run_with_heartbeat([sys.executable, "-c", script], cwd=None, stdout_path=out,
                        stderr_path=tmp_path / "run.err", heartbeat_s=0, progress=False,
                        stop_on_finished=True, expected_flows=2)
    assert time.monotonic() - start < 30
    assert _parse_completion_times(out, expected_flows=2) == (2, 3.0, 0.0)


class Launched(Exception):
    pass


def run_with_end(tmp_path, monkeypatch, end_us, *cli):
    """The runner's exit status, or the command it would launch, for a spec ending at `end_us`."""
    spec = ep16_allgather(tmp_path / "out").to_runner_spec()
    if end_us is None:
        del spec["sim"]
    else:
        spec["sim"]["end_us"] = end_us
    return run_spec(tmp_path, monkeypatch, spec, *cli)


def run_spec(tmp_path, monkeypatch, spec, *cli):
    """The runner's exit status, or the arguments of the launch it would make (its command as `cmd`), for `spec`."""
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(spec))

    def launch(cmd, **kwargs):
        raise Launched(dict(kwargs, cmd=cmd))

    # The spec file stands in for the binary, which is never launched.
    monkeypatch.setattr(htsim_runner, "HTSIM_BIN", path)
    monkeypatch.setattr(htsim_runner, "_run_with_heartbeat", launch)
    try:
        return htsim_runner.main(["--spec", str(path), "--out-dir", str(tmp_path / "out"), *cli])
    except Launched as launched:
        return launched.args[0]


@pytest.mark.parametrize(("end_us", "cli"), [
    (None, ("--end-us", "0")), (0, ()), (False, ()), (0.0, ()), ("", ()), (2**31, ()), (2**32, ()), (-1, ()),
    (True, ()), (7.0, ())])
def test_the_runner_rejects_an_end_time_htsim_ndp_would_not_read_as_that_horizon(
        tmp_path, monkeypatch, capsys, end_us, cli):
    assert run_with_end(tmp_path, monkeypatch, end_us, *cli) == 2
    assert "Error: end_us must be an integer in 1..2147483647 us" in capsys.readouterr().err
    assert not list(tmp_path.rglob("*.cm"))


@pytest.mark.parametrize("end_us", [1, 20_000_000, 2**31 - 1])
def test_an_end_time_htsim_ndp_reads_reaches_it_as_given(tmp_path, monkeypatch, end_us):
    command = run_with_end(tmp_path, monkeypatch, end_us)["cmd"]
    assert command[command.index("-end") + 1] == str(end_us)


def test_a_spec_without_an_end_time_runs_to_the_default_horizon(tmp_path, monkeypatch):
    command = run_with_end(tmp_path, monkeypatch, None)["cmd"]
    assert command[command.index("-end") + 1] == "20000000"


@pytest.mark.parametrize("heartbeat_s", ["5", 5.0, True, -1, False, 0.0, ""])
def test_the_runner_rejects_a_heartbeat_interval_that_is_not_whole_seconds(
        tmp_path, monkeypatch, capsys, heartbeat_s):
    spec = ep16_allgather(tmp_path / "out").to_runner_spec()
    spec["runner"]["heartbeat_s"] = heartbeat_s
    assert run_spec(tmp_path, monkeypatch, spec, "--progress") == 2
    assert f"Error: heartbeat_s must be an integer >= 0 s; got {heartbeat_s!r}." in capsys.readouterr().err
    assert not list(tmp_path.rglob("*.cm"))


@pytest.mark.parametrize(("heartbeat_s", "resolved"), [("omitted", 5), (None, 5), (0, 0), (1, 1)])
def test_the_run_takes_the_heartbeat_interval_as_given(tmp_path, monkeypatch, heartbeat_s, resolved):
    spec = ep16_allgather(tmp_path / "out").to_runner_spec()
    if heartbeat_s == "omitted":
        del spec["runner"]["heartbeat_s"]
    else:
        spec["runner"]["heartbeat_s"] = heartbeat_s
    assert run_spec(tmp_path, monkeypatch, spec, "--progress")["heartbeat_s"] == resolved

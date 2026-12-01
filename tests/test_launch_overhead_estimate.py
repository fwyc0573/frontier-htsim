"""The package's all-reduce launch-overhead estimate applies the checks of a priced run.

Callers such as Frontier read this term without running the simulator. It rejects what
`predict_collective_time` rejects before its run and reports the term that prediction adds.
These tests need no simulator binary.
"""

from pathlib import Path
import sys

import pytest


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

import collective_sim_core  # noqa: E402
from collective_sim_core import predictor  # noqa: E402
from collective_sim_core.schema import Scenario  # noqa: E402


estimate = collective_sim_core.estimate_intra_server_allreduce_launch_overhead_us


def allreduce(tmp_path, *, servers=1, gpus_per_server=8, ep=8, dp=1, **terms):
    return {
        "cluster": {"servers": servers, "gpus_per_server": gpus_per_server},
        "parallelism": {"tp": 1, "cp": 1, "dp": dp, "ep": ep},
        "collective": {"kind": "allreduce", "tensor_bytes": 65536, "exclude_intra_server": True,
                       "domain_dims": ["EP"], "placement_order": ["TP", "CP", "EP", "DP"]},
        "intra_server": {"model": "nvlink_analytic", **terms},
        "runner": {"out_dir": str(tmp_path)},
    }


def test_a_ring_all_reduce_in_one_server_adds_the_launch_term_once_per_step(tmp_path):
    # Eight GPUs in one server take 2 * (8 - 1) = 14 ring steps.
    scenario = allreduce(tmp_path, nvlink_allreduce_launch_overhead_us=3.0)
    assert estimate(scenario) == 42.0
    assert estimate(Scenario.from_dict(scenario)) == 42.0


def test_the_estimate_is_the_term_the_prediction_adds(monkeypatch, tmp_path):
    monkeypatch.setattr(predictor, "run_htsim_runner", lambda **kwargs: {"expected_flows": 0})
    scenario = allreduce(tmp_path, nvlink_allreduce_launch_overhead_us=3.0)
    prediction = collective_sim_core.predict_collective_time(scenario, repo_root=REPO)
    assert prediction["assumptions"]["estimated_allreduce_launch_overhead_us"] == estimate(scenario)


def test_a_model_without_nvlink_time_reports_no_launch_term(tmp_path):
    assert estimate(allreduce(tmp_path, nvlink_allreduce_launch_overhead_us=3.0) | {
        "intra_server": {"model": "legacy_fabric"}}) == 0.0


@pytest.mark.parametrize(("overhead", "message"), [
    (-3.0, "^intra_server.nvlink_allreduce_launch_overhead_us must be >= 0$"),
    ("3", "^intra_server.nvlink_allreduce_launch_overhead_us must be a finite number, got '3'$"),
    (True, "^intra_server.nvlink_allreduce_launch_overhead_us must be a finite number, got True$"),
])
def test_a_launch_term_the_prediction_rejects_is_rejected(tmp_path, overhead, message):
    with pytest.raises(ValueError, match=message):
        estimate(allreduce(tmp_path, nvlink_allreduce_launch_overhead_us=overhead))


def test_an_explicit_group_is_checked_against_the_job_as_a_priced_run_checks_it(monkeypatch, tmp_path):
    def run_htsim_runner(**kwargs):
        raise AssertionError("the group is rejected before the run")

    monkeypatch.setattr(predictor, "run_htsim_runner", run_htsim_runner)
    scenario = allreduce(tmp_path, gpus_per_server=4, ep=4, nvlink_allreduce_launch_overhead_us=25.0)
    scenario["collective"]["participant_ranks"] = [0, 1, 2, 3]
    # Four GPUs in one server take 2 * (4 - 1) = 6 ring steps.
    assert estimate(scenario) == 150.0
    for ranks, message in (([0, 1, 4, 5], r"must be within \[0, 3\]"), ([0], "at least 2 ranks")):
        scenario["collective"]["participant_ranks"] = ranks
        with pytest.raises(ValueError, match=message):
            estimate(scenario)
        with pytest.raises(ValueError, match=message):
            collective_sim_core.predict_collective_time(scenario, repo_root=REPO)


def test_groups_that_differ_in_spanning_servers_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="sit in one server"):
        estimate(allreduce(tmp_path, servers=3, gpus_per_server=4, ep=3, dp=4))


def shared_tp_plan(tmp_path, model, *, bw=450.0, efficiency=0.8, latency=1.0, overhead=3.0):
    """A Step TP8 all-reduce plan on 2 x 8 GPUs whose local service prediction prices from its NVLink fit."""
    context = {"evidence_kind": "cpu_fixture"}
    plan = {"phase": "shared_tp", "sizes": [16, 16], "groups": [list(range(8)), list(range(8, 16))],
            "tensors": [{"name": "output", "dtype": "bfloat16", "columns": 4096, "element_size": 2,
                         "row_stride": 4096}],
            "graph_mode": "none", "context": context, "buffers": {"ordinary": True},
            "stages": [["AllReduce", 0, None]]}
    fit = {"a_ms": 2 * (8 - 1) * (latency + overhead) / 1000,
           "b_ms_per_byte": 2 * (8 - 1) / 8 / (bw * efficiency * 1e9) * 1000,
           "range_bytes": [1, 100000000], "design_matrix_rank": 2, "distinct_sizes": 3,
           "calibration_receipt": "cpu_fixture", "signed_residuals_ms": [-0.1, 0.2, 0.0],
           "qualification": {"status": "PASS", "independent": True, "observations": ["cpu_fixture"]}}
    local_parameters = {"context": context, "model_identity": "cpu_fixture", "evidence_kind": "cpu_fixture",
                        "tp_nvlink": {"nvlink_one_way_bw_GBps": bw, "nvlink_efficiency": efficiency,
                                      "nvlink_latency_us": latency,
                                      "nvlink_allreduce_launch_overhead_us": overhead, "fit": fit}}
    return {
        "cluster": {"servers": 2, "gpus_per_server": 8},
        "parallelism": {"tp": 8, "dp": 2},
        "collective": {"kind": "plan", "tensor_bytes": 0, "domain_dims": ["TP"], "placement_order": ["TP", "DP"],
                       "intra_server_combine_rule": "sum", "plan": plan, "local_parameters": local_parameters},
        "intra_server": {"model": model},
        "runner": {"out_dir": str(tmp_path)},
    }


@pytest.mark.parametrize("model", ["nvlink_analytic", "legacy_fabric"])
def test_a_step_plan_that_prediction_prices_is_rejected(tmp_path, monkeypatch, model):
    def no_run(**_):
        raise AssertionError("a TP plan prices its local service without a run")

    monkeypatch.setattr(predictor, "run_htsim_runner", no_run)
    scenario = shared_tp_plan(tmp_path, model)
    operand_bytes = 16 * 4096 * 2
    priced = predictor.predict_collective_time(Scenario.from_dict(scenario))
    assert priced["predicted_time_ms"] == pytest.approx(
        2 * (8 - 1) / 8 * operand_bytes / (450.0 * 0.8 * 1e9) * 1000 + 2 * (8 - 1) * (1.0 + 3.0) / 1000)
    with pytest.raises(ValueError, match="^a Step plan takes its local service from collective.local_parameters"):
        estimate(scenario)


@pytest.mark.parametrize("model", ["nvlink_analytic", "legacy_fabric"])
@pytest.mark.parametrize("body", ["omitted", None])
def test_a_plan_kind_without_a_plan_is_rejected(tmp_path, monkeypatch, model, body):
    def no_run(**_):
        raise AssertionError("an invalid scenario is rejected before a run")

    monkeypatch.setattr(predictor, "run_htsim_runner", no_run)
    scenario = shared_tp_plan(tmp_path, model)
    if body == "omitted":
        del scenario["collective"]["plan"]
    else:
        scenario["collective"]["plan"] = body
    for entry in (Scenario.from_dict(scenario).validate, lambda: estimate(scenario),
                  lambda: predictor.predict_collective_time(Scenario.from_dict(scenario))):
        with pytest.raises(ValueError, match="^collective.kind='plan' requires collective.plan$"):
            entry()

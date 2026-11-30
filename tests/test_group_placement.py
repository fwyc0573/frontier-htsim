"""Implicit domain groups must agree on whether they span servers.

Without `participant_ranks` a scenario stands for every group of its domain,
and the NVLink model reads the placement of one representative group. When
some groups sit in one server and others span servers, that one reading would
drop the network time of the spanning groups, so the predictor rejects the
scenario before it runs the simulator. These tests need no simulator binary.
"""

from pathlib import Path
import sys
import tracemalloc

import pytest


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(REPO))

from collective_sim_core import predictor  # noqa: E402
from collective_sim_core.layout import (  # noqa: E402
    domain_group_server_counts, domain_groups, first_domain_group)
from collective_sim_core.schema import Scenario  # noqa: E402


FINISHED = {"expected_flows": 2, "finished_flows": 2, "makespan_us": 1000.0}


def ep_allgather(out_dir, *, servers, ep, dp, model="nvlink_analytic", participant_ranks=None):
    return Scenario.from_dict({
        "cluster": {"servers": servers, "gpus_per_server": 4},
        "parallelism": {"tp": 1, "cp": 1, "dp": dp, "ep": ep},
        "collective": {"kind": "allgather", "tensor_bytes": 8192, "domain_dims": ["EP"],
                       "placement_order": ["TP", "CP", "EP", "DP"], "exclude_intra_server": True,
                       "participant_ranks": participant_ranks},
        "intra_server": {"model": model},
        "runner": {"out_dir": str(out_dir)},
    })


def runner_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(predictor, "run_htsim_runner", lambda **kwargs: calls.append(kwargs) or FINISHED)
    return calls


def test_groups_that_differ_in_spanning_servers_are_rejected_before_the_run(monkeypatch, tmp_path):
    calls = runner_calls(monkeypatch)
    with pytest.raises(ValueError) as error:
        predictor.predict_collective_time(ep_allgather(tmp_path, servers=3, ep=3, dp=4), repo_root=REPO)
    assert "[[0, 1, 2], [9, 10, 11]] sit in one server" in str(error.value)
    assert "[[3, 4, 5], [6, 7, 8]] span servers" in str(error.value)
    assert calls == []


@pytest.mark.parametrize("layout", [
    {"servers": 2, "ep": 4, "dp": 2},
    {"servers": 2, "ep": 8, "dp": 1},
    {"servers": 3, "ep": 3, "dp": 4, "participant_ranks": [3, 4, 5]},
    {"servers": 3, "ep": 3, "dp": 4, "model": "legacy_fabric"},
], ids=["every group in one server", "every group spans servers", "explicit ranks", "fabric model"])
def test_other_placements_run(monkeypatch, tmp_path, layout):
    calls = runner_calls(monkeypatch)
    result = predictor.predict_collective_time(ep_allgather(tmp_path, **layout), repo_root=REPO)
    assert len(calls) == 1
    assert result["breakdown"]["raw_network_ms"] == pytest.approx(1.0)


def test_direct_layout_counts_inner_and_outer_dimensions_once():
    layout = dict(placement_order=("TP", "DP", "TP", "DP"), domain_dims=("TP", "TP"),
                  dim_sizes={"TP": 2, "DP": 2})
    assert first_domain_group(**layout) == (0, 1)
    assert domain_groups(**layout) == [(0, 1), (2, 3)]


def test_the_representative_group_is_built_without_the_others():
    order = ("TP", "EP", "CP", "DP")
    sizes = {"TP": 2, "CP": 3, "DP": 2, "EP": 2}
    assert first_domain_group(placement_order=order, domain_dims=("EP", "DP"), dim_sizes=sizes) == \
        domain_groups(placement_order=order, domain_dims=("EP", "DP"), dim_sizes=sizes)[0]

    def representative(dp):
        tracemalloc.start()
        counts = domain_group_server_counts(
            placement_order=("TP", "CP", "EP", "DP"), domain_dims=("EP",),
            dim_sizes={"TP": 1, "CP": 1, "DP": dp, "EP": 2}, gpus_per_server=8)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return counts, peak

    small_counts, small_peak = representative(2)
    large_counts, large_peak = representative(1 << 16)
    assert small_counts == large_counts == {0: 2}
    # Building all 65536 EP groups takes megabytes; the first group alone does not grow with DP.
    assert large_peak <= 2 * small_peak

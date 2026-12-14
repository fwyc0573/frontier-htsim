"""Binding of the observed H800 communicator from the public scenario to the child."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import htsim_runner as runner
from collective_sim_core.schema import Scenario


def scenario(**changes):
    sizes = [524288, 2048, 2048]
    return dict(scenario_profile="h800_rail", cluster=dict(servers=2, gpus_per_server=8),
                parallelism=dict(tp=8, dp=2),
                collective=dict(kind="allgather", domain_dims=["DP"], placement_order=["TP", "DP"],
                                allgather_model="nccl_ring", rank_tensor_bytes=[sizes, sizes],
                                nchannels=16) | changes)


@pytest.mark.parametrize("changes", [
    dict(nchannels=4), dict(placement_order=["DP", "TP"]),
    dict(rank_tensor_bytes=[[100, 10], [101, 10]]),
    dict(rank_tensor_bytes=[[100], [100]]), dict(rank_tensor_bytes=[[1] * 5] * 2),
    dict(kind="reducescatter"),
])
def test_no_pat_outside_profile(changes):
    assert "effective_nchannels" not in Scenario.from_dict(scenario(**changes)).allgather_group_diagnostics()


def test_hardware_override_disables_pat():
    source = scenario()
    source["network"] = {"linkspeed_mbps": 123456}
    assert "effective_nchannels" not in Scenario.from_dict(source).allgather_group_diagnostics()


@pytest.mark.parametrize("ranked", [True, False])
def test_h800_grouped_child_plan(tmp_path, monkeypatch, ranked):
    source = scenario()
    if not ranked:
        coll = source["collective"]
        coll["tensor_bytes"] = coll.pop("rank_tensor_bytes")[0]
    spec = Scenario.from_dict(source).to_runner_spec()
    assert spec["collective"]["effective_nchannels"] == 2
    assert spec["collective"]["nchannels"] == 16
    path = tmp_path / "input.json"
    path.write_text(json.dumps(spec))

    class MatrixReady(Exception):
        pass

    make_flows = runner._collective_flows

    def inspect(**kwargs):
        bound = kwargs["spec"]
        assert bound.nchannels == 2 and bound.pat_simple == (17.6, 36.0)
        flows, _ = make_flows(**kwargs)
        assert {f.src for f in flows} == set(range(16))
        for rank in range(16):
            sent = [f for f in flows if f.src == rank]
            assert sum(f.size for f in sent) == 524288 + 2 * 2048
            assert max(f.size for f in sent) == 65536
            assert sum(f.start == 0 for f in sent) == 2
        raise MatrixReady

    monkeypatch.setattr(runner, "_collective_flows", inspect)
    with pytest.raises(MatrixReady):
        runner.main(["--spec", str(path), "--no-build", "--out-dir", str(tmp_path / "out")])

"""NCCL pairwise All-to-Allv: byte matrices, sparse rounds and completed CPU timings."""
from dataclasses import replace
from pathlib import Path
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from htsim_runner import CollectiveSpec, FlowDef, TriggerDef, _collective_flows
from collective_sim_core import Scenario, predict_collective_time

needs_binary = pytest.mark.skipif(not (REPO / 'sim/datacenter/htsim_ndp').is_file(), reason='build htsim_ndp')


def uniform(n, size):
    return [[0 if i == j else size for j in range(n)] for i in range(n)]


def scenario(out, payload, *, n=4, gpus=2, ranks=None, model='nvlink_analytic', **collective):
    return Scenario.from_dict({
        'cluster': {'servers': n // gpus, 'gpus_per_server': gpus}, 'parallelism': {'ep': n},
        'collective': {'kind': 'alltoall', 'domain_dims': ['EP'], 'placement_order': ['EP'],
                       'participant_ranks': ranks, 'tensor_bytes': payload, **collective},
        'intra_server': {'model': model}, 'runner': {'out_dir': str(out), 'end_us': 10_000},
    })


def price(out, payload, **kwargs):
    result = predict_collective_time(scenario(out, payload, **kwargs), repo_root=REPO)
    run = result['raw_runner_payload']
    assert run['finished_flows'] == run['expected_flows']
    return result


@pytest.mark.parametrize('matrix,error', [({'0': [0]}, 'square byte matrix'), ([], 'one row per participant'), (uniform(3, 1), 'participant'),
    ([0] * 4, 'row 0'), ([[0, 1, 2]] * 4, 'row 0'), ([[0, -1, 2, 3]] * 4, 'non-negative integer'),
    ([[0, 1.0, 2, 3]] * 4, 'non-negative integer'), ([[0, True, 2, 3]] * 4, 'non-negative integer'),
    ([[0, '1', 2, 3]] * 4, 'non-negative integer'), ([[1, 2, 3, 4]] * 4, 'diagonal')])
def test_invalid_matrix_rejected_by_scenario_and_flow_generator(tmp_path, matrix, error):
    with pytest.raises(ValueError, match=error):
        scenario(tmp_path, matrix).to_runner_spec()
    spec = CollectiveSpec('alltoall', ('EP',), ('EP',), True, alltoall_model='nccl_pairwise')
    with pytest.raises(ValueError, match=error):
        _collective_flows(spec=spec, nodes=4, servers=2, gpus_per_server=2, tp=1, cp=1, dp=1, ep=4,
                          tensor_bytes=matrix, seed=1)


@pytest.mark.parametrize('kind,model', [('alltoall', 'pairwise_steps'), ('alltoall', 'full_mesh'),
                                       ('allgather', 'nccl_pairwise')])
def test_matrix_only_has_one_schedule(tmp_path, kind, model):
    with pytest.raises(ValueError, match='alltoall.*nccl_pairwise'):
        scenario(tmp_path, uniform(4, 1), kind=kind, alltoall_model=model).to_runner_spec()


def test_sparse_rounds_use_group_indices_and_only_wait_for_present_pairs():
    ranks = (6, 1, 4, 3, 7, 0)  # rank order differs from physical order [0,1,3], [4,6,7]
    spec = CollectiveSpec('alltoall', ('EP',), ('EP',), True,
                          alltoall_model='nccl_pairwise', participant_ranks=ranks)
    matrix = uniform(6, 0)
    matrix[5][2], matrix[0][1] = 13, 29  # shift 0: 0->4 and 6->1
    matrix[3][0] = 7  # shift 2: 3->6; every pair in shift 1 is empty
    kwargs = dict(nodes=8, servers=2, gpus_per_server=4, tp=1, cp=1, dp=1, ep=8, seed=1)
    flows, barriers = _collective_flows(spec=spec, tensor_bytes=matrix, **kwargs)
    assert flows == [FlowDef(0, 4, 13, start=0, send_done_trigger=1),
                     FlowDef(6, 1, 29, start=0, send_done_trigger=1), FlowDef(3, 6, 7, trigger=1)]
    assert barriers == [TriggerDef(1, 'barrier', 2)]
    with pytest.raises(ValueError, match='same number of participants'):
        _collective_flows(spec=replace(spec, participant_ranks=ranks[1:]), tensor_bytes=uniform(5, 1), **kwargs)


@needs_binary
@pytest.mark.parametrize('scalar', [0, 32767, 32768])
def test_uniform_network_time_and_serialized_flows_are_identical(tmp_path, scalar):
    pair_bytes = max(1, (scalar + 3) // 4)
    old = price(tmp_path / 'scalar', scalar)
    new = price(tmp_path / 'matrix', uniform(4, pair_bytes))
    assert (tmp_path / 'matrix/tm.cm').read_bytes() == (tmp_path / 'scalar/tm.cm').read_bytes()
    assert new['breakdown']['network_ms'] == old['breakdown']['network_ms'] > 0
    assert new['predicted_time_ms'] == old['predicted_time_ms']
    if scalar == 4 * pair_bytes:
        assert new['breakdown'] == old['breakdown']


@needs_binary
def test_empty_pairs_have_no_network_or_nvlink_work(tmp_path):
    result = price(tmp_path, uniform(4, 0))
    assert result['predicted_time_ms'] == 0
    assert (tmp_path / 'tm.cm').read_text().splitlines() == ['Nodes 4', 'Connections 0', 'Triggers 0']


@needs_binary
def test_explicit_singleton_has_no_peers(tmp_path):
    assert price(tmp_path, [[0]], ranks=[3])['predicted_time_ms'] == 0


@needs_binary
def test_local_and_network_use_the_same_implicit_multidimensional_group(tmp_path):
    # TP is physically innermost, but EP is the first domain dim: group [0, 2, 1, 3].
    matrix = uniform(4, 0)
    matrix[0][1], matrix[1][3] = 500, 300  # 0->2 crosses servers, 2->3 stays local
    sc = scenario(tmp_path, matrix, domain_dims=['EP', 'TP'], placement_order=['TP', 'EP'])
    sc = replace(sc, parallelism=replace(sc.parallelism, tp=2, ep=2))
    result = predict_collective_time(sc, repo_root=REPO)
    assert result['assumptions']['estimated_bytes_per_rank'] == 300
    assert (tmp_path / 'tm.cm').read_text().splitlines() == [
        'Nodes 4', 'Connections 1', 'Triggers 0', '0->2 id 1 start 0 size 500']


@needs_binary
def test_local_only_matrix_prices_only_its_active_nvlink_round(tmp_path):
    matrix = uniform(8, 0)
    matrix[2][0], matrix[6][4] = 24000, 36000  # same shift on two servers: the slower copy sets the time
    result = price(tmp_path, matrix, n=8, gpus=4)
    assert result['raw_runner_payload']['expected_flows'] == 0
    assert result['assumptions']['estimated_steps'] == 1
    assert result['assumptions']['estimated_bytes_per_rank'] == 36000
    assert result['predicted_time_ms'] == pytest.approx((0.5 + 36000 / (450 * 0.8 * 1000)) / 1000)


@needs_binary
def test_one_heavy_pair_is_slower_than_uniform_at_equal_total_bytes(tmp_path):
    """One GPU serializes all bytes on one NIC; uniform directed sends use four NICs concurrently."""
    even = uniform(4, 256 * 1024)
    heavy = uniform(4, 0)
    heavy[0][1] = sum(map(sum, even))
    old = price(tmp_path / 'uniform', even, gpus=1)
    new = price(tmp_path / 'heavy', heavy, gpus=1)
    assert new['raw_runner_payload']['tm_total_bytes'] == old['raw_runner_payload']['tm_total_bytes']
    assert new['predicted_time_ms'] > old['predicted_time_ms']


@needs_binary
def test_two_active_rounds_are_slower_than_one_parallel_round(tmp_path):
    """At equal bytes the second send waits behind a barrier only in the two-round placement."""
    concurrent, serial = uniform(4, 0), uniform(4, 0)
    concurrent[0][2] = concurrent[1][3] = serial[0][2] = serial[1][2] = 256 * 1024
    assert price(tmp_path / 'serial', serial)['predicted_time_ms'] > price(tmp_path / 'parallel', concurrent)['predicted_time_ms']

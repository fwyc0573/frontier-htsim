"""NCCL pairwise All-to-Allv: byte matrices, sparse rounds and completed CPU timings."""
from collections import UserList
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from htsim_runner import CollectiveSpec, FlowDef, TriggerDef, _collective_flows, generate_tm_from_spec, run_htsim
from collective_sim_core import Scenario, predict_collective_time

needs_binary = pytest.mark.skipif(not (REPO / 'sim/datacenter/htsim_ndp').is_file(), reason='build htsim_ndp')
REVERSED_EP4 = CollectiveSpec('alltoall', ('EP',), ('EP',), True, alltoall_model='nccl_pairwise',
                              participant_ranks=(3, 2, 1, 0))
EP4_JOB = dict(nodes=4, servers=2, gpus_per_server=2, tp=1, cp=1, dp=1, ep=4, seed=0)
RAIL_RUN = dict(topology='rail', linkspeed_mbps=400000, mtu=4096, q_pkts=64, cwnd_pkts=64, end_us=1000, spines=8,
                servers_per_tor=16, ocs_topo_file='', rail3_topo_file='', ocs3_topo_file='', ocs3_dump_reach_file='',
                mixnet_eps_topo_file='', mixnet_ocs_schedule_file='', mixnet_ocs_planes=1,
                mixnet_ocs_link_speed_gbps=400, mixnet_ocs_queue_pkts=64, mixnet_ocs_no_drop=True,
                mixnet_ocs_link_latency_ns=0, mixnet_ocs_switch_latency_ns=0, podsize=0, tor_down=16, tor_up=0,
                oversub=1, latency_ns=800, switch_latency_ns=800, hop_latency_us=None, switch_latency_us=None, paths=8,
                queue_type='composite', rail_selection='sender_gpu', progress=False, print_args=False,
                heartbeat_s=5, stop_on_finished=False)


class IndexOnly:
    """Converts through `__index__`, as a boolean tensor does, without being an integer type."""

    def __index__(self):
        return 1


class ShiftedInt(int):
    """Equal to its integer value, but converts to the next one."""

    def __int__(self):
        return int.__int__(self) + 1


class ArrayLike:
    """Carries the metadata of a 0-d integer array without being a NumPy object."""

    ndim = 0

    class dtype:
        kind = 'i'

    def __init__(self, value):
        self.value = value

    def __int__(self):
        return self.value

    def __float__(self):
        return float(self.value)


def numpy_subclass():
    np = pytest.importorskip('numpy')
    return type('ShiftedInt64', (np.int64,), {'__int__': lambda self: int(np.int64(self)) + 1})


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


@pytest.mark.parametrize('matrix,error', [({'0': [0]}, 'square byte matrix'), ([], 'nonempty vector'), (uniform(3, 1), 'participant'),
    ([0] * 4, 'positive exact integers'), ([[0, 1, 2]] * 4, 'row 0'), ([[0, -1, 2, 3]] * 4, 'non-negative integer'),
    ([[0, 1.0, 2, 3]] * 4, 'non-negative integer'), ([[0, True, 2, 3]] * 4, 'non-negative integer'),
    ([[0, 1 << 64, 2, 3]] * 4, 'unsigned 64-bit'),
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


def test_direct_runner_spec_counts_a_repeated_domain_dimension_once():
    spec = CollectiveSpec('alltoall', ('EP', 'EP'), ('EP',), True, alltoall_model='nccl_pairwise')
    matrix = UserList(UserList(row) for row in uniform(4, 2))
    flows, barriers = _collective_flows(spec=spec, nodes=4, servers=2, gpus_per_server=2, tp=1, cp=1,
                                        dp=1, ep=4, tensor_bytes=matrix, seed=1)
    assert sorted((f.src, f.dst, f.size) for f in flows) == [
        (src, dst, 2) for src in range(4) for dst in range(4) if src // 2 != dst // 2]
    assert barriers == [TriggerDef(1, 'barrier', 4)]


def test_direct_scalar_repeated_domain_writes_the_four_rank_schedule(tmp_path):
    # D167 accepts this four-rank result in place of 8012f9c's 128 one-byte flows.
    spec = CollectiveSpec('alltoall', ('EP', 'EP'), ('EP',), True, alltoall_model='nccl_pairwise')
    tm, _ = generate_tm_from_spec(tmp_path, spec=spec, nodes=4, servers=2, gpus_per_server=2,
                                  tp=1, cp=1, dp=1, ep=4, tensor_bytes=8, seed=0)
    assert tm.read_bytes() == b"""Nodes 4
Connections 8
Triggers 1
0->2 id 1 start 0 size 2 send_done_trigger 1
1->3 id 2 start 0 size 2 send_done_trigger 1
2->0 id 3 start 0 size 2 send_done_trigger 1
3->1 id 4 start 0 size 2 send_done_trigger 1
0->3 id 5 trigger 1 size 2
1->2 id 6 trigger 1 size 2
2->1 id 7 trigger 1 size 2
3->0 id 8 trigger 1 size 2
trigger id 1 barrier count 4
"""


def test_numeric_scalars_preserve_traffic_and_runner_spec(tmp_path):
    np = pytest.importorskip('numpy')
    spec = CollectiveSpec('alltoall', ('EP',), ('EP',), True, alltoall_model='nccl_pairwise',
                          participant_ranks=(3, 2, 1, 0))
    def traffic(label, payload):
        tm, _ = generate_tm_from_spec(tmp_path / label, spec=spec, nodes=4, servers=2, gpus_per_server=2,
                                      tp=1, cp=1, dp=1, ep=4, tensor_bytes=payload, seed=0)
        return tm.read_bytes()

    golden = traffic('int', 8)
    assert sha256(golden).hexdigest() == 'cf820a31d6a97e16ddd5ff0b4e802242ff43aa87062ee3a2d6a132902b34d4e2'
    assert golden.count(b' size 2') == 8
    assert traffic('numpy', np.int64(8)) == golden
    assert traffic('float', 8.5) == traffic('float32', np.float32(8.5)) == golden
    # A fixed-width ceil division would overflow when adding n-1 to this scalar.
    maximum = np.iinfo(np.int64).max
    assert traffic('wide-numpy', np.int64(maximum)) == traffic('wide-int', int(maximum))
    # Adding n-1 to this whole count rounds up in a double.
    assert traffic('wide-float', float(2 ** 53)) == traffic('wide-exact', 2 ** 53)
    # An odd count above 2**53 has no float; it stays exact as an integer of either kind.
    odd = traffic('odd-int', 2 ** 53 + 1)
    assert re.findall(rb' size (\d+)', odd) == [b'2251799813685249'] * 8
    assert traffic('odd-numpy', np.uint64(2 ** 53 + 1)) == odd
    payload = scenario(tmp_path, np.int64(8)).to_runner_spec()['collective']['tensor_bytes']
    assert type(payload) is int and payload == 8
    assert scenario(tmp_path, 8.5).to_runner_spec()['collective']['tensor_bytes'] == 8.5
    payload = scenario(tmp_path, np.float32(8.5)).to_runner_spec()['collective']['tensor_bytes']
    assert type(payload) is float and payload == 8.5


@pytest.mark.parametrize('numpy_scalar', [False, True])
def test_direct_calls_reject_negative_scalar_before_writing_traffic(tmp_path, numpy_scalar):
    payload = pytest.importorskip('numpy').int64(-1) if numpy_scalar else -1
    spec = CollectiveSpec('alltoall', ('EP',), ('EP',), True, alltoall_model='nccl_pairwise',
                          participant_ranks=(3, 2, 1, 0))
    job = dict(nodes=4, servers=2, gpus_per_server=2, tp=1, cp=1, dp=1, ep=4, tensor_bytes=payload, seed=0)
    with pytest.raises(ValueError, match='tensor_bytes must be >= 0'):
        generate_tm_from_spec(tmp_path, spec=spec, **job)
    with pytest.raises(ValueError, match='tensor_bytes must be >= 0'):
        run_htsim(tmp_path, collective_spec=spec, **job, **RAIL_RUN)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('payload', [math.inf, math.nan, -0.5, True, None, Decimal('8.5'), Fraction(17, 2),
                                     Fraction(-1, 10 ** 400), IndexOnly(), ShiftedInt(2048), ArrayLike(2048)])
def test_scalar_byte_count_is_a_finite_int_or_float(tmp_path, payload):
    with pytest.raises(ValueError, match='tensor_bytes must be'):
        generate_tm_from_spec(tmp_path, spec=REVERSED_EP4, **EP4_JOB, tensor_bytes=payload)
    with pytest.raises(ValueError, match='tensor_bytes must be'):
        scenario(tmp_path, payload)
    assert not list(tmp_path.iterdir())


def test_numpy_byte_count_is_dimensionless_and_exact_as_a_python_float(tmp_path):
    np = pytest.importorskip('numpy')
    refused = [np.timedelta64(2048, 'ns'), np.timedelta64(2048000, 'ps'), np.timedelta64(2, 'us'), np.bool_(True),
               np.array([8]), np.float32(-0.5)]
    if np.finfo(np.longdouble).nmant > 52:
        # No Python float holds these: an odd count above 2**53, a negative below the smallest float, a longer
        # fraction, a value above the largest float.
        refused += [np.longdouble(2 ** 53) + 1, np.longdouble('-1e-400'), np.longdouble('0.1'),
                    np.longdouble('1e4000')]
    refused.append(numpy_subclass()(2048))
    for payload in refused:
        with pytest.raises(ValueError, match='tensor_bytes must be'):
            generate_tm_from_spec(tmp_path, spec=REVERSED_EP4, **EP4_JOB, tensor_bytes=payload)
        with pytest.raises(ValueError, match='tensor_bytes must be'):
            scenario(tmp_path, payload)
    assert not list(tmp_path.iterdir())


@needs_binary
@pytest.mark.parametrize('count,mtu,narrow', [(16_777_216, 4096, 'float32'), (2048, 512, 'float16')])
def test_equal_byte_counts_price_alike_in_every_scalar_type(tmp_path, count, mtu, narrow):
    np = pytest.importorskip('numpy')

    def run(label, payload):
        result = run_htsim(tmp_path / label, collective_spec=REVERSED_EP4, **EP4_JOB, tensor_bytes=payload,
                           **{**RAIL_RUN, 'mtu': mtu})
        assert result.finished_flows == result.expected_flows == 8
        return (tmp_path / label / 'tm.cm').read_bytes(), result.makespan_us, result.metrics

    exact = run('int', count)
    assert re.findall(rb' size (\d+)', exact[0]) == [b'%d' % (count // 4)] * 8
    assert math.isfinite(exact[2]['effective_GBps'])
    assert run('float', float(count)) == run('narrow', getattr(np, narrow)(count)) == exact
    assert run('extended', np.longdouble(count)) == exact


@needs_binary
@pytest.mark.parametrize('ranks', [['3', '2', '1', '0'], [3, 2, 1, 0]])
def test_dictionary_ranks_keep_one_order_through_nvlink_pricing(tmp_path, ranks):
    matrix = uniform(4, 0)
    matrix[0][1] = 65536
    sc = scenario(tmp_path, matrix, ranks=ranks)
    assert sc.collective.participant_ranks == (3, 2, 1, 0)
    assert sc.to_runner_spec()['collective']['participant_ranks'] == [3, 2, 1, 0]
    result = predict_collective_time(sc, repo_root=REPO)
    assert result['predicted_time_ms'] == 0.0006820444444444445
    assert result['breakdown']['network_ms'] == 0


@pytest.mark.parametrize('ranks,error', [(['3', 3, 1, 0], 'duplicates'), ([], 'must not be empty')])
def test_dictionary_rank_override_must_be_nonempty_and_distinct(tmp_path, ranks, error):
    with pytest.raises(ValueError, match=error):
        scenario(tmp_path, uniform(4, 0), ranks=ranks).validate()


@pytest.mark.parametrize('ranks', [[3.9, 2, 1, 0], [-0.5, 1, 2, 3], [True, 0, 2, 3],
                                   [1.0, 0, 2, 3], ['1.0', 0, 2, 3], ['0_1', 0, 2, 3], [b'1', 0, 2, 3],
                                   [IndexOnly(), 0, 2, 3], [ShiftedInt(2), 2, 1, 0], [ArrayLike(3), 0, 1, 2]])
def test_dictionary_ranks_require_exact_integers(tmp_path, ranks):
    matrix = uniform(4, 0)
    matrix[0][1] = 65536
    with pytest.raises(ValueError, match='participant_ranks requires integer IDs'):
        scenario(tmp_path, matrix, ranks=ranks)


@pytest.mark.parametrize('ranks', ['3210', b'\x03\x00\x01\x02', {'0': 3, '1': 0, '2': 1, '3': 2}, {3, 0, 1, 2}, range(4)])
def test_rank_collection_must_be_a_list_or_tuple(tmp_path, ranks):
    with pytest.raises(ValueError, match='participant_ranks must be a list of rank IDs'):
        scenario(tmp_path, uniform(4, 0), ranks=ranks)


@pytest.mark.parametrize('ranks', [{}, set(), b'', '', range(0), False, 0, None])
def test_direct_calls_check_an_empty_rank_container(tmp_path, ranks):
    matrix = uniform(4, 0)
    matrix[0][2] = 65536
    job = dict(EP4_JOB, tensor_bytes=matrix)
    with pytest.raises(ValueError, match='participant_ranks must be a list of rank IDs'):
        generate_tm_from_spec(tmp_path, spec=replace(REVERSED_EP4, participant_ranks=ranks), **job)
    with pytest.raises(ValueError, match='participant_ranks must be a list of rank IDs'):
        run_htsim(tmp_path, collective_spec=replace(REVERSED_EP4, participant_ranks=ranks), **job, **RAIL_RUN)
    assert not list(tmp_path.iterdir())
    for absent in ((), []):
        tm, _ = generate_tm_from_spec(tmp_path, spec=replace(REVERSED_EP4, participant_ranks=absent), **job)
        assert re.findall(rb'(\d+)->(\d+) .* size (\d+)', tm.read_bytes()) == [(b'0', b'2', b'65536')]


def top_level_ranks(spec):
    spec['participant_ranks'] = spec['collective'].pop('participant_ranks')


def generated_rail_ocs(spec):
    spec['topology'].update(type='rail_ocs', servers_per_tor=2,
                            rail_ocs={'generate': True, 'schedule': {'pairs': [[0, 1]]}})


def runner_with_spec_ranks(tmp_path, ranks, *cli, payload=None, edit=None):
    matrix = uniform(4, 0)
    matrix[0][1] = 65536
    spec = scenario(tmp_path, payload or matrix, ranks=[3, 0, 1, 2]).to_runner_spec()
    spec['collective']['participant_ranks'] = ranks
    if edit:
        edit(spec)
    (tmp_path / 'scenario.json').write_text(json.dumps(spec))
    return subprocess.run([sys.executable, str(REPO / 'htsim_runner.py'), '--spec', str(tmp_path / 'scenario.json'),
                           '--out-dir', str(tmp_path / 'runner'), *cli], capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize('ranks', [['3,0', 1, 2], ['3', '', '0', 1, 2], {'0': 3, '1': 0, '2': 1, '3': 2}])
def test_runner_spec_keeps_rank_array_elements_apart(tmp_path, ranks):
    result = runner_with_spec_ranks(tmp_path, ranks)
    assert result.returncode == 2 and 'Error: collective.participant_ranks' in result.stderr
    assert not (tmp_path / 'runner').exists()


@pytest.mark.parametrize('ranks', ['3,0 1,2', '', ' '])
@pytest.mark.parametrize('edit', [None, top_level_ranks])
def test_runner_spec_ranks_are_an_array_never_text(tmp_path, ranks, edit):
    result = runner_with_spec_ranks(tmp_path, ranks, edit=edit)
    assert result.returncode == 2 and 'participant_ranks must be a list of rank IDs' in result.stderr
    assert not (tmp_path / 'runner').exists()


@pytest.mark.parametrize('ranks,cli,payload', [([3, 4, 1, 2], (), None), ([3], (), 2048),
                                               (None, ('--participant-ranks', '3,4,1,2'), None),
                                               (None, ('--participant-ranks', '3'), 2048)])
def test_runner_checks_rank_range_and_count_before_it_generates_a_topology(tmp_path, ranks, cli, payload):
    out = tmp_path / 'runner'
    out.mkdir()
    generated = [out / 'rail_ocs.schedule', out / 'rail_ocs.topo']
    for path in generated:
        path.write_text('earlier run\n')
    result = runner_with_spec_ranks(tmp_path, ranks, *cli, payload=payload, edit=generated_rail_ocs)
    assert result.returncode == 2 and 'Error: collective.participant_ranks must' in result.stderr
    assert sorted(out.iterdir()) == generated and all(path.read_text() == 'earlier run\n' for path in generated)


@needs_binary
@pytest.mark.parametrize('text', ['', ' ', ','])
def test_an_empty_rank_option_selects_the_domain_group_over_the_spec(tmp_path, text):
    result = runner_with_spec_ranks(tmp_path, [3, 0, 1, 2], '--participant-ranks', text)
    assert result.returncode == 0
    report = json.loads(result.stdout[result.stdout.index('{'):])
    # Ranks 0 and 1 of the domain's own group share a server, so the one pair needs no network flow.
    assert (report['participant_ranks'], report['finished_flows'], report['makespan_us']) == ([], 0, 0.0)


@needs_binary
@pytest.mark.parametrize('ranks,cli', [([3, 0, 1, 2], ()), (None, ('--participant-ranks', '3,0 1,2'))])
def test_runner_reads_a_rank_array_and_rank_text_alike(tmp_path, ranks, cli):
    result = runner_with_spec_ranks(tmp_path, ranks, *cli)
    assert result.returncode == 0
    report = json.loads(result.stdout[result.stdout.index('{'):])
    assert report['participant_ranks'] == [3, 0, 1, 2]
    assert (report['finished_flows'], report['makespan_us']) == (1, 7.6416)


def test_numpy_integer_rank_is_exact_and_boolean_rank_is_rejected(tmp_path):
    np = pytest.importorskip('numpy')
    ranks = scenario(tmp_path, uniform(4, 0), ranks=[np.int64(3), 2, 1, 0]).collective.participant_ranks
    assert ranks == (3, 2, 1, 0) and type(ranks[0]) is int
    assert scenario(tmp_path, uniform(4, 0), ranks=[np.array(3), 2, 1, 0]).collective.participant_ranks == ranks
    for item in (np.bool_(True), np.array(True), np.timedelta64(1, 'ns'), np.float64(1.0), numpy_subclass()(3)):
        with pytest.raises(ValueError, match='participant_ranks requires integer IDs'):
            scenario(tmp_path, uniform(4, 0), ranks=[item, 0, 2, 3])


def test_direct_matrix_requires_distinct_ranks_and_preserves_their_order(tmp_path):
    matrix = uniform(4, 0)
    matrix[0][2] = 65536
    spec = CollectiveSpec('alltoall', ('EP',), ('EP',), True, alltoall_model='nccl_pairwise',
                          participant_ranks=(0, 0, 2, 2))
    kwargs = dict(nodes=4, servers=2, gpus_per_server=2, tp=1, cp=1, dp=1, ep=4, tensor_bytes=matrix, seed=0)
    with pytest.raises(ValueError, match='participant_ranks must not contain duplicates'):
        generate_tm_from_spec(tmp_path, spec=spec, **kwargs)
    tm, _ = generate_tm_from_spec(tmp_path, spec=replace(spec, participant_ranks=(3, 2, 1, 0)), **kwargs)
    assert tm.read_text().splitlines() == ['Nodes 4', 'Connections 1', 'Triggers 0', '3->1 id 1 start 0 size 65536']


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
@pytest.mark.parametrize('scalar', [0, 5, 8, 32767, 32768])
def test_uniform_network_flows_and_time_are_exact_combined_time_requires_matching_local_bytes(tmp_path, scalar):
    """Within native range on balanced placements, matching effective peer bytes gives identical network
    flows and time. Combined times agree to floating-point precision when local traffic also matches.
    Scalars 5 and 8 both send 2 bytes per peer here, but only 8 matches the matrix's local traffic.
    """
    pair_bytes = max(1, (scalar + 3) // 4)
    old = price(tmp_path / 'scalar', scalar, intra_server_combine_rule='sum')
    new = price(tmp_path / 'matrix', uniform(4, pair_bytes), intra_server_combine_rule='sum')
    assert (tmp_path / 'matrix/tm.cm').read_bytes() == (tmp_path / 'scalar/tm.cm').read_bytes()
    assert new['breakdown']['network_ms'] == old['breakdown']['network_ms'] > 0
    if scalar == 4 * pair_bytes:
        assert new['predicted_time_ms'] == pytest.approx(old['predicted_time_ms'], rel=1e-14, abs=0)


@needs_binary
def test_matching_local_bytes_can_round_differently_in_a_sum(tmp_path):
    def predict(label, payload):
        sc = scenario(tmp_path / label, payload, n=24, gpus=8, intra_server_combine_rule='sum')
        intra = replace(sc.intra_server, nvlink_one_way_bw_GBps=1e-5, nvlink_efficiency=1.0)
        return predict_collective_time(replace(sc, intra_server=intra), repo_root=REPO)

    old, new = predict('scalar', 216), predict('matrix', uniform(24, 9))
    assert (tmp_path / 'matrix/tm.cm').read_bytes() == (tmp_path / 'scalar/tm.cm').read_bytes()
    assert new['breakdown']['network_ms'] == old['breakdown']['network_ms'] > 0
    assert new['assumptions']['estimated_bytes_per_rank'] == 63
    assert new['predicted_time_ms'] == pytest.approx(old['predicted_time_ms'], rel=1e-14, abs=0)


@needs_binary
def test_repeated_domain_dimension_preserves_scalar_breakdown_and_four_rank_matrix(tmp_path):
    repeated = dict(domain_dims=['EP', 'EP'], intra_server_combine_rule='sum')
    scalar = price(tmp_path / 'scalar', 8, **repeated)
    assert scalar['breakdown'] == {'network_ms': 0.0117018, 'raw_network_ms': 0.0117018,
                                   'intra_server_ms': 0.0005000055555555556,
                                   'combined_ms': 0.012201805555555556, 'combine_rule': 'sum'}
    matrix = UserList(UserList(row) for row in uniform(4, 2))
    a = price(tmp_path / 'duplicate', matrix, **repeated)
    b = price(tmp_path / 'single', matrix, intra_server_combine_rule='sum')
    assert a['breakdown'] == b['breakdown']
    assert (tmp_path / 'duplicate/tm.cm').read_bytes() == (tmp_path / 'single/tm.cm').read_bytes()


@needs_binary
def test_repeated_placement_uses_the_same_ranks_for_network_and_local_traffic(tmp_path):
    def breakdown(label, payload, order):
        return price(tmp_path / label, payload, placement_order=order, intra_server_combine_rule='sum')['breakdown']

    matrix = uniform(4, 0)
    matrix[0][1] = 65536
    local = breakdown('matrix', matrix, ['EP'])
    assert breakdown('matrix-repeated', matrix, ['EP', 'EP']) == local
    assert local['network_ms'] == 0
    assert local['combined_ms'] == local['intra_server_ms'] == pytest.approx(0.0006820444444444445)

    # D167 replaces 8012f9c's 0.012201801388888888 ms: its local ranks (0, 4, 8, 12) exceeded the pod.
    scalar = breakdown('scalar', 8, ['EP'])
    assert breakdown('scalar-repeated', 8, ['EP', 'EP']) == scalar
    assert scalar['combined_ms'] == 0.012201805555555556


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
    sc = scenario(tmp_path, matrix, domain_dims=['EP', 'TP', 'EP'], placement_order=['TP', 'EP'])
    assert sc.collective.domain_dims == ('EP', 'TP')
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

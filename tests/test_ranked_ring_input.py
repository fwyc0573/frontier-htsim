"""Per-participant ring shards: logical edges, causal dependencies and native completion."""
from collections import Counter
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

import htsim_runner as runner
from collective_sim_core import Scenario, predict_collective_time
from collective_sim_core import allgather_plan, predictor
from collective_sim_core.intra_server_model import estimate_intra_server_ms
from collective_sim_core.ranked_ring_plan import ranked_ring_plan
from collective_sim_core.schema import (
    ClusterConfig, CollectiveConfig, MAX_FLOW_BYTES, ParallelismConfig, normalize_rank_tensor_bytes,
)
from test_all_to_allv import EP4_JOB, RAIL_RUN
from test_ring_chain_input import read_matrix


native = pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='htsim_ndp binary not built')


def completed_stub(**kwargs):
    return {'finished_flows': 1, 'expected_flows': 1, 'makespan_us': 1.0}


KINDS = ('allgather', 'reducescatter')
LL128 = {'LL': (0, 0), 'LL128': (1, 10), 'Simple': (0, 0)}


def collective(kind='allgather', **fields):
    return dict(kind=kind, domain_dims=['EP'], placement_order=['EP'], nchannels=2, **fields)


def scenario(out, fields, *, servers=2, gpus=2, parallelism=None, **sections):
    return Scenario.from_dict(dict(cluster=dict(servers=servers, gpus_per_server=gpus),
        parallelism=parallelism or dict(ep=servers * gpus), collective=fields,
        runner=dict(out_dir=str(out), stop_on_finished=True), intra_server=dict(model='nvlink_analytic'), **sections))


def ring_spec(kind='allgather', **fields):
    return runner.CollectiveSpec(kind, ('EP',), ('EP',), True, allgather_model='nccl_ring',
                                 reducescatter_model='nccl_ring', **fields)


def test_payload_selection_and_replace(tmp_path):
    assert CollectiveConfig().tensor_bytes == 1 << 20
    ranks = [9, 0, 8, 1]
    sc = scenario(tmp_path, collective(rank_tensor_bytes=ranks))
    ranks[0] = 42
    c = sc.collective
    assert c.rank_tensor_bytes == ((9,), (0,), (8,), (1,)) and c.tensor_bytes is None
    assert replace(c) == c
    assert replace(c, rank_tensor_bytes=None, tensor_bytes=8).tensor_bytes == 8
    with pytest.raises(ValueError, match='mutually exclusive'):
        replace(c, tensor_bytes=0)
    exported = json.loads(json.dumps(sc.to_runner_spec()))['collective']
    assert exported['rank_tensor_bytes'] == [[9], [0], [8], [1]] and 'tensor_bytes' not in exported


@pytest.mark.parametrize('extra', [{'tensor_bytes': 0}, {'tensor_bytes': [1]}, {'plan': {}}])
def test_conflicting_payloads_do_not_reach_a_plan_or_ring(tmp_path, extra, capsys):
    ranks = [1, 2, 0, 4]
    with pytest.raises(ValueError, match='mutually exclusive'):
        scenario(tmp_path, collective(rank_tensor_bytes=ranks, **extra))
    spec = scenario(tmp_path, collective(rank_tensor_bytes=ranks)).to_runner_spec()
    spec['collective'].update(extra)
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(spec))
    assert runner.main(['--spec', str(path)]) == 2
    assert 'mutually exclusive' in capsys.readouterr().err
    ring = ring_spec(plan=extra.get('plan'))
    payload = dict(rank_tensor_bytes=ranks, **{k: v for k, v in extra.items() if k == 'tensor_bytes'})
    with pytest.raises(ValueError, match='mutually exclusive'):
        runner.generate_tm_from_spec(tmp_path, spec=ring, **EP4_JOB, **payload)
    with pytest.raises(ValueError, match='mutually exclusive'):
        runner.run_htsim(tmp_path, collective_spec=ring, **EP4_JOB, **RAIL_RUN, **payload)
    assert not (tmp_path / 'tm.cm').exists()


@pytest.mark.parametrize('ranks', [[], [0]*3, [0]*5, [[], [], [], []], [[1, 2], [3]], [[[1]]]*4, [1, [2], 3, 4], [-1]*4, [True]*4, ['1']*4, [1.0]*4,
                                   [MAX_FLOW_BYTES + 1]*4, [None]*4, '1234', 1, {'x': 1}])
def test_invalid_rank_payload(tmp_path, ranks):
    with pytest.raises(ValueError, match='rank_tensor_bytes'):
        scenario(tmp_path, collective(rank_tensor_bytes=ranks))
    with pytest.raises(ValueError, match='rank_tensor_bytes'):
        runner.generate_tm_from_spec(tmp_path, spec=ring_spec(), rank_tensor_bytes=ranks, **EP4_JOB)
    assert not (tmp_path / 'tm.cm').exists()


def test_numpy_rank_bytes_normalize_before_export(tmp_path):
    np = pytest.importorskip('numpy')
    sc = scenario(tmp_path, collective(rank_tensor_bytes=[np.uint64(MAX_FLOW_BYTES), np.int64(7), np.int8(0), 1]))
    sizes = sc.collective.rank_tensor_bytes
    assert sizes == ((MAX_FLOW_BYTES,), (7,), (0,), (1,)) and all(type(row[0]) is int for row in sizes)
    assert json.loads(json.dumps(sc.to_runner_spec()))['collective']['rank_tensor_bytes'] == [list(r) for r in sizes]


@pytest.mark.parametrize('text,error', [('bad-json', 'expected a JSON array'), ('[true,1]', 'exact non-negative integers')])
def test_invalid_cli_rank_bytes(text, error, capsys):
    with pytest.raises(SystemExit) as exc:
        runner.main(['--rank-tensor-bytes', text])
    stderr = capsys.readouterr().err
    assert exc.value.code == 2 and f'argument --rank-tensor-bytes: ' in stderr and error in stderr


@pytest.mark.parametrize('field,value', [('rank_tensor_bytes', [9, 0, 2, 8]), ('tensor_bytes', 9)])
def test_binding_serializes_selected_operand(tmp_path, field, value):
    spec = scenario(tmp_path, collective(**{field: value})).to_runner_spec()
    args = runner._runner_parser().parse_args([])
    runner._merge_spec_into_args(args, spec)
    runner._normalize_runner_binding(args, spec, cli_nchannels=None)
    assert json.loads(json.dumps(getattr(args, field))) == spec['collective'][field]
    assert getattr(args, 'tensor_bytes' if field == 'rank_tensor_bytes' else 'rank_tensor_bytes') is None


@pytest.mark.parametrize('fields', [dict(kind='allreduce'), dict(kind='plan'), dict(allgather_model='ring_steps'),
                                    dict(kind='reducescatter', reducescatter_model='hierarchical'),
                                    dict(nchannels=0), dict(nchannels=True), dict(nchannels=1.5)])
def test_invalid_schedule_even_for_zero_bytes(tmp_path, fields, capsys):
    c = collective(rank_tensor_bytes=[0]*4)
    spec = scenario(tmp_path, c).to_runner_spec()
    with pytest.raises(ValueError, match='nccl_ring|nchannels'):
        scenario(tmp_path, c | fields)
    spec['collective'].update({('type' if k == 'kind' else k): v for k, v in fields.items()})
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(spec))
    assert runner.main(['--spec', str(path)]) == 2
    assert 'Error:' in capsys.readouterr().err and not (tmp_path / 'tm.cm').exists()


@pytest.mark.parametrize('kind', KINDS)
def test_zero_bypasses_only_execution(tmp_path, kind, monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail('an empty ring must not launch or build')

    import collective_sim_core.predictor as predictor
    monkeypatch.setattr(predictor, 'run_htsim_runner', unexpected)
    monkeypatch.setattr(runner, '_run_with_heartbeat', unexpected)
    monkeypatch.setattr(runner, '_build_htsim_if_needed', unexpected)
    sc = scenario(tmp_path, collective(kind, rank_tensor_bytes=[0]*4), servers=1, gpus=4)
    result = predict_collective_time(sc)
    assert result['predicted_time_ms'] == result['raw_runner_payload']['expected_flows'] == 0
    with pytest.raises(ValueError, match='nodes mismatch'):
        predict_collective_time(replace(sc, cluster=replace(sc.cluster, servers=2)))
    with pytest.raises(ValueError, match='network.mtu'):
        predict_collective_time(replace(sc, network=replace(sc.network, mtu=0)))
    with pytest.raises(ValueError, match='tor_down'):
        predict_collective_time(replace(sc, topology=replace(sc.topology, kind='fattree', tor_down=16)))
    with pytest.raises(ValueError, match='end_us'):
        predict_collective_time(replace(sc, runner=replace(sc.runner, end_us=-1)))
    with pytest.raises(ValueError, match='ring_tuning_record'):
        runner.generate_tm_from_spec(tmp_path, spec=ring_spec(kind, ring_tuning_record={}),
                                     rank_tensor_bytes=[0]*4, **EP4_JOB)
    path = tmp_path / 'spec.json'
    spec = sc.to_runner_spec()
    spec['collective'].update(tensor_bytes=None, plan=None)
    path.write_text(json.dumps(spec))
    args = ['--spec', str(path), '--no-build']
    assert runner.main(args) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload['finished_flows'] == payload['expected_flows'] == payload['tm_total_bytes'] == 0
    assert payload['makespan_s'] == 0.0 and payload['rank_tensor_bytes'] == [[0]]*4
    assert 'tensor_bytes' not in payload and read_matrix(tmp_path / 'tm.cm') == ([], {})
    for flag, value in [('--tensor-bytes', '0'), ('--nchannels', '0'), ('--mtu', '-1')]:
        assert runner.main(args + [flag, value]) == 2
    assert runner.main(args + ['--rank-tensor-bytes', '[0,0,0,0]']) == 2
    spec['collective']['tensor_bytes'] = 8
    path.write_text(json.dumps(spec))
    assert runner.main(args) == 2


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('servers,gpus', [(1, 4), (2, 2)])
@native
@pytest.mark.parametrize('record', [None, LL128])
def test_uniform_replays_scalar_matrix_and_native_timing(tmp_path, kind, servers, gpus, record):
    results = []
    for name, operand in [('tensor_bytes', 8264), ('rank_tensor_bytes', [[8264]]*4)]:
        out = tmp_path / name
        sc = scenario(out, collective(kind, **{name: operand}), servers=servers, gpus=gpus,
                      ring_tuning_record=record)
        result = predict_collective_time(sc)
        raw = result['raw_runner_payload']
        assert raw['expected_flows'] == raw['finished_flows'] > 0 and raw['makespan_us'] > 0
        assert raw[name] == operand
        results.append(((out / 'tm.cm').read_bytes(), raw['makespan_us'], raw['sender_drain_us'], raw['metrics'],
                        result['predicted_time_ms']))
    assert results[0] == results[1]


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('nch', [1, 2])
@pytest.mark.parametrize('rail', ['sender_gpu', 'receiver_gpu'])
def test_rotated_edges_follow_physical_shard_owners(tmp_path, kind, nch, rail):
    ranks, sizes = (3, 2, 0, 1), (9, 4, 0, 1)
    spec = ring_spec(kind, participant_ranks=ranks, nchannels=nch, nvlink_hop=(0.5, 100))
    path, count = runner.generate_tm_from_spec(tmp_path, spec=spec, **EP4_JOB,
        rank_tensor_bytes=sizes, rail_selection=rail)
    flows, _ = read_matrix(path)
    actual = Counter()
    for f in flows:
        assert f['size'] > 0
        actual[f['src'], f['dst']] += f['size']
    expected = Counter()
    for c, ring in enumerate([(0, 1, 2, 3), (1, 0, 3, 2)][:nch]):
        shards = {r: b // nch + (c < b % nch) for r, b in zip(ranks, sizes)}
        for src, dst in zip(ring, ring[1:] + ring[:1]):
            omitted = dst if kind == 'allgather' else src
            nic = src // 2 * 2 + dst % 2 if rail == 'receiver_gpu' and src//2 != dst//2 else src
            expected[nic, dst] += sum(shards.values()) - shards[omitted]
    assert actual == expected and sum(actual.values()) == 3 * sum(sizes)
    assert count == (3 if nch == 1 else 5) * 3


@pytest.mark.parametrize('kind', KINDS)
def test_size_bins_frame_small_and_large_roots(tmp_path, kind):
    # Small roots favor LL for latency; the large root favors Simple for bandwidth.
    record = {'LL': (1, 1), 'LL128': (0, 0), 'Simple': (10, 100)}
    spec = ring_spec(kind, ring_tuning_record=record, nchannels=4, nvlink_hop=(0.5, 100))
    sizes = [4, 0, 8, 2 << 20]
    path, _ = runner.generate_tm_from_spec(tmp_path, spec=spec, rank_tensor_bytes=sizes, **EP4_JOB)
    flows, _ = read_matrix(path)
    # Both 4 and 8 logical bytes occupy one full 16-byte LL wire line.
    assert sum(f['size'] for f in flows) == 3 * (16 + 16 + (2 << 20))


@pytest.mark.parametrize('kind', KINDS)
def test_root_pipeline_acks_and_arrivals(tmp_path, kind):
    cap = 512 << 10
    sizes = [cap*2 + 1, 0, 0, 0]
    ring = ring_spec(kind, nvlink_hop=(0.5, 100))
    flows, triggers = runner._collective_flows(spec=ring, rank_tensor_bytes=sizes, **EP4_JOB)
    path = (0, 1, 2, 3) if kind == 'allgather' else (1, 2, 3, 0)
    assert len(flows) == 9 and len(triggers) == 8
    for s, size in enumerate((cap, cap, 1)):
        for h, (src, dst) in enumerate(zip(path, path[1:])):
            i = s*3 + h
            f = flows[i]
            assert (f.src, f.dst, f.size) == (src, dst, size)
            assert (f.start == 0) == (i == 0)
            if s:
                assert flows[i-3].send_done_trigger == f.trigger
            if h:
                assert flows[i-1].recv_done_trigger == f.trigger
            if h and s:
                assert triggers[f.trigger-1] == runner.TriggerDef(f.trigger, 'barrier', 2)


def test_overflow_checked_before_expanding_slices(tmp_path):
    spec = ring_spec(ring_tuning_record={'LL': (1, 10), 'LL128': (0, 0), 'Simple': (0, 0)})
    with pytest.raises(ValueError, match='framed wire bytes'):
        runner.generate_tm_from_spec(tmp_path, spec=spec, rank_tensor_bytes=[MAX_FLOW_BYTES, 1, 0, 0], **EP4_JOB)
    with pytest.raises(ValueError, match='packet-rounded limit'):
        runner._prepare_ndp_matrix(4096, spec=ring_spec(), rank_tensor_bytes=[MAX_FLOW_BYTES, 1, 0, 0], **EP4_JOB)
    assert not (tmp_path / 'tm.cm').exists()


@pytest.mark.parametrize('rows', [[[0]] * 4, [[1], [2], [0], [4]]])
def test_direct_ring_requires_integer_job_counts(tmp_path, rows):
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='tp must be a positive integer'):
        runner.run_htsim(out, collective_spec=ring_spec(), rank_tensor_bytes=rows,
                         **(EP4_JOB | {'tp': True}), **RAIL_RUN)
    assert not out.exists()


@pytest.mark.parametrize('op', KINDS)
def test_tensor_columns_frame_and_start_independently(op):
    record = dict(LL=(1, 10), LL128=(0, 0), Simple=(0, 0))
    spec = ring_spec(op, nchannels=1, ring_tuning_record=record)
    flows, _ = runner._collective_flows(spec=spec, rank_tensor_bytes=[[1, 7], [0, 0], [0, 0], [0, 0]], **EP4_JOB)
    assert [f.size for f in flows] == [16]*6  # two LL lines per hop, not one line for 8 B
    assert sum(f.start == 0 for f in flows) == 2


@pytest.mark.parametrize('text', ['[0,0,0,0]', '[[0,0],[0,0],[0,0],[0,0]]'])
def test_cli_shorthand_and_rectangular_zero(tmp_path, text, monkeypatch, capsys):
    monkeypatch.setattr(runner, '_build_htsim_if_needed', lambda *_: pytest.fail('empty workload built'))
    args = ['--collective-type', 'allgather', '--allgather-model', 'nccl_ring', '--domain-dims', 'EP',
            '--topology', 'rail', '--spines', '1', '--servers-per-tor', '2', '--nodes', '4', '--tp', '1',
            '--gpus-per-server', '2', '--ep', '4', '--out-dir', str(tmp_path), '--rank-tensor-bytes', text]
    assert runner.main(args + ['--no-build']) == 0
    raw = json.loads(capsys.readouterr().out)
    assert raw['rank_tensor_bytes'] == [list(row) for row in normalize_rank_tensor_bytes(json.loads(text))]
    assert raw['expected_flows'] == 0 and raw['makespan_us'] == 0
    assert runner.main(args + ['--tensor-bytes', '0']) == 2
    assert 'mutually exclusive' in capsys.readouterr().err


@pytest.mark.parametrize('size,nch', [(32 << 20, 1), (64 << 20, 1), ((64 << 20) + 1, 1), (256 << 20, 4)])
def test_large_root_has_64_slices_per_channel(size, nch):
    flows, _ = runner._prepare_ndp_matrix(4096, spec=ring_spec(nchannels=nch), rank_tensor_bytes=[size, 0, 0, 0],
                                          **EP4_JOB)
    chunk = (size // nch + 63) // 64
    assert len(flows) == nch * 64 * 3
    for c in range(nch):
        first_hops = flows[c*64*3:(c+1)*64*3:3]
        assert [f.size for f in first_hops] == [chunk]*63 + [size // nch - 63*chunk]
    assert sum(f.size for f in flows) == size * 3


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('nvlink_hop', [None, (0.5, 100)])
@pytest.mark.parametrize('exclude', [True, False])
def test_one_server_ranked_hops(tmp_path, kind, nvlink_hop, exclude):
    sizes = [8 << 20, 1, 0, 0]
    spec = replace(ring_spec(kind, nchannels=2, nvlink_hop=nvlink_hop), exclude_intra_server=exclude)
    path, count = runner.generate_tm_from_spec(tmp_path, spec=spec, rank_tensor_bytes=sizes,
                                               **(EP4_JOB | dict(servers=1, gpus_per_server=4)))
    flows, _ = read_matrix(path)
    assert all(not any(k.startswith('intra_server_') for k in f) for f in flows)
    if exclude:
        # Three active root/channel stripes; each keeps its three directed hops, not its payload slices.
        assert count == len(flows) == 3 * 3
        assert {f['size'] for f in flows} == {1}
    else:
        assert sum(f['size'] for f in flows) == 3 * sum(sizes)


@pytest.mark.parametrize('kind', KINDS)
def test_local_nvlink_uses_busiest_ring_edge(tmp_path, kind, monkeypatch):
    monkeypatch.setattr(predictor, 'run_htsim_runner', completed_stub)
    sizes = [10000, 0, 1, 1000000]
    sc = scenario(tmp_path, collective(kind, rank_tensor_bytes=sizes), servers=1, gpus=4)
    result = predict_collective_time(sc)
    assert result['assumptions']['estimated_bytes_per_rank'] == sum(sizes) - min(sizes)
    assert result['assumptions']['estimated_steps'] == 3
    assert result['predicted_time_ms'] == result['breakdown']['intra_server_ms'] > 0
    assert result['breakdown']['network_ms'] == 0


@pytest.mark.parametrize('kind', KINDS)
@native
@pytest.mark.parametrize('domain,n', [('DP', 4), ('EP', 16), ('EP', 32)])
def test_native_skewed_rails_and_expert_rings(tmp_path, kind, domain, n):
    dp_rails = domain == 'DP'
    # DP spans four servers on each of eight rails. EP uses the H200 profile's 16-channel record.
    shards = [(8 << 20) + 1, 0, 4096, 8191] if dp_rails else [0, 8264] + [8] * (n - 2)
    fields = dict(kind=kind, rank_tensor_bytes=shards, domain_dims=[domain],
                  placement_order=['TP', 'DP'] if dp_rails else ['EP'], nchannels=8 if dp_rails else 16)
    sc = scenario(tmp_path, fields, servers=4 if dp_rails else n//8, gpus=8,
                  parallelism=dict(tp=8, dp=4) if dp_rails else dict(ep=n), scenario_profile='h200_rail')
    raw = predict_collective_time(sc)['raw_runner_payload']
    assert raw['metrics']['effective_GBps'] == sum(shards)/n / raw['makespan_s']/1e9
    assert raw['expected_flows'] == raw['finished_flows'] > 0 and raw['makespan_us'] > 0
    assert raw['rank_tensor_bytes'] == [[s] for s in shards] and 'tensor_bytes' not in raw
    flows, _ = read_matrix(tmp_path / 'tm.cm')
    if dp_rails:
        assert {f['src'] % 8 for f in flows if 'start' in f} == set(range(8))
        assert raw['tm_total_bytes'] == 8 * 3 * sum(shards)
    else:
        # LL frames each active small shard once per hop (two zero-free size bins).
        assert sc.ring_tuning_record is not None
        assert sum(f['size'] for f in flows) == (n - 1) * 2 * sum(shards)
        assert len(flows) == (n - 1) ** 2


@pytest.mark.parametrize('widths', [(8192, 32, 32), (4096, 32, 32, 128)])
def test_dispatch_column_identity(tmp_path, widths):
    rows = [[t * w for w in widths] for t in (8, 1, 1, 1)]
    sc = scenario(tmp_path, collective(rank_tensor_bytes=rows))
    assert sc.to_runner_spec()['collective']['rank_tensor_bytes'] == rows
    assert runner._parse_rank_tensor_bytes(json.dumps(rows)) == tuple(map(tuple, rows))
    plan = ranked_ring_plan('allgather', rows, 4, 2, LL128, True)
    assert plan.mode == 'ranked' and len(plan.stages) == len(widths)
    for col, stage in enumerate(plan.stages):
        assert stage.kernel == 'AllGatherV'
        assert [(t.rank, t.column, sum(t.stripes)) for t in stage.transfers] == [
            (r, col, row[col]) for r, row in enumerate(rows)]
    rows[0][1] -= 1
    rows[0][2] += 1
    assert ranked_ring_plan('allgather', rows, 4, 2, LL128, True) != plan


@pytest.mark.parametrize('op', KINDS)
def test_ep32_kernel_receipt(op, monkeypatch):
    monkeypatch.setattr(allgather_plan, 'plan_allgather', lambda *_: pytest.fail('ordinary AG on unequal roots'))
    # G5h-32 isolated: hidden=4096 BF16; top-6 weights (FP32) and IDs (int64).
    widths = (8192, 24, 48) if op == 'allgather' else (8192,)
    rows = [[m * w for w in widths] for m in [768] * 8 + [1] * 24]
    plan = ranked_ring_plan(op, rows, 32, 16, LL128, True)
    kernels = [stage.kernel for stage in plan.stages]
    assert kernels == (['AllGatherV'] * 3 if op == 'allgather' else ['Reduce_Sum'])
    assert [(t.rank, t.column, t.size, sum(t.stripes)) for stage in plan.stages for t in stage.transfers] == [
        (r, c, row[c], row[c]) for c in range(len(rows[0])) for r, row in enumerate(rows)]
    assert 'Stage 27B' in plan.tuning_source


@pytest.mark.parametrize('op', KINDS)
def test_tuning_uses_bin_traffic_and_waves(op, monkeypatch):
    seen = []
    def select(traffic, waves, record):
        seen.append((traffic, waves))
        return 'LL'
    monkeypatch.setattr(allgather_plan, 'select_ring_format', select)
    ranked_ring_plan(op, [[2, 1], [3, 1], [7, 1], [8, 1]], 4, 2, LL128, True)
    assert seen == ([(12, 2), (8, 1), (4, 2)] if op == 'allgather' else [(9, 3), (15, 1)])


@pytest.mark.parametrize('rows,op,mode', [([[0, 0]]*4, 'allgather', 'all_zero'),
    ([1]*4, 'reducescatter', 'uniform_scalar'), ([[2, 3]]*4, 'allgather', 'uniform_grouped'),
    ([[0, 1]]*4, 'allgather', 'ranked'), ([[4, 2]]*4, 'reducescatter', 'ranked')])
def test_modes(rows, op, mode):
    plan = ranked_ring_plan(op, rows, 4, 2, None, True)
    assert plan.mode == mode and plan.is_noop == (mode == 'all_zero')
    if mode == 'ranked':
        assert all(t.protocol is None and t.size for s in plan.stages for t in s.transfers)


def test_grouped_limits_apply_to_columns_not_rank_count():
    with pytest.raises(ValueError, match='one-plan bound'):
        ranked_ring_plan('allgather', [[1]*30]*2, 2, 2, None, True)
    assert ranked_ring_plan('allgather', [[b, b] for b in range(32)], 32, 2, None, True).mode == 'ranked'


@pytest.mark.parametrize('value', [None, True, b'12', '', [], [[], []], [[1], 2], [[[1]]]])
def test_non_rectangular_operand(value):
    with pytest.raises(ValueError, match='rank_tensor_bytes'):
        normalize_rank_tensor_bytes(value)


@pytest.mark.parametrize('profile', [None, 'h200_rail'])
@pytest.mark.parametrize('field', ['scalar', 'grouped', 'ranked', 'plan'])
def test_round_trip(tmp_path, profile, field):
    from test_grouped_plan_input import scenario as plan_scenario, workload
    if field == 'plan':
        sc = replace(plan_scenario(workload()), scenario_profile=profile)
    else:
        operand = {'rank_tensor_bytes': [[2, 1]]*15 + [[1, 0]]} if field == 'ranked' else {
            'tensor_bytes': 8 if field == 'scalar' else [8, 32]}
        sc = scenario(tmp_path, collective(**operand) | {'nchannels': 16}, gpus=8,
                      scenario_profile=profile, ring_tuning_record=None if profile else LL128)
        if profile:
            assert sc.ring_tuning_record is not None
    sc.validate()
    assert replace(sc.collective) == sc.collective
    if profile is None:
        sc = replace(sc, overridden_hardware_fields=('network.mtu',))
        restored = Scenario.from_dict(asdict(sc))
    else:
        dumped = asdict(sc)
        del dumped['ring_tuning_record']  # A named profile derives its own record.
        restored = Scenario.from_dict(dumped)
    assert restored == sc
    assert restored.to_runner_spec() == sc.to_runner_spec()


@native
def test_plan_zero_sentinel_replays_omitted_operand(tmp_path):
    from test_grouped_plan_input import scenario as plan_scenario, workload

    base = plan_scenario(workload())
    results = []
    for tensor in (None, 0):
        out = tmp_path / str(tensor)
        sc = replace(base, collective=replace(base.collective, tensor_bytes=tensor),
                     runner=replace(base.runner, out_dir=str(out), stop_on_finished=True))
        exported = sc.to_runner_spec()['collective']
        if tensor is None:
            assert 'tensor_bytes' not in exported
        else:
            assert exported['tensor_bytes'] == 0
        result = predict_collective_time(sc)
        raw = result['raw_runner_payload']
        assert raw['expected_flows'] == raw['finished_flows'] > 0
        results.append(((out / 'tm.cm').read_bytes(), raw['makespan_us'], result['predicted_time_ms']))
    assert results[0] == results[1]


def test_explicit_operand_null_policy(tmp_path):
    with pytest.raises(ValueError, match='missing operand'):
        CollectiveConfig(tensor_bytes=None, rank_tensor_bytes=None, plan=None)
    with pytest.raises(ValueError, match='mutually exclusive'):
        CollectiveConfig(tensor_bytes=0, plan={})
    operand = dict(tensor_bytes=None, rank_tensor_bytes=[8, 1, 1, 1], plan=None)
    sc = scenario(tmp_path, collective(**operand))
    assert sc.collective.rank_tensor_bytes == ((8,), (1,), (1,), (1,))
    assert sc.to_runner_spec()['collective']['rank_tensor_bytes'] == [[8], [1], [1], [1]]
    runner.generate_tm_from_spec(tmp_path, spec=ring_spec(), **EP4_JOB, tensor_bytes=None,
                                 rank_tensor_bytes=sc.collective.rank_tensor_bytes)


@pytest.mark.parametrize('op,payload', [('allgather', 2**53+1), ('reducescatter', 2**53+1),
    ('allgather', [8192, 32, 32]), ('allgather', 0), ('reducescatter', 0)])
def test_analytic_uniform_parity(tmp_path, op, payload, monkeypatch):
    monkeypatch.setattr(predictor, 'run_htsim_runner', completed_stub)
    def make_case(**operand):
        return scenario(tmp_path, collective(op, **operand), servers=1, gpus=4, ring_tuning_record=LL128)

    rows = [payload if isinstance(payload, list) else [payload]]*4
    ranked = make_case(rank_tensor_bytes=rows)
    ranked_ms = predict_collective_time(ranked)['predicted_time_ms']
    if payload == 0:
        assert estimate_intra_server_ms(ranked)[0] == ranked_ms == 0.0
        scalar = make_case(tensor_bytes=0)
        for price in (estimate_intra_server_ms, predict_collective_time):
            with pytest.raises(ValueError, match=f'tensor_bytes=0 is defined only for alltoall, not {op}'):
                price(scalar)
    else:
        uniform = make_case(tensor_bytes=payload)
        assert estimate_intra_server_ms(uniform) == estimate_intra_server_ms(ranked)
        assert predict_collective_time(uniform)['predicted_time_ms'] == ranked_ms


@native
@pytest.mark.parametrize('op,payload,gpus', [('allgather', 2**53+1, 4), ('reducescatter', 2**53+1, 4),
    ('allgather', [8192, 32, 32], 2), ('allgather', [8192, 32, 32], 4)])
def test_native_grouped_and_large_scalar_parity(tmp_path, op, payload, gpus):
    results = []
    for field in ('tensor_bytes', 'rank_tensor_bytes'):
        rows = [payload if isinstance(payload, list) else [payload]] * 4
        out = tmp_path / field
        sc = scenario(out, collective(op, **{field: payload if field == 'tensor_bytes' else rows}),
                      servers=4//gpus, gpus=gpus, ring_tuning_record=LL128)
        result = predict_collective_time(sc)
        raw = result['raw_runner_payload']
        assert raw['finished_flows'] == raw['expected_flows'] > 0
        results.append(((out/'tm.cm').read_bytes(), raw['finished_flows'], raw['makespan_us'],
                        raw['metrics'], result['predicted_time_ms']))
    assert results[0] == results[1]


@pytest.fixture
def forbid_launch(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('preflight must finish before temp spec creation, build or launch')
    monkeypatch.setattr(predictor, 'run_htsim_runner', forbidden)
    monkeypatch.setattr(runner, '_build_htsim_if_needed', forbidden)
    monkeypatch.setattr(runner, '_run_with_heartbeat', forbidden)


@pytest.fixture
def forbid_output(monkeypatch, forbid_launch):
    monkeypatch.setattr(runner, '_write_matrix', lambda *a, **kw: pytest.fail('invalid input reached matrix writer'))


def check_four_rejections(tmp_path, capsys, sc, spec, run_args, *, match=None):
    out = tmp_path / 'out'
    for entry in (sc.validate, lambda: predict_collective_time(sc), lambda: runner.run_htsim(out, **run_args)):
        with pytest.raises(ValueError, match=match):
            entry()
    assert not list(tmp_path.iterdir())
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(spec))
    assert runner.main(['--spec', str(path), '--build']) == 2
    assert list(tmp_path.iterdir()) == [path]
    captured = capsys.readouterr()
    assert captured.out == ''
    diagnostic = captured.err
    assert 'Error:' in diagnostic and 'Traceback' not in diagnostic
    return diagnostic


@pytest.mark.parametrize('rows', [[[0]]*4, [[1], [2], [0], [4]]], ids=['empty', 'transmitting'])
@pytest.mark.parametrize('section,key,value', [
    ('topology', 'paths', 10001), ('topology', 'paths', False), ('topology', 'paths', 0),
    ('topology', 'tor_down', -1), ('topology', 'tor_up', -1), ('topology', 'podsize', -1),
    ('topology', 'spines', -1), ('topology', 'servers_per_tor', -1), ('topology', 'fattree_oversub', -1),
    ('intra_server', 'nvlink_latency_us', 2**45), ('intra_server', 'nvlink_latency_us', True),
    ('network', 'queue_type', 'not-a-queue'), ('network', 'queue_type', ''),
    ('network', 'mtu', 65472), ('topology', 'latency_ns', -1), ('topology', 'kind', 'rail3'),
    ('runner', 'end_us', -1), ('collective', 'ring_tuning_record', {})])
def test_four_entry_preflight(tmp_path, rows, section, key, value, forbid_output, capsys):
    out = tmp_path / 'out'
    sc = scenario(out, collective(rank_tensor_bytes=rows), ring_tuning_record=LL128)
    spec = sc.to_runner_spec()
    direct = RAIL_RUN.copy()
    ring = ring_spec(nvlink_hop=(0.5, 100), ring_tuning_record=LL128)
    cli_section, cli_key = {'kind': ('topology', 'type'), 'end_us': ('sim', key),
        'paths': ('runner', key), 'fattree_oversub': ('topology', 'oversub')}.get(key, (section, key))
    spec[cli_section][cli_key] = value
    if key == 'ring_tuning_record':
        sc.ring_tuning_record.clear()  # after construction
        ring = replace(ring, ring_tuning_record=value)
    else:
        sc = replace(sc, **{section: replace(getattr(sc, section), **{key: value})})
        if key == 'nvlink_latency_us':
            ring = replace(ring, nvlink_hop=(value, 100))
        else:
            direct[{'kind': 'topology', 'fattree_oversub': 'oversub'}.get(key, key)] = value
    error = check_four_rejections(tmp_path, capsys, sc, spec,
        dict(collective_spec=ring, rank_tensor_bytes=rows, **EP4_JOB, **direct))
    assert {'kind': 'rail3', 'fattree_oversub': 'oversub'}.get(key, key) in error


@pytest.mark.parametrize('active', [False, True])
@pytest.mark.parametrize('n,kind,fields,message', [
    (16, 'fattree', dict(tor_down=16, fattree_oversub=3), 'exact division'),
    (64, 'fattree', dict(tor_down=64), '96 ports'),
    (66, 'fattree', dict(tor_down=1), 'aggregation switch'),
    (16, 'fattree3', dict(podsize=16, tor_down=16, fattree_oversub=3), 'exact division'),
    (64, 'fattree3', dict(podsize=32, tor_down=8, tor_up=4), 'tor_up'),
    (64, 'fattree3', dict(podsize=64, tor_down=64), '96 ports'),
    (66, 'fattree3', dict(podsize=33, tor_down=1), 'aggregation switch'),
    (66, 'fattree3', dict(podsize=1, tor_down=1), 'core'),
    (4, 'rail', dict(spines=2**32), 'spines'),
    (4, 'rail', dict(servers_per_tor=2**31), 'servers_per_tor'),
])
def test_four_entry_native_geometry(tmp_path, forbid_output, capsys, active, n, kind, fields, message):
    rows = [[int(active)]] + [[0]] * (n - 1)
    sc = scenario(tmp_path / 'out', collective(rank_tensor_bytes=rows), servers=n//2)
    spec = sc.to_runner_spec()
    sc = replace(sc, topology=replace(sc.topology, kind=kind, **fields))
    dims = {('oversub' if k == 'fattree_oversub' else k): v for k, v in fields.items()}
    spec['topology'].update(type=kind, **dims)
    run = dict(collective_spec=ring_spec(), rank_tensor_bytes=rows,
               **(EP4_JOB | dict(ep=n, nodes=n, servers=n//2)), **(RAIL_RUN | dict(topology=kind, **dims)))
    assert message in check_four_rejections(tmp_path, capsys, sc, spec, run, match=message)


@pytest.mark.parametrize('n,kind,fields', [
    (64, 'fattree', dict(tor_down=32, tor_up=99)),  # tor_up is ignored on two tiers
    (96, 'fattree', dict(tor_down=48)),              # exactly 96 ToR ports
    (64, 'fattree', dict(tor_down=1)),               # exactly 64 Agg ports
    (64, 'fattree3', dict(podsize=32, tor_down=1)),  # 32 down + 32 up
    (64, 'fattree3', dict(podsize=1, tor_down=1)),   # one core downlink per pod
    (4, 'rail', dict(spines=4)),
])
def test_four_entry_valid_idle_geometry(tmp_path, forbid_launch, capsys, n, kind, fields):
    rows = [[0]] * n
    sc = scenario(tmp_path/'cli', collective(rank_tensor_bytes=rows), servers=n//2, topology=dict(kind=kind, **fields))
    sc.validate()
    assert predict_collective_time(sc)['predicted_time_ms'] == 0
    result = runner.run_htsim(tmp_path/'direct', collective_spec=ring_spec(), rank_tensor_bytes=rows,
        **(EP4_JOB | dict(nodes=n, ep=n, servers=n//2)), **(RAIL_RUN | dict(topology=kind, **fields)))
    assert result.expected_flows == 0
    path = tmp_path/'spec.json'
    path.write_text(json.dumps(sc.to_runner_spec()))
    assert runner.main(['--spec', str(path), '--build']) == 0
    assert json.loads(capsys.readouterr().out)['expected_flows'] == 0
    for name in ('direct', 'cli'):
        assert [p.name for p in (tmp_path/name).iterdir()] == ['tm.cm']


def test_rail_signed_parser_boundary(tmp_path):
    sc = scenario(tmp_path, collective(rank_tensor_bytes=[0]*4), topology=dict(spines=2**31 - 1))
    sc.validate()  # Do not instantiate this many switches in the simulator.


@pytest.mark.parametrize('kind', ['fattree', 'fattree3'])
@pytest.mark.parametrize('speed,message', [(400001, 'multiple of 1000'), ((2**31)*1000, 'packet drain time')])
def test_fattree_integer_gbps(tmp_path, capsys, forbid_output, kind, speed, message):
    topo = dict(kind=kind, podsize=4, tor_down=2)
    sc = scenario(tmp_path/'out', collective(rank_tensor_bytes=[0]*4), topology=topo, network=dict(cwnd=8))
    spec = sc.to_runner_spec()
    sc = replace(sc, network=replace(sc.network, linkspeed_mbps=speed))
    spec['network']['linkspeed_mbps'] = speed
    run = dict(collective_spec=ring_spec(), rank_tensor_bytes=[0]*4, **EP4_JOB,
               **(RAIL_RUN | dict(topology=kind, podsize=4, tor_down=2, linkspeed_mbps=speed)))
    check_four_rejections(tmp_path, capsys, sc, spec, run, match=message)
    if message == 'packet drain time':
        from collective_sim_core.schema import validate_ring_topology
        with pytest.raises(ValueError, match='multiple of 1000'):
            validate_ring_topology(kind, nodes=4, servers=2, gpus_per_server=2, linkspeed_mbps=speed,
                                   spines=8, servers_per_tor=16, podsize=4, tor_down=2, tor_up=0, oversub=1)


@pytest.mark.parametrize('kind', ['rail', 'fattree', 'fattree3'])
def test_node_count_fits_signed_parser_before_enumerating_groups(tmp_path, kind, monkeypatch):
    from collective_sim_core import layout
    monkeypatch.setattr(layout, 'domain_groups', lambda **kw: pytest.fail('enumerated unrepresentable topology'))
    sc = scenario(tmp_path, collective(rank_tensor_bytes=[0, 0]) | dict(placement_order=['EP', 'DP']),
                  servers=2**30, gpus=2, parallelism=dict(ep=2, dp=2**30), topology=dict(kind=kind))
    with pytest.raises(ValueError, match='nodes in 1..2147483647'):
        sc.validate()


@pytest.mark.parametrize('rows', [[0]*4, [1, 2, 0, 4]])
@pytest.mark.parametrize('source', ['spec', 'cli'])
@pytest.mark.parametrize('section,key', [('job', 'nodes'), ('job', 'gpus_per_server'), ('job', 'servers'),
    ('parallel', 'tp'), ('parallel', 'cp'), ('parallel', 'dp'), ('parallel', 'ep'), ('collective', 'nchannels')])
def test_ranked_binding_preserves_explicit_zero(tmp_path, capsys, forbid_output, rows, source, section, key):
    sc = scenario(tmp_path/'out', collective(rank_tensor_bytes=rows))
    spec = sc.to_runner_spec()
    message = f'{key} must be a positive integer, got 0'
    flags = []
    if source == 'spec':
        spec[section][key] = 0
        # Scenario computes nodes; its remaining job/parallel fields have a
        # direct counterpart in the runner spec and must agree at all entries.
        if section in ('job', 'parallel') and key != 'nodes':
            field = 'cluster' if section == 'job' else 'parallelism'
            sc = replace(sc, **{field: replace(getattr(sc, field), **{key: 0})})
            run = dict(collective_spec=ring_spec(), rank_tensor_bytes=rows, **(EP4_JOB | {key: 0}), **RAIL_RUN)
            assert message in check_four_rejections(tmp_path, capsys, sc, spec, run, match=message)
            return
    else:
        flags = ['--' + key.replace('_', '-'), '0']
    path = tmp_path/'spec.json'
    path.write_text(json.dumps(spec))
    assert runner.main(['--spec', str(path), '--build', *flags]) == 2
    assert message in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('override', [False, True])
def test_ranked_binding_omission_and_positive_overrides(tmp_path, forbid_launch, capsys, override):
    spec = scenario(tmp_path/'out', collective(rank_tensor_bytes=[0]*4)).to_runner_spec()
    flags = []
    for section, key, value in [('parallel', 'cp', 1), ('job', 'servers', 2), ('collective', 'nchannels', 2)]:
        if override:
            spec[section][key] = 0
            flags.extend(['--' + key, str(value)])
        else:
            del spec[section][key]
    path = tmp_path/'spec.json'
    path.write_text(json.dumps(spec))
    with patch.object(runner, 'run_htsim', wraps=runner.run_htsim) as run:
        assert runner.main(['--spec', str(path), *flags]) == 0
    bound = run.call_args.kwargs
    assert (bound['cp'], bound['servers'], bound['collective_spec'].nchannels) == (1, 2, 2 if override else 1)
    assert json.loads(capsys.readouterr().out)['expected_flows'] == 0


def test_scalar_spec_still_defaults_saved_zero_dimensions(tmp_path):
    spec = scenario(tmp_path, collective(tensor_bytes=8)).to_runner_spec()
    spec['job']['servers'] = spec['parallel']['cp'] = spec['collective']['nchannels'] = 0
    args = runner._runner_parser().parse_args([])
    runner._merge_spec_into_args(args, spec)
    runner._normalize_runner_binding(args, spec, cli_nchannels=None)
    assert (args.servers, args.cp, args.nchannels) == (2, 1, 1)


UNUSABLE = dict(LL=(allgather_plan.FLT_MAX, 1), LL128=(0, 0), Simple=(0, 0))


@pytest.mark.parametrize('rows,record,message', [
    ([[0]]*4, UNUSABLE, 'no eligible ring protocol'),
    ([[1], [2], [0], [4]], UNUSABLE, 'no eligible ring protocol'),
    ([[1 << 20], [1], [0], [0]], dict(UNUSABLE, LL=(0, 1e-37)), 'no eligible ring protocol'),
    ([[MAX_FLOW_BYTES], [1], [0], [0]], None, 'packet-rounded limit'),
    ([[MAX_FLOW_BYTES]]*4, None, 'packet-rounded limit'),
    ([[MAX_FLOW_BYTES], [1], [0], [0]], LL128, 'framed wire bytes'),
    ([[MAX_FLOW_BYTES]]*4, LL128, 'framed wire bytes'),
    ([[MAX_FLOW_BYTES//2 - 7], [0], [1], [0]], dict(UNUSABLE, LL=(1, 10)), 'packet-rounded limit'),
    ([[MAX_FLOW_BYTES, 1]]*4, None, 'framed wire bytes'),  # uniform_grouped defaults to LL
])
def test_four_entry_planner_preflight(tmp_path, capsys, forbid_output, rows, record, message):
    sc = scenario(tmp_path/'out', collective(rank_tensor_bytes=[0]*4) | dict(nchannels=1), network=dict(mtu=4096))
    spec = sc.to_runner_spec()
    sc = replace(sc, collective=replace(sc.collective, rank_tensor_bytes=rows), ring_tuning_record=record)
    spec['collective'].update(rank_tensor_bytes=rows, ring_tuning_record=record)
    run = dict(collective_spec=ring_spec(nchannels=1, ring_tuning_record=record), rank_tensor_bytes=rows,
               **EP4_JOB, **RAIL_RUN)
    assert message in check_four_rejections(tmp_path, capsys, sc, spec, run, match=message)


def test_nonexcluded_local_ring_checks_unframed_payload(tmp_path, capsys, forbid_output):
    rows = [MAX_FLOW_BYTES, 1, 0, 0]
    sc = scenario(tmp_path/'out', collective(rank_tensor_bytes=[0]*4), servers=1, gpus=4)
    sc = replace(sc, collective=replace(sc.collective, exclude_intra_server=False, nchannels=1),
                 intra_server=replace(sc.intra_server, model='legacy_fabric'), network=replace(sc.network, mtu=4096),
                 ring_tuning_record=UNUSABLE)
    spec = sc.to_runner_spec()
    sc = replace(sc, collective=replace(sc.collective, rank_tensor_bytes=rows))
    spec['collective']['rank_tensor_bytes'] = rows
    run = dict(collective_spec=replace(ring_spec(nchannels=1, ring_tuning_record=UNUSABLE), exclude_intra_server=False),
               rank_tensor_bytes=rows, **(EP4_JOB | dict(servers=1, gpus_per_server=4)), **RAIL_RUN)
    check_four_rejections(tmp_path, capsys, sc, spec, run, match='packet-rounded limit')


@pytest.mark.parametrize('ranks,eligible', [(None, False), ((0, 1), True), ((2, 3), False)])
def test_eligibility_uses_actual_groups(tmp_path, ranks, eligible):
    # Implicit pairs (0,1), (2,3), (4,5) include a spanning group, but not the first.
    sc = scenario(tmp_path, collective(rank_tensor_bytes=[0]*2, participant_ranks=ranks) |
                  dict(placement_order=['EP', 'DP']), gpus=3, parallelism=dict(ep=2, dp=3), ring_tuning_record=UNUSABLE)
    if eligible:
        assert predict_collective_time(sc)['predicted_time_ms'] == 0
    else:
        with pytest.raises(ValueError, match='no eligible ring protocol'):
            sc.validate()


@pytest.mark.parametrize('servers,nch,rows,record', [
    (2, 2, [MAX_FLOW_BYTES, 1, 0, 0], None),  # timed slices fit, even though a whole stripe would not
    (4, 2, [MAX_FLOW_BYTES]*4, None),  # full stripes, but no local hop
    (1, 1, [MAX_FLOW_BYTES, 1, 0, 0], UNUSABLE),  # local 1-byte sync hops
    (1, 1, [0]*4, UNUSABLE),
    (2, 1, [0]*4, None),
])
def test_representable_ranked_plans(tmp_path, servers, nch, rows, record, monkeypatch, capsys):
    sc = scenario(tmp_path/'cli', collective(rank_tensor_bytes=rows) | dict(nchannels=nch), servers=servers,
                  gpus=4//servers, ring_tuning_record=record, network=dict(mtu=4096))
    sc.validate()
    monkeypatch.setattr(predictor, 'run_htsim_runner', completed_stub if any(rows) else
                        lambda **kw: pytest.fail('idle prediction launched'))
    assert (predict_collective_time(sc)['predicted_time_ms'] > 0) == any(rows)
    # Run both front ends through real matrix generation. Stub only the native
    # process: a representable exabyte stripe isn't a practical timing test.
    monkeypatch.setattr(runner, 'HTSIM_BIN', Path(sys.executable))
    def native_stub(cmd, *, stdout_path, **kwargs):
        assert any(rows) and cmd[0] == sys.executable
        stdout_path.write_text('')
    monkeypatch.setattr(runner, '_run_with_heartbeat', native_stub)
    result = runner.run_htsim(tmp_path/'direct', collective_spec=ring_spec(nchannels=nch, ring_tuning_record=record,
        nvlink_hop=(0.5, 360)),
        rank_tensor_bytes=rows, **(EP4_JOB | dict(servers=servers, gpus_per_server=4//servers)), **RAIL_RUN)
    path = tmp_path/'spec.json'
    path.write_text(json.dumps(sc.to_runner_spec()))
    assert runner.main(['--spec', str(path), '--no-build']) == 0
    expected = json.loads(capsys.readouterr().out)['expected_flows']
    assert expected == result.expected_flows and bool(expected) == any(rows)
    flows, _ = read_matrix(tmp_path/'direct'/'tm.cm')
    assert sum(flow['size'] for flow in flows) == (3 * sum(rows) if servers > 1 else expected)


@pytest.mark.parametrize('kind', ['fattree', 'fattree3'])
@pytest.mark.parametrize('key,value', [('tor_down', 0), ('oversub', 0), ('tor_down', -2), ('oversub', -1)])
def test_derived_paths_require_positive_fattree_radices(tmp_path, forbid_output, capsys, key, value, kind):
    spec = scenario(tmp_path/'out', collective(rank_tensor_bytes=[0]*4)).to_runner_spec()
    spec['topology'].update(type=kind, tor_down=4, oversub=1)
    spec['topology'][key] = value
    del spec['runner']['paths']
    path = tmp_path/'spec.json'
    path.write_text(json.dumps(spec))
    assert runner.main(['--spec', str(path), '--build']) == 2
    assert key in capsys.readouterr().err and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('kind', ['fattree', 'fattree3'])
@pytest.mark.parametrize('location', ['nested', 'flat'])
@pytest.mark.parametrize('key', ['tor_down', 'oversub', 'fattree_oversub', 'podsize', 'tor_up'])
def test_fattree_null_requires_cli_override(tmp_path, capsys, forbid_launch, kind, location, key):
    sc = scenario(tmp_path/'out', collective(rank_tensor_bytes=[0]*16), servers=8,
                  topology=dict(kind=kind, podsize=16))
    spec = sc.to_runner_spec()
    if kind == 'fattree':
        del spec['runner']['paths']  # paths will be derived from the effective radices
    field = 'oversub' if key == 'fattree_oversub' else key
    del spec['topology'][field]
    (spec['topology'] if location == 'nested' else spec)[key] = None
    path = tmp_path/'spec.json'
    path.write_text(json.dumps(spec))
    args = ['--spec', str(path), '--build']
    assert runner.main(args) == 2
    assert capsys.readouterr().err.strip() == f'Error: topology.{field} must be a non-negative integer, got None.'
    assert list(tmp_path.iterdir()) == [path]
    flag = '--fattree-oversub' if field == 'oversub' else '--' + key.replace('_', '-')
    assert runner.main(args + [flag, '1' if field == 'oversub' else '16']) == 0
    assert json.loads(capsys.readouterr().out)['expected_flows'] == 0


@pytest.mark.parametrize('kind', ['fattree', 'fattree3'])
def test_fattree_omitted_radices_still_default(tmp_path, capsys, forbid_launch, kind):
    spec = scenario(tmp_path/'out', collective(rank_tensor_bytes=[0]*16), servers=8,
                    topology=dict(kind=kind, podsize=16)).to_runner_spec()
    del spec['topology']['tor_down'], spec['topology']['oversub']
    if kind == 'fattree':
        del spec['runner']['paths']
    path = tmp_path/'spec.json'
    path.write_text(json.dumps(spec))
    with patch.object(runner, 'run_htsim', wraps=runner.run_htsim) as run:
        assert runner.main(['--spec', str(path)]) == 0
    bound = run.call_args.kwargs
    assert (bound['tor_down'], bound['oversub']) == (16, 1)
    assert json.loads(capsys.readouterr().out)['expected_flows'] == 0


@pytest.mark.parametrize('kind', ['fattree', 'fattree3'])
@pytest.mark.parametrize('active', [False, True])
def test_fattree_native_product_preflight(tmp_path, capsys, forbid_output, active, kind):
    # At MTU 65471, 524_280_000_000 Mbps keeps NdpPullPacer drain time = 1 ps, so
    # 36 nodes overflows uint64 nodes * speed_bps while 35 nodes passes all entries.
    speed = 524_280_000_000
    rows36 = [int(active)] + [0]*35
    sc36 = scenario(tmp_path/'out36', collective(rank_tensor_bytes=rows36), servers=36, gpus=1,
                    topology=dict(kind=kind, tor_down=36, podsize=36),
                    network=dict(linkspeed_mbps=speed, cwnd=8, mtu=65471))
    spec36 = scenario(tmp_path/'base36', collective(rank_tensor_bytes=rows36), servers=36, gpus=1,
                      topology=dict(kind=kind, tor_down=18, podsize=36),
                      network=dict(linkspeed_mbps=400_000, cwnd=64, mtu=65471)).to_runner_spec()
    spec36['topology'].update(tor_down=36, podsize=36)
    spec36['network'].update(linkspeed_mbps=speed, cwnd=8)
    run36 = dict(collective_spec=ring_spec(nchannels=2), rank_tensor_bytes=rows36,
                 **(EP4_JOB | dict(nodes=36, ep=36, servers=36, gpus_per_server=1)),
                 **(RAIL_RUN | dict(topology=kind, tor_down=36, podsize=36, linkspeed_mbps=speed, cwnd_pkts=8, mtu=65471)))
    r36 = tmp_path/'r36'
    r36.mkdir()
    assert 'nodes * speed_bps' in check_four_rejections(r36, capsys, sc36, spec36, run36,
                                                        match='unsigned 64-bit')

    # Zero-picosecond NdpPullPacer truncation at MTU 4096 rejects before topology or binary launch.
    rows16 = [int(active)] + [0]*15
    sc16 = scenario(tmp_path/'base16', collective(rank_tensor_bytes=rows16), servers=8,
                    topology=dict(kind=kind, podsize=16), network=dict(cwnd=8, mtu=4096))
    spec16 = sc16.to_runner_spec()
    for bad_speed in (33_280_000_001, 1_152_921_504_000, 1_200_000_000_000):
        spec16_bad = json.loads(json.dumps(spec16))
        spec16_bad['network']['linkspeed_mbps'] = bad_speed
        run16 = dict(collective_spec=ring_spec(nchannels=2), rank_tensor_bytes=rows16,
                     **(EP4_JOB | dict(nodes=16, ep=16, servers=8)),
                     **(RAIL_RUN | dict(topology=kind, podsize=16, linkspeed_mbps=bad_speed, cwnd_pkts=8, mtu=4096)))
        sub = tmp_path/f'd_{bad_speed}'
        sub.mkdir()
        check_four_rejections(sub, capsys,
                              replace(sc16, network=replace(sc16.network, linkspeed_mbps=bad_speed)),
                              spec16_bad, run16, match='packet drain time')


@pytest.mark.parametrize('kind', ['fattree', 'fattree3'])
def test_fattree_native_product_boundary_idle(tmp_path, forbid_launch, capsys, kind):
    rows = [0]*35
    speed = 524_280_000_000
    sc = scenario(tmp_path/'cli', collective(rank_tensor_bytes=rows), servers=35, gpus=1,
                  topology=dict(kind=kind, tor_down=35, podsize=35),
                  network=dict(linkspeed_mbps=speed, cwnd=8, mtu=65471))
    sc.validate()
    assert predict_collective_time(sc)['predicted_time_ms'] == 0
    run = dict(collective_spec=ring_spec(nchannels=2), rank_tensor_bytes=rows,
               **(EP4_JOB | dict(nodes=35, ep=35, servers=35, gpus_per_server=1)),
               **(RAIL_RUN | dict(topology=kind, tor_down=35, podsize=35, linkspeed_mbps=speed, cwnd_pkts=8, mtu=65471)))
    assert runner.run_htsim(tmp_path/'direct', **run).expected_flows == 0
    path = tmp_path/'spec.json'
    path.write_text(json.dumps(sc.to_runner_spec()))
    assert runner.main(['--spec', str(path), '--build']) == 0
    assert json.loads(capsys.readouterr().out)['expected_flows'] == 0


@native
@pytest.mark.parametrize('kind', ['fattree', 'fattree3'])
def test_fattree_native_product_boundary_active_unmocked(tmp_path, capsys, kind):
    rows = [1] + [0]*34
    speed = 524_280_000_000
    sc = scenario(tmp_path/'cli', collective(rank_tensor_bytes=rows), servers=35, gpus=1,
                  topology=dict(kind=kind, tor_down=35, podsize=35),
                  network=dict(linkspeed_mbps=speed, cwnd=8, mtu=65471))
    res = predict_collective_time(sc)['raw_runner_payload']
    assert res['finished_flows'] == res['expected_flows'] == 34
    run = dict(collective_spec=ring_spec(nchannels=2), rank_tensor_bytes=rows,
               **(EP4_JOB | dict(nodes=35, ep=35, servers=35, gpus_per_server=1)),
               **(RAIL_RUN | dict(topology=kind, tor_down=35, podsize=35, linkspeed_mbps=speed, cwnd_pkts=8, mtu=65471)))
    assert runner.run_htsim(tmp_path/'direct', **run).finished_flows == 34
    path = tmp_path/'spec.json'
    path.write_text(json.dumps(sc.to_runner_spec()))
    assert runner.main(['--spec', str(path), '--no-build']) == 0
    assert json.loads(capsys.readouterr().out)['finished_flows'] == 34


@pytest.mark.parametrize('entry', ['constructor', 'from_dict'])
@pytest.mark.parametrize('servers,gpus,ep,dp,error', [
    (2**28, 8, 2**31, 1, '2 entries for 2147483648 participants'),
    (2**28, 8, 2, 2**30, 'nodes in 1..2147483647'),
    (1, 8, 2, 2, 'nodes mismatch'),
    (1, 4, 2, 4, 'nodes mismatch'),  # stock width (8) would match; caller width does not
    (1, 8, 2, False, 'dp must be a positive integer'),
    (None, 8, 2, 4, 'servers must be a positive integer'),
])
def test_named_ranked_profile_guards_cardinality(monkeypatch, entry, servers, gpus, ep, dp, error):
    from collective_sim_core import layout, scenario_profiles
    def forbidden(**kwargs):
        pytest.fail('invalid named layout reached rank enumeration')
    monkeypatch.setattr(layout, 'domain_groups', forbidden)
    monkeypatch.setattr(layout, 'first_domain_group', forbidden)
    monkeypatch.setattr(scenario_profiles, 'first_domain_group', forbidden)
    fields = collective(rank_tensor_bytes=[0, 0]) | dict(placement_order=['EP', 'DP'])
    if entry == 'constructor':
        sc = Scenario(ClusterConfig(servers, gpus), ParallelismConfig(ep=ep, dp=dp), collective=CollectiveConfig(**fields),
                      scenario_profile='h200_rail')
    else:
        sc = Scenario.from_dict(dict(cluster=dict(servers=servers, gpus_per_server=gpus), parallelism=dict(ep=ep, dp=dp),
                                     collective=fields, scenario_profile='h200_rail'))
    assert sc.ring_tuning_record is None
    with pytest.raises(ValueError, match=error):
        sc.validate()


def test_named_ranked_profile_still_derives_record(tmp_path):
    sc = scenario(tmp_path, collective(rank_tensor_bytes=[1]*16) | dict(nchannels=16), servers=2, gpus=8,
                  scenario_profile='h200_rail')
    sc.validate()
    assert sc.ring_tuning_record == dict(LL=(23.3, 41.6), LL128=(0, 0), Simple=(70, 204.8))


@native
def test_local_grouped_ineligible_record_replays_no_record(tmp_path, capsys):
    rows = [[8192, 32, 32]]*4
    sc = scenario(tmp_path/'cli', collective(rank_tensor_bytes=rows), servers=1, gpus=4, ring_tuning_record=UNUSABLE)
    sc.validate()
    base = replace(sc, ring_tuning_record=None, runner=replace(sc.runner, out_dir=str(tmp_path/'base')))
    expected = predict_collective_time(base)
    result = predict_collective_time(sc)
    assert result['predicted_time_ms'] == expected['predicted_time_ms']
    assert result['assumptions']['estimated_steps'] == expected['assumptions']['estimated_steps']
    direct = runner.run_htsim(tmp_path/'direct', collective_spec=ring_spec(nchannels=2, ring_tuning_record=UNUSABLE),
        rank_tensor_bytes=rows, **(EP4_JOB | dict(servers=1, gpus_per_server=4)), **RAIL_RUN)
    path = tmp_path/'spec.json'
    path.write_text(json.dumps(sc.to_runner_spec()))
    assert runner.main(['--spec', str(path), '--no-build']) == 0
    raw = json.loads(capsys.readouterr().out)
    assert direct.finished_flows == raw['finished_flows'] == raw['expected_flows'] == 48
    matrix = (tmp_path/'base'/'tm.cm').read_bytes()
    assert matrix == (tmp_path/'direct'/'tm.cm').read_bytes() == (tmp_path/'cli'/'tm.cm').read_bytes()


def test_only_local_protocol_ineligibility_can_fall_back():
    rows = [[8192, 32, 32]]*4
    def plan(record, cross_server=False):
        return ranked_ring_plan('allgather', rows, 4, 2, record, cross_server)
    assert plan(UNUSABLE) == plan(None)
    with pytest.raises(ValueError, match='ring_tuning_record'):
        plan({})
    with pytest.raises(ValueError, match='no eligible ring protocol'):
        plan(UNUSABLE, cross_server=True)


@pytest.mark.parametrize('rows,bw,lat', [([MAX_FLOW_BYTES]*4, 360, 0.5), ([8, 2, 0, 4], 1e-16, 0.5),
    ([[4, 1]]*4, 4e-16, 0.5),  # unframed sizes fit, full LL stripes do not
    ([8, 2, 0, 4], 4e-16, 1e13),  # lat and tx each fit, lat + tx does not
])
def test_four_entry_timed_local_hop_preflight(tmp_path, capsys, forbid_output, rows, bw, lat):
    sc = scenario(tmp_path/'out', collective(rank_tensor_bytes=[0]*4), network=dict(mtu=4096))
    sc = replace(sc, intra_server=replace(sc.intra_server, nvlink_efficiency=1, nvlink_one_way_bw_GBps=bw,
                                         nvlink_latency_us=lat))
    spec = sc.to_runner_spec()
    sc = replace(sc, collective=replace(sc.collective, rank_tensor_bytes=rows))
    spec['collective']['rank_tensor_bytes'] = rows
    run = dict(collective_spec=ring_spec(nchannels=2, nvlink_hop=(lat, bw)), rank_tensor_bytes=rows,
               **EP4_JOB, **RAIL_RUN)
    assert '64-bit picosecond' in check_four_rejections(tmp_path, capsys, sc, spec, run, match='64-bit picosecond')


@pytest.mark.parametrize('kind,untimed', [('allgather', 1), ('reducescatter', 0)])
@pytest.mark.parametrize('skip_local', [True, False])
def test_ranked_timing_uses_only_actual_root_path(tmp_path, kind, untimed, skip_local):
    ranks = (2, 1, 0)  # local edge 0 -> 1, external rank 2; operand is not in physical order
    root = untimed if skip_local else 1 - untimed
    rows = [8 if r == root else 0 for r in ranks]
    sc = scenario(tmp_path, collective(kind, rank_tensor_bytes=rows, participant_ranks=ranks))
    sc = replace(sc, intra_server=replace(sc.intra_server, nvlink_one_way_bw_GBps=1e-16, nvlink_efficiency=1))
    spec = ring_spec(kind, participant_ranks=ranks, nchannels=2, nvlink_hop=(0.5, 1e-16))
    def emit():
        return runner._collective_flows(spec=spec, rank_tensor_bytes=rows, **EP4_JOB)
    if skip_local:
        sc.validate()
        flows, _ = emit()
        assert len(flows) == 4 and all(f.intra_server_lat_ps is None for f in flows)
    else:
        for entry in (sc.validate, emit):
            with pytest.raises(ValueError, match='64-bit picosecond'):
                entry()


def test_network_emitted_local_edges_are_not_timed(tmp_path, monkeypatch, capsys):
    rows = [MAX_FLOW_BYTES]*4
    sc = scenario(tmp_path/'cli', collective(rank_tensor_bytes=rows), network=dict(mtu=4096))
    sc = replace(sc, collective=replace(sc.collective, exclude_intra_server=False),
                 intra_server=replace(sc.intra_server, model='legacy_fabric'))
    sc.validate()
    monkeypatch.setattr(predictor, 'run_htsim_runner', completed_stub)
    assert predict_collective_time(sc)['predicted_time_ms'] > 0
    monkeypatch.setattr(runner, 'HTSIM_BIN', Path(sys.executable))
    monkeypatch.setattr(runner, '_run_with_heartbeat', lambda cmd, *, stdout_path, **kw: stdout_path.write_text(''))
    spec = replace(ring_spec(nchannels=2, nvlink_hop=(0.5, 1e-16)), exclude_intra_server=False)
    result = runner.run_htsim(tmp_path/'direct', collective_spec=spec, rank_tensor_bytes=rows, **EP4_JOB, **RAIL_RUN)
    saved = sc.to_runner_spec()
    saved['intra_server'] = dict(nvlink_latency_us=0.5, nvlink_bw_GBps=1e-16)
    path = tmp_path/'spec.json'
    path.write_text(json.dumps(saved))
    assert runner.main(['--spec', str(path), '--no-build']) == 0
    assert json.loads(capsys.readouterr().out)['expected_flows'] == result.expected_flows == 24
    for name in ('cli', 'direct'):
        assert b'intra_server_' not in (tmp_path/name/'tm.cm').read_bytes()


@native
@pytest.mark.parametrize('n,topology', [(4, dict(kind='rail', spines=4)),
    (64, dict(kind='fattree', tor_down=32)), (64, dict(kind='fattree3', tor_down=8, podsize=32))])
def test_native_transmitting_geometry_controls(tmp_path, n, topology):
    sc = scenario(tmp_path, collective(rank_tensor_bytes=[1] + [0]*(n-1)), servers=n//2, topology=topology)
    raw = predict_collective_time(sc)['raw_runner_payload']
    assert raw['finished_flows'] == raw['expected_flows'] == n - 1


@native
def test_legacy_rail3_p2p_ignores_high_cli_linkspeed_and_matches_baseline(tmp_path, capsys):
    topo = tmp_path / 'rail3.topo'
    topo.write_text(
        'Type Rail3\nPods 2\nPodsize 8\nGpusPerServer 8\nServersPerTor 1\n'
        'TorUp 1\nAggCount 1\nAggUp 1\nLinkSpeedGbps 400\n'
    )
    common = [
        '--topology', 'rail3', '--rail3-topo-file', str(topo),
        '--nodes', '16', '--servers', '2', '--gpus-per-server', '8',
        '--tp', '1', '--cp', '1', '--dp', '1', '--ep', '16',
        '--domain-dims', 'EP', '--placement-order', 'TP,CP,DP,EP',
        '--collective-type', 'p2p', '--tensor-bytes', '1024',
        '--p2p-src-index', '3', '--p2p-dst-index', '12', '--p2p-direction', '0->1',
        '--mtu', '4096', '--cwnd', '8', '--stop-on-finished',
    ]
    results = {}
    for label, extra in (('base', []), ('high_cli_speed', ['--linkspeed-mbps', '33280000001'])):
        assert runner.main([*common, *extra, '--out-dir', str(tmp_path / label)]) == 0
        payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert payload['finished_flows'] == payload['expected_flows'] == 1
        assert payload['makespan_us'] == pytest.approx(6.4992)
        results[label] = payload['makespan_us']
    assert results['high_cli_speed'] == results['base']


def test_ranked_rail3_and_zero_drain_rejection(tmp_path, capsys, forbid_output):
    from collective_sim_core.schema import NetworkConfig, RunnerConfig, TopologyConfig

    topo = tmp_path / 'rail3.topo'
    topo.write_text(
        'Type Rail3\nPods 2\nPodsize 8\nGpusPerServer 8\nServersPerTor 1\n'
        'TorUp 1\nAggCount 1\nAggUp 1\nLinkSpeedGbps 400\n'
    )
    assert runner.main([
        '--topology', 'rail3', '--rail3-topo-file', str(topo),
        '--nodes', '16', '--servers', '2', '--gpus-per-server', '8',
        '--tp', '1', '--cp', '1', '--dp', '1', '--ep', '16',
        '--domain-dims', 'EP', '--placement-order', 'TP,CP,DP,EP',
        '--collective-type', 'allgather', '--allgather-model', 'nccl_ring',
        '--rank-tensor-bytes', json.dumps([4096] * 16),
        '--linkspeed-mbps', '33280000001', '--mtu', '4096', '--cwnd', '8',
        '--out-dir', str(tmp_path / 'ranked_rail3'),
    ]) == 2
    assert "unsupported ring topology.kind='rail3'" in capsys.readouterr().err

    zero_drain_speed = (2**31) * 1000
    sc = Scenario(
        cluster=ClusterConfig(servers=1, gpus_per_server=4),
        parallelism=ParallelismConfig(ep=4),
        collective=CollectiveConfig(
            kind='allgather', rank_tensor_bytes=[4096] * 4,
            domain_dims=('EP',), placement_order=('TP', 'CP', 'DP', 'EP'),
        ),
        topology=TopologyConfig(kind='rail', spines=4, servers_per_tor=1, paths=4),
        network=NetworkConfig(linkspeed_mbps=zero_drain_speed, mtu=9216, cwnd=8),
        runner=RunnerConfig(out_dir=str(tmp_path / 'zero_drain_sc')),
    )
    with pytest.raises(ValueError, match='packet drain time'):
        sc.validate()
    with pytest.raises(ValueError, match='packet drain time'):
        Scenario.from_dict(asdict(sc)).validate()
    coll_spec = runner.CollectiveSpec(
        collective_type='allgather', domain_dims=('EP',), placement_order=('TP', 'CP', 'DP', 'EP'),
        exclude_intra_server=True, use_triggers=False,
        allreduce_model='ring_steps', alltoall_model='pairwise_steps',
        alltoall_channels=1, alltoall_chunk_bytes=0, alltoall_chunk_inflight_per_peer=0,
        nchannels=8, nvlink_hop=None,
        allgather_model='nccl_ring', reducescatter_model='nccl_ring',
    )
    with pytest.raises(ValueError, match='packet drain time'):
        runner.run_htsim(
            tmp_path / 'zero_drain_rh',
            topology='rail', collective_spec=coll_spec,
            nodes=4, servers=1, gpus_per_server=4, tp=1, cp=1, dp=1, ep=4,
            rank_tensor_bytes=[4096] * 4, linkspeed_mbps=zero_drain_speed, mtu=9216, q_pkts=64, cwnd_pkts=8,
            end_us=1000, seed=1, spines=4, servers_per_tor=1,
            ocs_topo_file='', rail3_topo_file='', ocs3_topo_file='', ocs3_dump_reach_file='',
            mixnet_eps_topo_file='', mixnet_ocs_schedule_file='', mixnet_ocs_planes=0,
            mixnet_ocs_link_speed_gbps=0.0, mixnet_ocs_queue_pkts=0, mixnet_ocs_no_drop=False,
            mixnet_ocs_link_latency_ns=0, mixnet_ocs_switch_latency_ns=0,
            podsize=0, tor_down=0, tor_up=0, oversub=0, latency_ns=800, switch_latency_ns=800,
            hop_latency_us=None, switch_latency_us=None, paths=4, queue_type='composite',
            rail_selection='sender_gpu', progress=False, print_args=False, heartbeat_s=0,
            stop_on_finished=True,
        )
    valid_sc = Scenario(
        cluster=ClusterConfig(servers=1, gpus_per_server=4),
        parallelism=ParallelismConfig(ep=4),
        collective=CollectiveConfig(
            kind='allgather', rank_tensor_bytes=[4096] * 4,
            domain_dims=('EP',), placement_order=('TP', 'CP', 'DP', 'EP'),
        ),
        topology=TopologyConfig(kind='rail', spines=4, servers_per_tor=1, paths=4),
        network=NetworkConfig(linkspeed_mbps=400000, mtu=9216, cwnd=8),
        runner=RunnerConfig(out_dir=str(tmp_path / 'zero_drain_cli')),
    )
    bad_spec = valid_sc.to_runner_spec()
    bad_spec['network']['linkspeed_mbps'] = zero_drain_speed
    spec_path = tmp_path / 'zero_drain_spec.json'
    spec_path.write_text(json.dumps(bad_spec))
    assert runner.main(['--spec', str(spec_path), '--out-dir', str(tmp_path / 'zero_drain_cli')]) == 2
    assert 'packet drain time' in capsys.readouterr().err


def test_f003a_billion_rank_and_stock_width_reject_without_enumerating(tmp_path, monkeypatch):
    from collective_sim_core import layout, scenario_profiles
    from collective_sim_core.schema import RunnerConfig

    enum_calls = []

    def fail_enum(*args, **kwargs):
        enum_calls.append((args, kwargs))
        raise AssertionError('unexpected rank enumeration')

    monkeypatch.setattr(layout, 'domain_groups', fail_enum)
    monkeypatch.setattr(layout, 'first_domain_group', fail_enum)
    monkeypatch.setattr(scenario_profiles, 'first_domain_group', fail_enum)

    ep_big = 2**30
    srv_big = 2**27
    sc = Scenario(
        cluster=ClusterConfig(servers=srv_big, gpus_per_server=8),
        parallelism=ParallelismConfig(ep=ep_big),
        collective=CollectiveConfig(
            kind='allgather', rank_tensor_bytes=[0, 1], domain_dims=('EP',), placement_order=('EP',),
        ),
        scenario_profile='h200_rail',
        runner=RunnerConfig(out_dir=str(tmp_path / 'big_sc')),
    )
    with pytest.raises(ValueError, match=f'2 entries for {ep_big} participants'):
        sc.validate()
    sc_fd = Scenario.from_dict({
        'cluster': {'servers': srv_big, 'gpus_per_server': 8},
        'parallelism': {'tp': 1, 'cp': 1, 'dp': 1, 'ep': ep_big},
        'collective': {'kind': 'allgather', 'rank_tensor_bytes': [0, 1], 'domain_dims': ['EP'], 'placement_order': ['EP']},
        'scenario_profile': 'h200_rail',
    })
    with pytest.raises(ValueError, match=f'2 entries for {ep_big} participants'):
        sc_fd.validate()
    assert scenario_profiles.resolve_ring_tuning_record(
        'h200_rail', gpus_per_server=8,
        collective=CollectiveConfig(kind='allgather', rank_tensor_bytes=[0, 1], domain_dims=('EP',), placement_order=('EP',)),
        parallelism=ParallelismConfig(ep=ep_big),
    ) is None
    coll_spec = runner.CollectiveSpec(
        collective_type='allgather', domain_dims=('EP',), placement_order=('EP',),
        exclude_intra_server=True, use_triggers=False,
        allreduce_model='ring_steps', alltoall_model='pairwise_steps',
        alltoall_channels=1, alltoall_chunk_bytes=0, alltoall_chunk_inflight_per_peer=0,
        nchannels=8, nvlink_hop=None,
        allgather_model='nccl_ring', reducescatter_model='nccl_ring',
    )
    with pytest.raises(ValueError, match=f'2 entries for {ep_big} participants'):
        runner.run_htsim(
            tmp_path / 'big_rh',
            topology='rail', collective_spec=coll_spec,
            nodes=ep_big, servers=srv_big, gpus_per_server=8, tp=1, cp=1, dp=1, ep=ep_big,
            rank_tensor_bytes=[0, 1], linkspeed_mbps=400000, mtu=9216, q_pkts=64, cwnd_pkts=64,
            end_us=1000, seed=1, spines=8, servers_per_tor=8,
            ocs_topo_file='', rail3_topo_file='', ocs3_topo_file='', ocs3_dump_reach_file='',
            mixnet_eps_topo_file='', mixnet_ocs_schedule_file='', mixnet_ocs_planes=0,
            mixnet_ocs_link_speed_gbps=0.0, mixnet_ocs_queue_pkts=0, mixnet_ocs_no_drop=False,
            mixnet_ocs_link_latency_ns=0, mixnet_ocs_switch_latency_ns=0,
            podsize=0, tor_down=0, tor_up=0, oversub=0, latency_ns=800, switch_latency_ns=800,
            hop_latency_us=None, switch_latency_us=None, paths=8, queue_type='composite',
            rail_selection='sender_gpu', progress=False, print_args=False, heartbeat_s=0,
            stop_on_finished=True,
        )

    width_msg = 'describes servers with 8 GPUs; the cluster has 4'
    with pytest.raises(ValueError, match=width_msg):
        Scenario(
            cluster=ClusterConfig(servers=1, gpus_per_server=4),
            parallelism=ParallelismConfig(ep=4),
            collective=CollectiveConfig(
                kind='allgather', rank_tensor_bytes=[0, 0, 0, 0], domain_dims=('EP',), placement_order=('EP',),
            ),
            scenario_profile='h200_rail',
        )
    with pytest.raises(ValueError, match=width_msg):
        Scenario.from_dict({
            'cluster': {'servers': 1, 'gpus_per_server': 4},
            'parallelism': {'ep': 4},
            'collective': {'kind': 'allgather', 'rank_tensor_bytes': [0, 0, 0, 0], 'domain_dims': ['EP'], 'placement_order': ['EP']},
            'scenario_profile': 'h200_rail',
        })
    assert enum_calls == []

    monkeypatch.undo()
    ok = Scenario(
        cluster=ClusterConfig(servers=2, gpus_per_server=8),
        parallelism=ParallelismConfig(ep=16),
        collective=CollectiveConfig(
            kind='allgather', rank_tensor_bytes=[4096] * 16,
            domain_dims=('EP',), placement_order=('TP', 'CP', 'DP', 'EP'),
            nchannels=16,
        ),
        scenario_profile='h200_rail',
    )
    assert ok.ring_tuning_record == {'LL': (23.3, 41.6), 'LL128': (0, 0), 'Simple': (70.0, 204.8)}


def test_local_uniform_grouped_diagnostics_and_outer_stride_fast_path(tmp_path):
    from collective_sim_core.ranked_ring_plan import groups_are_cross_server

    sc = scenario(tmp_path / 'diag', collective(rank_tensor_bytes=[[8192, 32, 32]] * 4), servers=1, gpus=4,
                  ring_tuning_record=UNUSABLE)
    assert sc.allgather_group_diagnostics() == {'protocol_source': 'll_only', 'overridden_hardware_fields': []}
    assert sc.ring_tuning_record == UNUSABLE
    assert sc.to_runner_spec()['collective']['ring_tuning_record'] == {k: list(v) for k, v in UNUSABLE.items()}

    sc_ok = scenario(tmp_path / 'ok', collective(rank_tensor_bytes=[[8192, 32, 32]] * 4), servers=1, gpus=4,
                     ring_tuning_record=LL128)
    assert sc_ok.allgather_group_diagnostics() == {'protocol_source': 'tuning_record', 'overridden_hardware_fields': []}

    # Shifted outer-dim groups must still be checked for crossing servers:
    # TP=0 gives (0, 3) on server 0, while TP=1 shifts by stride 1 to (1, 4) across servers 0 and 1.
    assert groups_are_cross_server(4, participant_ranks=None, placement_order=('TP', 'DP', 'CP', 'EP'),
                                   domain_dims=('DP',), dim_sizes={'TP': 3, 'DP': 2, 'CP': 1, 'EP': 2}, servers=3)
    assert not groups_are_cross_server(4, participant_ranks=None, placement_order=('TP', 'DP', 'CP', 'EP'),
                                       domain_dims=('TP', 'DP'), dim_sizes={'TP': 2, 'DP': 2, 'CP': 1, 'EP': 2}, servers=2)

    bad_ranks = Scenario(
        cluster=ClusterConfig(servers=1, gpus_per_server=4),
        parallelism=ParallelismConfig(ep=4),
        collective=CollectiveConfig(
            kind='allgather', rank_tensor_bytes=[[8192, 32, 32]] * 4,
            domain_dims=('EP',), placement_order=('TP', 'CP', 'DP', 'EP'),
            participant_ranks=(0, 1, 2, 99),
        ),
        ring_tuning_record=UNUSABLE,
    )
    assert bad_ranks.allgather_group_diagnostics()['protocol_source'] == 'tuning_record'


@native
def test_f008_local_uniform_grouped_fallback_reports_ll_only_and_keeps_replay_spec(tmp_path, capsys):
    import hashlib

    fallback_dir = tmp_path / 'fallback'
    sc = scenario(fallback_dir, collective(rank_tensor_bytes=[[8192, 32, 32]] * 4), servers=1, gpus=4,
                  ring_tuning_record=UNUSABLE)
    assert sc.allgather_group_diagnostics() == {'protocol_source': 'll_only', 'overridden_hardware_fields': []}
    spec = sc.to_runner_spec()
    assert spec['collective']['ring_tuning_record'] == {k: list(v) for k, v in UNUSABLE.items()}

    res = predict_collective_time(sc)
    assert res['assumptions']['protocol_source'] == 'll_only'
    assert res['raw_runner_payload']['protocol_source'] == 'll_only'
    assert res['raw_runner_payload']['finished_flows'] == 48
    assert res['predicted_time_ms'] == 0.0045688000000000005
    tm_bytes = (fallback_dir / 'tm.cm').read_bytes()
    assert hashlib.sha256(tm_bytes).hexdigest() == '2a5d95e821cbef7a74453300d34fe9d37e81ba15bda0ee8c7530549927cfe2b8'
    assert tm_bytes.decode().splitlines()[:3] == ['Nodes 4', 'Connections 48', 'Triggers 10']

    spec_path = tmp_path / 'spec.json'
    spec_path.write_text(json.dumps(spec))
    assert runner.main(['--spec', str(spec_path), '--out-dir', str(tmp_path / 'cli_local')]) == 0
    cli_payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert cli_payload['protocol_source'] == 'll_only'
    assert cli_payload['finished_flows'] == 48

    cross_spec = json.loads(json.dumps(spec))
    cross_spec['job'] = {'nodes': 4, 'servers': 2, 'gpus_per_server': 2}
    cross_spec['topology']['servers_per_tor'] = 2
    cross_path = tmp_path / 'spec_cross.json'
    cross_path.write_text(json.dumps(cross_spec))
    assert runner.main(['--spec', str(cross_path), '--out-dir', str(tmp_path / 'cli_cross')]) == 2
    assert 'no eligible ring protocol has finite single-precision cost below FLT_MAX' in capsys.readouterr().err

    sc_valid = scenario(tmp_path / 'valid_local', collective(rank_tensor_bytes=[[8192, 32, 32]] * 4), servers=1, gpus=4,
                        ring_tuning_record=LL128)
    res_valid = predict_collective_time(sc_valid)
    assert res_valid['assumptions']['protocol_source'] == 'tuning_record'
    assert res_valid['raw_runner_payload']['protocol_source'] == 'tuning_record'

    sc_legacy = scenario(tmp_path / 'legacy_grouped', collective(tensor_bytes=[8192, 32, 32]), servers=1, gpus=4,
                         ring_tuning_record=LL128)
    res_legacy = predict_collective_time(sc_legacy)
    assert res_legacy['assumptions']['protocol_source'] == 'tuning_record'
    assert res_legacy['raw_runner_payload']['protocol_source'] == 'tuning_record'


def test_ring_record_requires_stock_server_width():
    from collective_sim_core import scenario_profiles

    def record(width, ep, dp):
        c = CollectiveConfig(kind='allgather', domain_dims=('EP',), placement_order=('EP', 'DP'),
                             nchannels=16, rank_tensor_bytes=[0] * ep)
        return scenario_profiles.resolve_ring_tuning_record('h200_rail', gpus_per_server=width,
                    collective=c, parallelism=ParallelismConfig(ep=ep, dp=dp))

    with patch.object(scenario_profiles, 'first_domain_group', side_effect=AssertionError('wrong width')) as first:
        assert record(4, 4, 1) is None
        assert record(12, 16, 3) is None
        first.assert_not_called()
    assert record(8, 16, 1) == {'LL': (23.3, 41.6), 'LL128': (0, 0), 'Simple': (70.0, 204.8)}


@pytest.mark.parametrize('ep,ranks,rows,expected', [
    (16, tuple(range(16, 32)), [4096] * 16, None),
    (8, tuple(range(16)), [4096] * 16, None),
    (16, (0, 0) + tuple(range(2, 16)), [4096] * 16, None),
    (16, tuple(range(16, 32)), None, None),
    (16, tuple(range(16)), [4096] * 16, {'LL': (23.3, 41.6), 'LL128': (0, 0), 'Simple': (70.0, 204.8)}),
], ids=['outside-job', 'group-larger-than-job', 'duplicate', 'scalar-outside-job', 'stock-ep16'])
def test_ring_record_checks_explicit_participants(ep, ranks, rows, expected):
    from collective_sim_core import scenario_profiles

    c = CollectiveConfig(kind='allgather', domain_dims=('EP',), placement_order=('EP',),
                         rank_tensor_bytes=rows, nchannels=16)
    # Supply ranks after construction so duplicates also exercise the standalone resolver.
    object.__setattr__(c, 'participant_ranks', ranks)
    with patch.object(scenario_profiles, 'first_domain_group', side_effect=AssertionError('enumerated group')) as first:
        record = scenario_profiles.resolve_ring_tuning_record('h200_rail', gpus_per_server=8,
                                                              collective=c, parallelism=ParallelismConfig(ep=ep))
        first.assert_not_called()
    assert record == expected


@pytest.mark.parametrize('rows', [None, [4096] * 16], ids=['scalar', 'ranked'])
@pytest.mark.parametrize('tp,ep,fits', [(1, 17, False), (3, 16, False), (1, 2**31, False),
                                        (1, 16, True), (1, 24, True)])
def test_ring_record_requires_whole_servers_and_tp_packing(tp, ep, fits, rows):
    from collective_sim_core import scenario_profiles

    c = CollectiveConfig(kind='allgather', domain_dims=('EP',), placement_order=('EP',),
                         participant_ranks=tuple(range(16)), nchannels=16, rank_tensor_bytes=rows)
    with patch.object(scenario_profiles, 'first_domain_group', side_effect=AssertionError('enumerated group')) as first:
        record = scenario_profiles.resolve_ring_tuning_record('h200_rail', gpus_per_server=8, collective=c,
                                                              parallelism=ParallelismConfig(tp=tp, ep=ep))
        first.assert_not_called()
    assert record == ({'LL': (23.3, 41.6), 'LL128': (0, 0), 'Simple': (70.0, 204.8)} if fits else None)


@pytest.mark.parametrize('field', ['domain_dims', 'placement_order'])
@pytest.mark.parametrize('dims', [(), ('BOGUS',), ('EP', 'EP')], ids=['empty', 'unknown', 'duplicate'])
def test_explicit_ranked_group_rejects_invalid_dims(tmp_path, forbid_launch, field, dims):
    spec = replace(ring_spec(nchannels=2, participant_ranks=(0, 2)), **{field: dims})
    out = tmp_path / 'out'
    with patch.object(runner, '_iter_coords', side_effect=AssertionError('enumerated coordinates')) as coords:
        with pytest.raises(ValueError, match=field):
            runner.generate_tm_from_spec(out, spec=spec, rank_tensor_bytes=[1, 2], **EP4_JOB)
        with pytest.raises(ValueError, match=field):
            runner.run_htsim(out, collective_spec=spec, rank_tensor_bytes=[1, 2], **EP4_JOB, **RAIL_RUN)
        coords.assert_not_called()
    assert not out.exists()


@pytest.mark.parametrize('source', ['mapping', 'iterator'])
def test_scalar_ring_reuses_domain_dims(tmp_path, source):
    dims = {'EP': 1, 'DP': 2} if source == 'mapping' else iter(['EP', 'DP'])
    spec = runner.CollectiveSpec('allgather', dims, ('EP', 'DP'), True, allgather_model='nccl_ring', nchannels=2)
    job = EP4_JOB | dict(ep=2, dp=2, tensor_bytes=4096)
    first, first_count = runner.generate_tm_from_spec(tmp_path / 'first', spec=spec, **job)
    if source == 'mapping':
        del dims['EP']
    second, second_count = runner.generate_tm_from_spec(tmp_path / 'second', spec=spec, **job)
    assert first_count == second_count == 24
    assert first.read_bytes() == second.read_bytes()


EP_DP_RANKED_JOB = EP4_JOB | dict(ep=2, dp=2, rank_tensor_bytes=[0, 1024, 65536, 1])


def assert_ranked_dims_rejected(out, spec, field):
    with (patch.object(runner, '_resolve_collective_groups', wraps=runner._resolve_collective_groups) as groups,
          patch.object(runner, '_iter_coords', wraps=runner._iter_coords) as coords,
          patch.object(runner, '_prepare_ndp_matrix', wraps=runner._prepare_ndp_matrix) as matrix):
        with pytest.raises(ValueError, match=rf'^collective\.{field}\b'):
            runner.generate_tm_from_spec(out, spec=spec, **EP_DP_RANKED_JOB)
        with pytest.raises(ValueError, match=rf'^collective\.{field}\b'):
            runner.run_htsim(out, collective_spec=spec, **EP_DP_RANKED_JOB, **RAIL_RUN)
        groups.assert_not_called()
        coords.assert_not_called()
        matrix.assert_not_called()
    assert not out.exists()


def check_ranked_dimension_copy(out, field, container, entry):
    from hashlib import sha256

    dims = ('EP', 'DP')
    ordered = replace(ring_spec(nchannels=2), domain_dims=list(dims), placement_order=list(dims))
    assert ordered.domain_dims == ordered.placement_order == dims
    original = replace(ordered, nchannels=1, **{field: container(dims)})
    copied = replace(original, nchannels=2)
    assert_ranked_dims_rejected(out / 'original', original, field)
    assert_ranked_dims_rejected(out / 'copied', copied, field)

    repaired = replace(copied, **{field: dims})
    control, count = runner.generate_tm_from_spec(out / 'ordered', spec=ordered, **EP_DP_RANKED_JOB)
    expected = control.read_bytes()
    assert count == 15
    assert sha256(expected).hexdigest() == '0d8672554fd655a08f860a038e8f507c636f166e1cf1aeaa64f99962923a9f6f'
    if entry == 'run_htsim':
        result = runner.run_htsim(out / 'repaired', collective_spec=repaired, **EP_DP_RANKED_JOB, **RAIL_RUN)
        assert result.finished_flows == result.expected_flows == count
        matrix = out / 'repaired' / 'tm.cm'
    else:
        matrix, flows = runner.generate_tm_from_spec(out / 'repaired', spec=repaired, **EP_DP_RANKED_JOB)
        assert flows == count
    assert matrix.read_bytes() == expected


@pytest.mark.parametrize('field', ['domain_dims', 'placement_order'])
@pytest.mark.parametrize('container', [set, dict.fromkeys, iter], ids=['set', 'mapping', 'iterator'])
@pytest.mark.parametrize('entry', ['generate_tm_from_spec', pytest.param('run_htsim', marks=native)])
def test_ranked_runner_rejects_non_sequence_dims_before_flows(tmp_path, field, container, entry):
    check_ranked_dimension_copy(tmp_path, field, container, entry)


def test_repairing_domain_dims_keeps_unordered_placement_invalid(tmp_path):
    original = replace(ring_spec(), domain_dims={'EP', 'DP'}, placement_order={'EP', 'DP'})
    repaired = replace(original, domain_dims=('EP', 'DP'))
    assert_ranked_dims_rejected(tmp_path / 'partial', repaired, 'placement_order')


@pytest.mark.parametrize('entry', ['generate_tm_from_spec', pytest.param('run_htsim', marks=native)])
def test_ranked_matrix_dimension_order_across_hash_seeds(tmp_path, entry):
    script = """\
from pathlib import Path
import sys
sys.path.insert(0, 'tests')
from test_ranked_ring_input import check_ranked_dimension_copy

for field in ('domain_dims', 'placement_order'):
    check_ranked_dimension_copy(Path(sys.argv[1]) / field, field, set, sys.argv[2])
"""
    matrices = []
    for seed in ('1', '2'):
        out = tmp_path / seed
        subprocess.run([sys.executable, '-c', script, str(out), entry], cwd=runner.REPO_ROOT,
                       env=os.environ | {'PYTHONHASHSEED': seed}, check=True)
        for field in ('domain_dims', 'placement_order'):
            matrices.append((out / field / 'repaired' / 'tm.cm').read_bytes())
    assert len(set(matrices)) == 1


@pytest.mark.parametrize('field', ['domain_dims', 'placement_order'])
def test_ranked_config_and_scenario_reject_duplicate_dims(tmp_path, field):
    fields = collective(rank_tensor_bytes=[1, 2]) | {field: ['EP', 'EP']}
    explicit = fields | dict(participant_ranks=(0, 2))
    with pytest.raises(ValueError, match=field):
        CollectiveConfig(**explicit)
    with pytest.raises(ValueError, match='mutually exclusive'):
        CollectiveConfig(**(explicit | dict(tensor_bytes=1024)))
    for group in (explicit, fields):
        for profile in (None, 'h200_rail'):
            with pytest.raises(ValueError, match=field):
                scenario(tmp_path, group, scenario_profile=profile)


@pytest.mark.parametrize('field', ['domain_dims', 'placement_order'])
@pytest.mark.parametrize('source', ['spec', 'flags'])
@pytest.mark.parametrize('conflict', [False, True], ids=['ranked', 'competing-operands'])
def test_ranked_cli_operand_conflict_precedes_duplicate_dims(tmp_path, capsys, forbid_launch, field, source, conflict):
    out = tmp_path / 'out'
    dims = {'domain_dims': ['EP'], 'placement_order': ['EP'], field: ['EP', 'EP']}
    if source == 'spec':
        spec = scenario(out, collective(rank_tensor_bytes=[1, 2], participant_ranks=(0, 2))).to_runner_spec()
        spec['collective'].update(dims)
        if conflict:
            spec['collective']['tensor_bytes'] = 1024
        path = tmp_path / 'spec.json'
        path.write_text(json.dumps(spec))
        args = ['--spec', str(path)]
    else:
        args = ['--collective-type', 'allgather', '--allgather-model', 'nccl_ring', '--nchannels', '2',
                '--nodes', '4', '--gpus-per-server', '2', '--tp', '1', '--ep', '4', '--topology', 'rail',
                '--spines', '8', '--servers-per-tor', '16', '--participant-ranks', '0,2', '--rank-tensor-bytes', '[1,2]',
                '--domain-dims', ','.join(dims['domain_dims']), '--placement-order', ','.join(dims['placement_order'])]
        if conflict:
            args.extend(['--tensor-bytes', '1024'])
    assert runner.main([*args, '--out-dir', str(out), '--no-build']) == 2
    expected = 'mutually exclusive' if conflict else f'collective.{field} must not contain duplicates'
    assert expected in capsys.readouterr().err
    assert not out.exists()


@pytest.fixture
def ep_dp_runner_spec(tmp_path):
    fields = collective(rank_tensor_bytes=[1, 2, 3, 4]) | dict(domain_dims=['EP', 'DP'], placement_order=['EP', 'DP'])
    return scenario(tmp_path / 'out', fields, parallelism=dict(ep=2, dp=2)).to_runner_spec()


@pytest.mark.parametrize('field', ['domain_dims', 'placement_order'])
@pytest.mark.parametrize('value,flat_dims', [(['EP,DP'], None), (['EP', '', 'DP'], None), ([], None),
                                            (1, None), (None, None), (None, ['DP', 'EP'])],
                         ids=['embedded-comma', 'empty-element', 'empty-array', 'integer', 'null', 'null-with-alias'])
def test_ranked_cli_rejects_malformed_json_dims(tmp_path, ep_dp_runner_spec, field, value, flat_dims):
    ep_dp_runner_spec['collective'][field] = value
    if flat_dims is not None:
        ep_dp_runner_spec[field] = flat_dims
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(ep_dp_runner_spec))
    out = tmp_path / 'out'
    run = subprocess.run([sys.executable, str(runner.REPO_ROOT / 'htsim_runner.py'), '--spec', str(path),
                          '--out-dir', str(out), '--no-build'], capture_output=True, text=True)
    assert run.returncode == 2, run.stderr
    assert f'collective.{field}' in run.stderr and 'Traceback' not in run.stderr
    assert not out.exists()


@pytest.mark.parametrize('flag', ['--domain-dims', '--placement-order'])
@pytest.mark.parametrize('value', ['', ' '], ids=['empty', 'space'])
def test_ranked_cli_rejects_blank_dim_override(tmp_path, ep_dp_runner_spec, capsys, flag, value):
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(ep_dp_runner_spec))
    out = tmp_path / 'out'
    assert runner.main(['--spec', str(path), '--out-dir', str(out), '--no-build', flag, value]) == 2
    stderr = capsys.readouterr().err
    field = flag[2:].replace('-', '_')
    assert f'collective.{field}' in stderr and 'Traceback' not in stderr
    assert not out.exists()


@pytest.mark.parametrize('field', ['domain_dims', 'placement_order'])
@pytest.mark.parametrize('conflict', ['saved-scalar', 'cli-scalar', 'cli-ranked'])
def test_ranked_cli_operand_conflict_precedes_null_dim(tmp_path, ep_dp_runner_spec, capsys, field, conflict):
    ep_dp_runner_spec['collective'][field] = None
    ep_dp_runner_spec[field] = ['DP', 'EP']
    flags = []
    expected = 'mutually exclusive'
    if conflict == 'saved-scalar':
        ep_dp_runner_spec['collective']['tensor_bytes'] = 1024
    elif conflict == 'cli-scalar':
        flags = ['--tensor-bytes', '1024']
    else:
        flags = ['--rank-tensor-bytes', '[1,2,3,4]']
        expected = '--spec and --rank-tensor-bytes are mutually exclusive'
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(ep_dp_runner_spec))
    out = tmp_path / 'out'
    assert runner.main(['--spec', str(path), '--out-dir', str(out), '--no-build', *flags]) == 2
    stderr = capsys.readouterr().err
    assert expected in stderr and 'Traceback' not in stderr
    assert not out.exists()


def test_ranked_cli_reports_absent_domain_as_missing(tmp_path, ep_dp_runner_spec, capsys):
    del ep_dp_runner_spec['collective']['domain_dims']
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(ep_dp_runner_spec))
    out = tmp_path / 'out'
    assert runner.main(['--spec', str(path), '--out-dir', str(out), '--no-build']) == 2
    assert "missing required fields: ['domain_dims']" in capsys.readouterr().err
    assert not out.exists()


@native
@pytest.mark.parametrize('flag', ['--domain-dims', '--placement-order'])
def test_ranked_json_dims_alias_and_cli_override(tmp_path, ep_dp_runner_spec, capsys, flag):
    field = flag[2:].replace('-', '_')
    path = tmp_path / 'spec.json'

    def matrix(label, *flags):
        path.write_text(json.dumps(ep_dp_runner_spec))
        out = tmp_path / label
        assert runner.main(['--spec', str(path), '--out-dir', str(out), '--no-build', *flags]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result['expected_flows'] == result['finished_flows'] == 21
        return (out / 'tm.cm').read_bytes()

    original = matrix('original')
    override = [flag, 'EP,DP']
    ep_dp_runner_spec['collective'][field] = ['EP,DP']
    assert matrix('override-malformed-array', *override) == original

    ep_dp_runner_spec['collective'][field] = ['DP', 'EP']
    reversed_order = matrix('reversed')
    assert reversed_order != original
    assert matrix('override-reversed', *override) == original
    ep_dp_runner_spec[field] = ep_dp_runner_spec['collective'].pop(field)
    assert matrix('flat-only') == reversed_order
    ep_dp_runner_spec['collective'][field] = None
    assert matrix('override-null', *override) == original


@pytest.mark.parametrize('gpus,ranks,rows,nchannels', [(2, (0, 2), [1, 2], 2), (8, None, [1, 2] * 8, 16)],
                         ids=['explicit-ep4', 'implicit-stock-ep16'])
def test_duplicate_ranked_domain_cannot_select_ring_record(gpus, ranks, rows, nchannels):
    from collective_sim_core import scenario_profiles
    from collective_sim_core.schema import _ranked_profile_layout_fits

    parallelism = ParallelismConfig(ep=2 * gpus)
    c = CollectiveConfig(**(collective(rank_tensor_bytes=rows, participant_ranks=ranks) | dict(nchannels=nchannels)))
    lookup = dict(gpus_per_server=gpus, collective=c, parallelism=parallelism)
    assert _ranked_profile_layout_fits(**lookup)
    if ranks is None:
        assert scenario_profiles.resolve_ring_tuning_record('h200_rail', **lookup) is not None
    object.__setattr__(c, 'domain_dims', ('EP', 'EP'))
    with patch.object(scenario_profiles, 'first_domain_group', side_effect=AssertionError('enumerated group')) as first:
        assert not _ranked_profile_layout_fits(**lookup)
        assert scenario_profiles.resolve_ring_tuning_record('h200_rail', **lookup) is None
        first.assert_not_called()
    if ranks is None:
        with pytest.raises(ValueError, match='domain_dims'):
            c.validate_payload(parallelism)


@native
def test_explicit_ranked_group_accepts_ep_shorthand(tmp_path, capsys):
    spec = ring_spec(nchannels=2, participant_ranks=(0, 2))
    path, count = runner.generate_tm_from_spec(tmp_path / 'matrix', spec=spec, rank_tensor_bytes=[1, 2], **EP4_JOB)
    run = runner.run_htsim(tmp_path / 'run', collective_spec=spec, rank_tensor_bytes=[1, 2], **EP4_JOB, **RAIL_RUN)
    assert path.read_bytes() == (tmp_path / 'run' / 'tm.cm').read_bytes()
    assert count == run.expected_flows == run.finished_flows == 3
    assert run.makespan_us == 2.6496
    replay = scenario(tmp_path / 'cli', collective(rank_tensor_bytes=[1, 2], participant_ranks=(0, 2)))
    replay.validate()
    saved = replay.to_runner_spec()
    assert saved['collective']['domain_dims'] == saved['collective']['placement_order'] == ['EP']
    spec_path = tmp_path / 'spec.json'
    spec_path.write_text(json.dumps(saved))
    assert runner.main(['--spec', str(spec_path), '--no-build']) == 0
    raw = json.loads(capsys.readouterr().out)
    assert raw['expected_flows'] == raw['finished_flows'] == count
    assert (tmp_path / 'cli' / 'tm.cm').read_bytes() == path.read_bytes()


def test_ranked_matrix_selects_the_source_nic(tmp_path):
    spec = ring_spec(nchannels=2, participant_ranks=(1, 2))
    matrices = []
    for rail, edges in [('sender_gpu', [(1, 2), (2, 1), (2, 1)]), ('receiver_gpu', [(0, 2), (3, 1), (3, 1)])]:
        path, count = runner.generate_tm_from_spec(tmp_path / rail, spec=spec, rank_tensor_bytes=[1, 2],
                                                   rail_selection=rail, **EP4_JOB)
        flows, _ = read_matrix(path)
        assert count == 3 and [(f['src'], f['dst']) for f in flows] == edges
        matrices.append(path.read_bytes())
    assert matrices[0] != matrices[1]


@pytest.mark.parametrize('payload,error', [({'rank_tensor_bytes': [1, 2]}, 'rail_selection'),
    ({'tensor_bytes': 1}, 'rail_selection'), ({'tensor_bytes': 1024}, 'rail_selection'),
    ({'rank_tensor_bytes': [1, 2], 'tensor_bytes': 1024}, 'mutually exclusive')],
    ids=['ranked', 'scalar-byte', 'scalar-kib', 'competing-operands'])
def test_matrix_rejects_invalid_rail_before_flows(tmp_path, payload, error):
    spec = ring_spec(nchannels=2, participant_ranks=(1, 2))
    out = tmp_path / 'out'
    with (patch.object(runner, '_iter_coords') as coords, patch.object(runner, '_collective_flows') as flows):
        with pytest.raises(ValueError, match=error):
            runner.generate_tm_from_spec(out, spec=spec, rail_selection='receiver_gup', **EP4_JOB, **payload)
        flows.assert_not_called()
        coords.assert_not_called()
    assert not out.exists()


def test_matrix_writer_rejects_invalid_rail_before_creating_directory(tmp_path):
    out = tmp_path / 'out'
    with pytest.raises(ValueError, match='rail_selection'):
        runner._write_matrix(out, 4, 2, 'receiver_gup', [], [])
    assert not out.exists()


def test_explicit_ranked_matrix_skips_job_enumeration(tmp_path):
    spec = replace(ring_spec(nchannels=2, participant_ranks=(0, 8)), placement_order=('EP', 'DP'))
    with (patch.object(runner, '_iter_coords', side_effect=AssertionError('enumerated coordinates')) as coords,
          patch.object(runner, '_groups_for_domain', side_effect=AssertionError('enumerated groups')) as groups):
        for nodes in (128, 2**28):
            job = EP4_JOB | dict(nodes=nodes, servers=nodes // 8, gpus_per_server=8, dp=nodes // 8, ep=8)
            path, count = runner.generate_tm_from_spec(tmp_path / str(nodes), spec=spec, rank_tensor_bytes=[1, 2], **job)
            assert count == 3
            header, body = path.read_bytes().split(b'\n', 1)
            assert header == f'Nodes {nodes}'.encode()
            assert body == (b'Connections 3\nTriggers 0\n'
                            b'0->8 id 1 start 0 size 1\n8->0 id 2 start 0 size 1\n8->0 id 3 start 0 size 1\n')
        coords.assert_not_called()
        groups.assert_not_called()


def test_implicit_ranked_matrix_preserves_both_ep_groups(tmp_path):
    spec = replace(ring_spec(nchannels=2, participant_ranks=()), placement_order=('DP', 'EP'))
    job = EP4_JOB | dict(nodes=16, servers=2, gpus_per_server=8, dp=2, ep=8)
    ranked, count = runner.generate_tm_from_spec(tmp_path / 'ranked', spec=spec, rank_tensor_bytes=[1] * 8, **job)
    scalar, _ = runner.generate_tm_from_spec(tmp_path / 'scalar', spec=spec, tensor_bytes=1, **job)
    assert ranked.read_bytes() == scalar.read_bytes()
    flows, _ = read_matrix(ranked)
    assert count == len(flows) == 112
    assert Counter((f['src'] % 2, f['dst'] % 2) for f in flows) == {(0, 0): 56, (1, 1): 56}


def test_ranked_matrix_rejects_row_count_before_coordinates(tmp_path):
    job = EP4_JOB | dict(nodes=2**30, ep=2**30, servers=2**27, gpus_per_server=8)
    with patch.object(runner, '_iter_coords', side_effect=AssertionError('enumerated coordinates')) as coords:
        with pytest.raises(ValueError, match='2 entries for 1073741824 participants'):
            runner.generate_tm_from_spec(tmp_path, spec=ring_spec(), rank_tensor_bytes=[0, 1], **job)
        coords.assert_not_called()
    assert not (tmp_path / 'tm.cm').exists()


def test_ranked_matrix_rejects_node_overflow_before_coordinates(tmp_path):
    job = EP4_JOB | dict(nodes=2**31, servers=2**28, gpus_per_server=8, dp=2**30, ep=2)
    spec = replace(ring_spec(nchannels=2), placement_order=('EP', 'DP'))
    with patch.object(runner, '_iter_coords', side_effect=AssertionError('enumerated coordinates')) as coords:
        with pytest.raises(ValueError, match=r'^traffic matrix requires nodes in 1\.\.2147483647, got 2147483648$'):
            runner.generate_tm_from_spec(tmp_path, spec=spec, rank_tensor_bytes=[0, 1], **job)
        coords.assert_not_called()
    assert not (tmp_path / 'tm.cm').exists()


def test_ranked_matrix_keeps_four_rank_traffic(tmp_path):
    from hashlib import sha256

    path, flows = runner.generate_tm_from_spec(tmp_path, spec=ring_spec(nchannels=2),
                                              rank_tensor_bytes=[1, 2, 0, 4], **EP4_JOB)
    assert flows == 15
    assert sha256(path.read_bytes()).hexdigest() == '0fda79d07a83a63127440a51c7be198a7a2ec2a75a3b53f385d49cb27711f25b'


@pytest.mark.parametrize('dp', [4, 2**28])
def test_group_diagnostics_require_all_active_placement_dims(dp):
    from collective_sim_core import layout

    c = CollectiveConfig(kind='allgather', domain_dims=('EP',), placement_order=('CP', 'EP'),
                         rank_tensor_bytes=[[8192, 32, 32]] * 2, nchannels=2)
    sc = Scenario(ClusterConfig(dp // 2, 8), ParallelismConfig(cp=2, ep=2, dp=dp),
                  collective=c, ring_tuning_record=UNUSABLE)
    with (patch.object(layout, 'first_domain_group', side_effect=AssertionError('enumerated first group')) as first,
          patch.object(layout, 'domain_groups', side_effect=AssertionError('enumerated domain groups')) as groups):
        with pytest.raises(ValueError, match='dimension DP .* is not in placement_order'):
            sc.validate()
        assert sc.allgather_group_diagnostics()['protocol_source'] == 'tuning_record'
        first.assert_not_called()
        groups.assert_not_called()


@pytest.mark.filterwarnings('error')
def test_ranked_uint8_layout_matches_python_counts(tmp_path):
    np = pytest.importorskip('numpy')
    fields = collective(rank_tensor_bytes=[1] * 256) | dict(domain_dims=['EP', 'DP'], placement_order=['EP', 'DP'])

    def make_case(count):
        return scenario(tmp_path, fields, servers=count(32), gpus=count(8),
                        parallelism=dict(tp=count(1), cp=count(1), ep=count(16), dp=count(16)))

    sc = make_case(np.uint8)
    sc.validate()
    exported = sc.to_runner_spec()
    assert json.loads(json.dumps(exported)) == exported == make_case(int).to_runner_spec()
    assert exported['job']['nodes'] == 256


@pytest.mark.filterwarnings('error')
def test_runner_widens_ranked_job_counts_before_multiplication(tmp_path):
    np = pytest.importorskip('numpy')
    job = dict(nodes=np.uint16(256), servers=np.uint8(32), gpus_per_server=np.uint8(8), tp=np.uint8(1),
               cp=np.uint8(1), dp=np.uint8(16), ep=np.uint8(16), seed=0)
    ring = replace(ring_spec(), domain_dims=('EP', 'DP'), placement_order=('EP', 'DP'))
    rows = [0] * 256
    path, flows = runner.generate_tm_from_spec(tmp_path / 'matrix', spec=ring, rank_tensor_bytes=rows, **job)
    result = runner.run_htsim(tmp_path / 'run', collective_spec=ring, rank_tensor_bytes=rows, **job, **RAIL_RUN)
    assert flows == result.finished_flows == result.expected_flows == 0
    assert path.read_bytes() == (tmp_path / 'run' / 'tm.cm').read_bytes()
    assert path.read_text().splitlines()[:2] == ['Nodes 256', 'Connections 0']


@pytest.mark.filterwarnings('error::RuntimeWarning')
@pytest.mark.parametrize('rail', ['sender_gpu', 'receiver_gpu'])
def test_ranked_matrix_matches_python_counts_on_each_rail(tmp_path, rail):
    from hashlib import sha256

    np = pytest.importorskip('numpy')
    job = dict(nodes=np.uint16(264), servers=np.uint8(33), gpus_per_server=np.uint8(8), tp=np.uint8(1),
               cp=np.uint8(1), dp=np.uint8(1), ep=np.uint16(264), seed=0)
    spec = ring_spec(nchannels=2, participant_ranks=(0, 256))
    args = dict(spec=spec, rank_tensor_bytes=[1, 2], rail_selection=rail)
    reference, py_flows = runner.generate_tm_from_spec(tmp_path / 'python', **args, **{k: int(v) for k, v in job.items()})
    path, flows = runner.generate_tm_from_spec(tmp_path / 'numpy', **args, **job)
    assert flows == py_flows == 3
    matrix = path.read_bytes()
    assert matrix == reference.read_bytes()
    if rail == 'receiver_gpu':
        assert sha256(matrix).hexdigest() == '72b1d71d628fecbec954ad8458fca1da5605e2fdb1e3b876f84d2715393ddf63'


@native
def test_ranked_int64_replay_matches_python_prediction(tmp_path):
    np = pytest.importorskip('numpy')
    fields = collective(rank_tensor_bytes=[1, 2, 0, 4])
    replay = scenario(tmp_path / 'numpy', fields, parallelism=dict(ep=np.int64(4)))
    replay.validate()
    assert json.loads(json.dumps(replay.to_runner_spec()))['parallel']['ep'] == 4
    predicted = predict_collective_time(replay)
    reference = predict_collective_time(scenario(tmp_path / 'python', fields, parallelism=dict(ep=4)))
    assert predicted['predicted_time_ms'] == reference['predicted_time_ms'] > 0
    raw = predicted['raw_runner_payload']
    assert raw['finished_flows'] == raw['expected_flows'] > 0


def test_ranked_layout_rejects_non_integer_counts(tmp_path):
    from test_all_to_allv import ShiftedInt

    np = pytest.importorskip('numpy')
    fields = collective(rank_tensor_bytes=[1] * 4)
    for invalid in (True, np.bool_(True), np.float64(4.0), ShiftedInt(4)):
        with pytest.raises(ValueError, match='ep must be a positive integer'):
            scenario(tmp_path, fields, parallelism=dict(ep=invalid)).validate()
        with pytest.raises(ValueError, match='gpus_per_server must be a positive integer'):
            scenario(tmp_path, fields, servers=1, gpus=invalid, parallelism=dict(ep=4)).validate()


@pytest.mark.parametrize('profile', [None, 'h200_rail'])
def test_ranked_null_domain_requires_explicit_dimensions(tmp_path, profile):
    fields = collective(rank_tensor_bytes=[1] * 8) | dict(domain_dims=None)
    with pytest.raises(ValueError, match=r'^collective\.domain_dims must be explicitly provided and non-empty$'):
        scenario(tmp_path, fields, servers=1, gpus=8, parallelism=dict(ep=8), scenario_profile=profile).validate()


@pytest.mark.parametrize('nested,error', [
    (None, "missing required fields: ['tensor_bytes']"),
    (dict(tensor_bytes=None, rank_tensor_bytes=None, plan=None), 'missing operand'),
])
def test_cli_missing_payload_diagnostic(tmp_path, capsys, nested, error):
    flat = dict(topology=dict(type='rail', spines=4, servers_per_tor=4), nodes=4, servers=2, gpus_per_server=2,
                tp=1, ep=4, domain_dims='EP', placement_order='EP', collective_type='allgather', collective=nested)
    path = tmp_path / 'missing.json'
    path.write_text(json.dumps(flat))
    assert runner.main(['--spec', str(path)]) == 2
    stderr = capsys.readouterr().err
    assert error in stderr and 'Traceback' not in stderr

"""Host schedule, trigger graph, and CPU prices of grouped NCCL ring all-gathers."""
import array
import collections.abc
import copy
import csv
import json
import os
import pickle
import shutil
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import htsim_runner as runner
from collective_sim_core import (
    Scenario,
    get_scenario_profile_builder,
    predict_collective_time,
    register_scenario_profile,
    scenario_profile_h100_rail,
    scenario_profile_h200_rail,
    scenario_profile_h800_rail,
)
from collective_sim_core.allgather_plan import channel_work, plan_allgather
from collective_sim_core.scenario_profiles import (
    _RING_ALLGATHER_RECORDS,
    _SCENARIO_PROFILE_REGISTRY,
    intra_h200_nvlink,
    network_h200_ib,
    resolve_ring_tuning_record,
    ring_allgather_record,
    scenario_template,
    topology_rail_optimized,
)
from collective_sim_core.schema import (
    ClusterConfig,
    CollectiveConfig,
    IntraServerConfig,
    NetworkConfig,
    ParallelismConfig,
    RunnerConfig,
    TopologyConfig,
)


def data(payload, n=16, servers=2, profile='h200_rail', **collective):
    return dict(scenario_profile=profile, cluster=dict(servers=servers, gpus_per_server=n//servers),
                parallelism=dict(ep=n), collective=dict(kind='allgather', tensor_bytes=payload, nchannels=16,
                    domain_dims=['EP'], placement_order=['EP']) | collective)


def task_plan(sizes, n=16, profile='h200_rail', channels=16):
    record = ring_allgather_record(profile, n, n//8, channels)
    tasks = plan_allgather(sizes, n, channels, record)
    assert sorted((t.issue_index, sum(t.stripes)) for t in tasks) == list(enumerate(sizes))
    assert all(t.first_channel + len(t.stripes) <= channels and min(t.stripes) > 0 for t in tasks)
    return tasks


def limits(tasks):
    return [(t.protocol, t.first_channel, t.first_channel + len(t.stripes) - 1) for t in tasks]


def test_every_recorded_rank_zero_invocation():
    # Extract of the measurement and kernel_sweep invocations in ticket 33's combined report,
    # SHA-256 f4cbdb7efce47b4f53a55dfa172de404b21658057b0ccb889401576d1b639670.
    counts = Counter()
    with (REPO/'tests/fixtures/ep_dispatch_ring_records.csv').open() as f:
        for row in csv.DictReader(f):
            n = int(row['ranks'])
            sizes, expected = [], []
            for name in ('topk_weights', 'topk_ids', 'hidden_states'):
                size, protocol, channels = row[name].split(':')
                sizes.append(int(size))
                expected.append((protocol.lower(), *map(int, channels.split('-'))))
            tasks = task_plan([sizes[2], *sizes[:2]], n)
            assert [t.issue_index for t in tasks] == [1, 2, 0]
            assert [(p.lower(), lo, hi) for p, lo, hi in limits(tasks)] == expected, row
            counts[n] += 1
    assert counts == {16: 30, 32: 30}


@pytest.mark.parametrize('n,rows', [(16,20), (32,10)])
def test_record_and_ll_only_separate(n, rows):
    sizes = [b*rows for b in (8192,24,48)]
    for profile, expected, hi in [('h200_rail','tuning_record',13), (None,'ll_only',15)]:
        sc = Scenario.from_dict(data(sizes, n, n//8, profile))
        assert sc.allgather_group_diagnostics()['protocol_source'] == expected
        assert limits(plan_allgather(sizes,n,16,sc.ring_tuning_record)) == [
            ('LL',0,0), ('LL',0,0), ('Simple' if profile else 'LL',0,hi)]


def test_768_row_stripes_and_channel_totals():
    sizes = [b*768 for b in (8192,24,48)]
    recorded = task_plan(sizes)
    assert [t.stripes for t in recorded] == [(18432,), (36864,), tuple(2048*c for c in [91]+[199]*14+[195])]
    assert [sum(items) for items in channel_work(recorded,16)] == [241664]+[199*2048]*14+[195*2048]
    assert sum(channel_work(task_plan(sizes,profile=None),16)[0]) == 396800


def test_order_runs_and_partitions():
    assert [t.issue_index for t in task_plan([8256,8200])] == [0,1]
    assert [t.issue_index for t in task_plan([8192,48,24])] == [1,2,0]
    # 40,000 and 159,999 select Simple as a run. At exactly 4x, the first run stays LL.
    assert [t.protocol for t in task_plan([40000,159999])] == ['Simple','Simple']
    assert [t.protocol for t in task_plan([40000,160000])] == ['LL','Simple']
    assert channel_work(task_plan([40000,160000]),16) != channel_work(task_plan([100000]*2),16)


def test_whole_group_latency_and_protocol_ties():
    assert limits(task_plan([100000]*2)) == [('Simple',0,6),('Simple',7,13)]
    tasks = task_plan([18022400,52800,105600])
    assert limits(tasks) == [('Simple',0,0),('Simple',0,0),('Simple',0,15)]
    assert sum(channel_work(tasks,16)[0]) == 1135296
    tie = dict(Simple=(1,100),LL128=(1,100),LL=(1,100))
    for first in ('LL','LL128','Simple'):
        assert {t.protocol for t in plan_allgather([4096]*2,16,16,tie)} == {first}
        tie[first] = (0,0)

    # On one channel the three tasks need three latency waves, including the
    # separate 160 kB run. Using its length (one) would select Simple.
    record = ring_allgather_record('h200_rail', 16, 2, 16)
    assert limits(plan_allgather([24, 48, 160000], 16, 1, record)) == [('LL', 0, 0)] * 3


@pytest.mark.parametrize('changes', [dict(tensor_bytes=b) for b in ([], [False], [True,2], [1.5], [0], [-1],
    [2**64], '32', [1,[2]], [[1],2], ['1'], {'1':2})] + [dict(kind='reducescatter'),
    dict(allgather_model='ring_steps'), dict(nchannels=65), dict(nchannels=0), dict(nchannels=True),
    dict(tensor_bytes=[1]*11)])
def test_public_and_raw_inputs_reject_before_output(tmp_path, changes):
    source = data([1,2]); raw = Scenario.from_dict(source).to_runner_spec()
    source['collective'].update(changes)
    with pytest.raises(ValueError):
        Scenario.from_dict(source)
    raw['collective'].update({('type' if k=='kind' else k):v for k,v in changes.items()})
    path = tmp_path/'input.json'; path.write_text(json.dumps(raw))
    assert runner.main(['--spec',str(path),'--out-dir',str(tmp_path/'out')]) == 2
    assert not (tmp_path/'out').exists()


@pytest.mark.parametrize('payload', [[1]*10, tuple(range(1,11))])
def test_one_plan_bound_and_flat_serialization(payload):
    spec = Scenario.from_dict(data(payload)).to_runner_spec()
    assert spec['collective']['tensor_bytes'] == list(payload)
    assert type(spec['collective']['tensor_bytes']) is list


@pytest.mark.parametrize('n,servers,profile,network_override,source,overrides', [
    (16,2,'h200_rail',None,'tuning_record',[]),
    (16,2,'h200_rail',{'linkspeed_mbps':400000},'tuning_record',[]),
    (16,2,'h200_rail',{'linkspeed_mbps':200000},'tuning_record',['network.cwnd','network.linkspeed_mbps']),
    (16,2,'h200_rail',{'linkspeed_mbps':200000,'cwnd':64},'tuning_record',['network.linkspeed_mbps']),
    (8,1,'h200_rail',None,'ll_only',[]),
    (16,2,None,None,'ll_only',[]),
    (16,2,'h800_rail',None,'ll_only',[])])
def test_profile_and_effective_overrides(n, servers, profile, network_override, source, overrides):
    source_data = data([1,2], n, servers, profile)
    if network_override:
        source_data['network'] = network_override
    sc = Scenario.from_dict(source_data)
    spec = sc.to_runner_spec()['collective']
    assert sc.allgather_group_diagnostics() == dict(protocol_source=source, overridden_hardware_fields=overrides)
    assert spec['protocol_source'] == source and spec['overridden_hardware_fields'] == overrides
    assert (spec['ring_tuning_record'] is not None) == (source == 'tuning_record')


@pytest.mark.parametrize('kind,payload', [('allgather',1), ('allgather',[1]), ('reducescatter',1)])
def test_protocol_only_describes_multi_tensor_plans(kind,payload):
    sc = Scenario.from_dict(data(payload,kind=kind))
    assert sc.allgather_group_diagnostics() == {}
    assert 'protocol_source' not in sc.to_runner_spec()['collective']


def flows(payload, n, servers, channels, exclude=True):
    spec = runner.CollectiveSpec('allgather',('EP',),('EP',),exclude,allgather_model='nccl_ring',
                                 nchannels=channels,nvlink_hop=(0,1))
    return runner._collective_flows(spec=spec,nodes=n,servers=servers,gpus_per_server=n//servers,
                                    tp=1,cp=1,ep=n,dp=1,seed=1,tensor_bytes=payload)


def test_cross_item_release_is_rank_and_channel_local():
    n = 16
    tasks = task_plan([8256,8200],profile=None)
    emitted, gates = flows([8256,8200],n,2,16)
    assert all(g.count == 2 for g in gates)
    offset = 0
    for items in channel_work(tasks,16):
        channel = emitted[offset:offset+len(items)*n*(n-1)]
        offset += len(channel)
        for step in range(len(items)*(n-1)):
            current = channel[step*n:(step+1)*n]
            assert {f.size for f in current} == {16 * ((items[step//(n-1)] + 7) // 8)}
            if step == 0:
                assert all(f.start == 0 and f.trigger is None for f in current)
                continue
            previous = channel[(step-1)*n:step*n]
            for i, f in enumerate(current):
                own, incoming = previous[i], previous[i-1]
                assert f.start is None and f.trigger == incoming.recv_done_trigger
                assert f.trigger == (own.send_start_trigger if own.intra_server_tx_ps is None else own.send_done_trigger)
    assert offset == len(emitted)


def test_local_egress_receives_only_the_current_framed_stripe():
    # The same sender has an unequal sequence of stripes on two channels.
    # Posting work for another channel here would duplicate it in htsim.
    emitted, _ = flows([3072, 7184, 3073], 8, 2, 2)
    assert {f.size for f in emitted if f.src == 1} == {6144, 14368, 6160}
    for f in emitted:
        assert f.intra_server_ps is None
        if f.src // 4 == f.dst // 4:
            assert (f.intra_server_lat_ps, f.intra_server_tx_ps) == (0, f.size * 1000)
        else:
            assert f.intra_server_lat_ps is f.intra_server_tx_ps is None


def test_legacy_one_server_steps():
    sizes = [8192,24,48]; n = 8
    emitted, gates = flows(sizes,n,1,16,exclude=False)
    tasks = task_plan(sizes,n,profile=None)
    offset = used = 0
    for items in channel_work(tasks,16):
        if not items:
            continue
        steps = len(items)*(n-1)
        barriers = gates[used:used+steps-1]
        assert all(g.count == n for g in barriers)
        for j in range(steps):
            step = emitted[offset+j*n:offset+(j+1)*n]
            assert all(f.size == items[j//(n-1)] and f.trigger == (barriers[j-1].id if j else None)
                       and f.send_done_trigger == (barriers[j].id if j+1 < steps else None) for f in step)
        used += steps-1; offset += steps*n
    assert len(gates) == used and len(emitted) == offset


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(),reason='needs htsim_ndp')
@pytest.mark.parametrize('n,servers,channels,size', [(4,2,2,8192), (4,2,247,1), (4,1,2,8192)])
def test_singleton_matches_scalar_traffic_and_price(tmp_path,n,servers,channels,size):
    results = []
    for label,payload in [('scalar',size),('singleton',[size])]:
        out = tmp_path/label; source = data(payload,n,servers,None)
        source['intra_server'] = {'model':'nvlink_analytic'}
        source['collective']['nchannels'] = channels
        result = predict_collective_time(dict(source,runner={'out_dir':str(out),'stop_on_finished':True}))
        raw = result['raw_runner_payload']; assert 'protocol_source' not in raw and 'protocol_source' not in result['assumptions']
        results.append(((out/'tm.cm').read_bytes(),result['predicted_time_ms'],raw['metrics']))
    assert results[0] == results[1] and results[0][1] > 0


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(),reason='needs htsim_ndp')
def test_one_server_analytic_price_and_metrics(tmp_path):
    sizes = [8192,24,48]; source = data(sizes,8,1)
    source['runner'] = dict(out_dir=str(tmp_path),stop_on_finished=True)
    result = predict_collective_time(source)
    assert result['breakdown']['network_ms'] == 0
    assumptions = result['assumptions']; raw = result['raw_runner_payload']
    assert assumptions['estimated_bytes_per_rank'] == 7*sum(sizes)
    assert assumptions['estimated_steps'] == 7*3
    assert result['predicted_time_ms'] == pytest.approx((21*0.5 + 7*sum(sizes)/360000)/1000)
    assert raw['metrics']['effective_GBps'] == pytest.approx(sum(sizes)/raw['makespan_s']/1e9)
    assert raw['protocol_source'] == assumptions['protocol_source'] == 'll_only'


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_one_server_legacy_price_is_the_completed_flow_makespan(tmp_path):
    results = []
    for index, payload in enumerate(([8192, 24, 48], [8192], 8192)):
        out = tmp_path / str(index)
        source = data(payload, 8, 1, None, exclude_intra_server=False)
        source['runner'] = dict(out_dir=str(out), stop_on_finished=True)
        result = predict_collective_time(source)
        raw = result['raw_runner_payload']
        assert result['assumptions']['intra_server_model'] == 'legacy_fabric'
        assert result['predicted_time_ms'] == raw['makespan_us'] / 1000 > 0
        results.append(((out/'tm.cm').read_bytes(), result['predicted_time_ms']))
    assert results[1] == results[2] and results[0] != results[1]


def _run_cli(spec_dict, extra_args, tmp_path, label, capsys):
    spec_path = tmp_path / f'{label}.json'
    out_dir = tmp_path / f'out_{label}'
    spec_path.write_text(json.dumps(spec_dict))
    rc = runner.main(['--spec', str(spec_path), '--no-build', '--out-dir', str(out_dir),
                      '--stop-on-finished', *extra_args])
    captured = capsys.readouterr()
    return rc, out_dir, captured.out, captured.err


def test_tuning_record_registry_is_isolated_from_spec_and_caller_mutation():
    sc = Scenario.from_dict(data([163840, 480, 960], 16, 2, 'h200_rail'))
    expected = {'LL': (23.3, 41.6), 'LL128': (0, 0), 'Simple': (70.0, 204.8)}
    assert sc.ring_tuning_record == expected
    spec = sc.to_runner_spec()
    spec['collective']['ring_tuning_record']['Simple'] = [0, 0]
    spec['collective']['ring_tuning_record']['LL'][0] = 999.0
    fetched = ring_allgather_record('h200_rail', 16, 2, 16)
    fetched['Simple'] = (0, 0)
    with pytest.raises(TypeError):
        _RING_ALLGATHER_RECORDS['h200_rail'][(16, 2, 16)]['Simple'] = (0, 0)

    fresh = Scenario.from_dict(data([163840, 480, 960], 16, 2, 'h200_rail'))
    assert sc.ring_tuning_record == expected
    assert fresh.ring_tuning_record == expected
    assert limits(plan_allgather([163840, 480, 960], 16, 16, fresh.ring_tuning_record)) == [
        ('LL', 0, 0), ('LL', 0, 0), ('Simple', 0, 13),
    ]


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
@pytest.mark.parametrize('n,servers', [(16, 2), (32, 4)])
def test_named_profile_builders_match_from_dict_and_distinguish_h800_ep32(tmp_path, n, servers):
    sizes = [163840, 480, 960]
    coll = CollectiveConfig(kind='allgather', tensor_bytes=sizes, domain_dims=('EP',),
                            placement_order=('EP',), allgather_model='nccl_ring', nchannels=16)
    par = ParallelismConfig(ep=n)
    from_dict_sc = Scenario.from_dict(dict(data(sizes, n, servers, 'h200_rail'),
                                           runner={'out_dir': str(tmp_path / 'dict'), 'stop_on_finished': True}))
    direct_sc = scenario_profile_h200_rail(servers=servers, collective=coll, parallelism=par,
                                           runner=RunnerConfig(out_dir=str(tmp_path / 'direct'), stop_on_finished=True))
    reg_sc = get_scenario_profile_builder('h200_rail')(
        servers=servers, collective=coll, parallelism=par,
        runner=RunnerConfig(out_dir=str(tmp_path / 'registry'), stop_on_finished=True))
    assert direct_sc.ring_tuning_record == reg_sc.ring_tuning_record == from_dict_sc.ring_tuning_record
    assert direct_sc.allgather_group_diagnostics() == reg_sc.allgather_group_diagnostics() == from_dict_sc.allgather_group_diagnostics()
    assert direct_sc.allgather_group_diagnostics() == {'protocol_source': 'tuning_record', 'overridden_hardware_fields': []}

    outs = [predict_collective_time(sc) for sc in (from_dict_sc, direct_sc, reg_sc)]
    tms = [(tmp_path / label / 'tm.cm').read_bytes() for label in ('dict', 'direct', 'registry')]
    assert tms[0] == tms[1] == tms[2]
    assert outs[0]['predicted_time_ms'] == outs[1]['predicted_time_ms'] == outs[2]['predicted_time_ms']
    assert outs[0]['assumptions']['protocol_source'] == outs[1]['assumptions']['protocol_source'] == 'tuning_record'

    h800_sc = scenario_profile_h800_rail(servers=servers, collective=coll, parallelism=par)
    assert h800_sc.ring_tuning_record is None
    source = 'unframed' if n == 32 else 'll_only'
    assert h800_sc.allgather_group_diagnostics() == {'protocol_source': source, 'overridden_hardware_fields': []}

    overridden = scenario_profile_h200_rail(
        servers=servers, collective=coll, parallelism=par,
        network=NetworkConfig(linkspeed_mbps=200_000, rail_selection='receiver_gpu'))
    assert overridden.allgather_group_diagnostics() == {
        'protocol_source': 'tuning_record',
        'overridden_hardware_fields': ['network.cwnd', 'network.linkspeed_mbps'],
    }


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_cli_overrides_resolve_effective_communicator_and_hardware_diagnostics(tmp_path, capsys):
    sizes = [163840, 480, 960]
    stock_c16 = Scenario.from_dict(data(sizes, 16, 2, 'h200_rail', nchannels=16)).to_runner_spec()
    stock_c8 = Scenario.from_dict(data(sizes, 16, 2, 'h200_rail', nchannels=8)).to_runner_spec()
    direct_one_srv = Scenario.from_dict(data(sizes, 16, 2, 'h200_rail', nchannels=16,
                                             participant_ranks=list(range(8)))).to_runner_spec()
    direct_one_srv_legacy = Scenario.from_dict(dict(
        data(sizes, 16, 2, 'h200_rail', nchannels=16, participant_ranks=list(range(8)), exclude_intra_server=False),
        intra_server={'model': 'legacy_fabric'},
    )).to_runner_spec()
    stock_c16_legacy = Scenario.from_dict(dict(
        data(sizes, 16, 2, 'h200_rail', nchannels=16, exclude_intra_server=False),
        intra_server={'model': 'legacy_fabric'},
    )).to_runner_spec()
    direct_200g_cwnd64 = Scenario.from_dict(dict(data(sizes, 16, 2, 'h200_rail', nchannels=16),
                                                 network={'linkspeed_mbps': 200_000, 'cwnd': 64})).to_runner_spec()
    direct_200g_cwnd32 = Scenario.from_dict(dict(data(sizes, 16, 2, 'h200_rail', nchannels=16),
                                                 network={'linkspeed_mbps': 200_000})).to_runner_spec()

    pairs = [
        ('c8_direct', stock_c8, [], 'c16_to_c8', stock_c16, ['--nchannels', '8'], 'll_only', []),
        ('c16_direct', stock_c16, [], 'c8_to_c16', stock_c8, ['--nchannels', '16'], 'tuning_record', []),
        ('one_srv_direct', direct_one_srv, [], 'one_srv_cli', stock_c16,
         ['--participant-ranks', '0,1,2,3,4,5,6,7'], 'll_only', []),
        ('one_srv_leg_direct', direct_one_srv_legacy, [], 'one_srv_leg_cli', stock_c16_legacy,
         ['--participant-ranks', '0,1,2,3,4,5,6,7'], 'll_only', ['intra_server.model']),
        ('hw_cwnd64_direct', direct_200g_cwnd64, [], 'hw_cwnd64_cli', stock_c16,
         ['--linkspeed-mbps', '200000'], 'tuning_record', ['network.linkspeed_mbps']),
        ('hw_cwnd32_direct', direct_200g_cwnd32, [], 'hw_cwnd32_cli', stock_c16,
         ['--linkspeed-mbps', '200000', '--cwnd', '32'], 'tuning_record', ['network.cwnd', 'network.linkspeed_mbps']),
    ]
    stock_makespan = None
    stock_tm = None
    for d_label, d_spec, d_args, o_label, o_spec, o_args, exp_proto, exp_overrides in pairs:
        rc_d, out_d, stdout_d, _ = _run_cli(d_spec, d_args, tmp_path, d_label, capsys)
        rc_o, out_o, stdout_o, _ = _run_cli(o_spec, o_args, tmp_path, o_label, capsys)
        assert rc_d == 0 and rc_o == 0
        res_d, res_o = json.loads(stdout_d), json.loads(stdout_o)
        assert res_d['protocol_source'] == res_o['protocol_source'] == exp_proto
        assert res_d['overridden_hardware_fields'] == res_o['overridden_hardware_fields'] == exp_overrides
        assert res_d['finished_flows'] == res_o['finished_flows'] == res_d['expected_flows'] > 0
        assert res_d['makespan_us'] == res_o['makespan_us']
        assert (out_d / 'tm.cm').read_bytes() == (out_o / 'tm.cm').read_bytes()
        if d_label == 'c16_direct':
            stock_makespan = res_d['makespan_us']
            stock_tm = (out_d / 'tm.cm').read_bytes()

    # Microsecond delay overrides: zero delay must be reported, stock-equal 0.8 us must not.
    for label, extra, exp_ov, differs_from_stock in (
        ('hop0', ['--hop-latency-us', '0'], ['topology.hop_latency_us'], True),
        ('sw0', ['--switch-latency-us', '0'], ['topology.switch_latency_us'], True),
        ('hop_stock', ['--hop-latency-us', '0.8'], [], False),
        ('sw_stock', ['--switch-latency-us', '0.8'], [], False),
    ):
        rc, _, stdout, _ = _run_cli(stock_c16, extra, tmp_path, label, capsys)
        assert rc == 0
        res = json.loads(stdout)
        assert res['protocol_source'] == 'tuning_record'
        assert res['overridden_hardware_fields'] == exp_ov
        assert (res['makespan_us'] != stock_makespan) is differs_from_stock

    # Restoring stock H200 NVLink via CLI on a legacy_fabric spec clears stale intra_server.model.
    rc_rest, out_rest, stdout_rest, _ = _run_cli(
        stock_c16_legacy, ['--nvlink_bw_GBps', '360', '--nvlink_latency_us', '0.5', '--exclude-intra-server'],
        tmp_path, 'restore_nvlink', capsys)
    assert rc_rest == 0
    res_rest = json.loads(stdout_rest)
    assert res_rest['protocol_source'] == 'tuning_record'
    assert res_rest['overridden_hardware_fields'] == []
    assert res_rest['makespan_us'] == stock_makespan
    assert (out_rest / 'tm.cm').read_bytes() == stock_tm

    # Spec carrying legacy profile metadata without scenario_profile rejects allgather binding/hardware
    # overrides before output, including C8 ll_only legacy exports, while permitting unrelated flags.
    profileless_c16 = dict(stock_c16)
    profileless_c16.pop('scenario_profile')
    profileless_c16.pop('scenario_profile_is_builtin', None)
    for idx, bad_args in enumerate((['--nchannels', '8'], ['--participant-ranks', '0,1,2,3,4,5,6,7'],
                                    ['--linkspeed-mbps', '200000'])):
        rc, out_bad, _, err = _run_cli(profileless_c16, bad_args, tmp_path, f'profileless_{idx}', capsys)
        assert rc == 2 and not out_bad.exists() and 'scenario_profile' in err

    rc_unrel, out_unrel, stdout_unrel, _ = _run_cli(
        profileless_c16, ['--allreduce-model', 'nccl_ring'], tmp_path, 'profileless_unrelated', capsys)
    assert rc_unrel == 0
    res_unrel = json.loads(stdout_unrel)
    assert res_unrel['protocol_source'] == 'tuning_record'
    assert res_unrel['overridden_hardware_fields'] == []
    assert res_unrel['makespan_us'] == stock_makespan
    assert (out_unrel / 'tm.cm').read_bytes() == stock_tm

    legacy_c8_ll_only = dict(stock_c8)
    legacy_c8_ll_only.pop('scenario_profile')
    legacy_c8_ll_only.pop('scenario_profile_is_builtin', None)
    assert legacy_c8_ll_only['collective']['protocol_source'] == 'll_only'
    assert legacy_c8_ll_only['collective']['ring_tuning_record'] is None
    rc_leg8, out_leg8, _, err_leg8 = _run_cli(legacy_c8_ll_only, ['--nchannels', '16'], tmp_path, 'legacy_c8', capsys)
    assert rc_leg8 == 2 and not out_leg8.exists() and 'scenario_profile' in err_leg8

    # Explicitly anonymous new specs (scenario_profile: null) allow overrides and remain ll_only.
    anon_c8 = Scenario.from_dict(data(sizes, 16, 2, None, nchannels=8)).to_runner_spec()
    assert 'scenario_profile' in anon_c8 and anon_c8['scenario_profile'] is None
    rc_anon, _, stdout_anon, _ = _run_cli(anon_c8, ['--nchannels', '16'], tmp_path, 'anon_c8_to_16', capsys)
    assert rc_anon == 0 and json.loads(stdout_anon)['protocol_source'] == 'll_only'


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_scalar_and_singleton_nchannels_zero_preserve_spec_channels_while_group_rejects(tmp_path, capsys):
    scalar_spec = Scenario.from_dict(data(163840, 16, 2, 'h200_rail', nchannels=16)).to_runner_spec()
    singleton_spec = Scenario.from_dict(data([163840], 16, 2, 'h200_rail', nchannels=16)).to_runner_spec()
    group_spec = Scenario.from_dict(data([163840, 480, 960], 16, 2, 'h200_rail', nchannels=16)).to_runner_spec()

    rc_base, out_base, stdout_base, _ = _run_cli(scalar_spec, [], tmp_path, 'scalar_base', capsys)
    rc_zero, out_zero, stdout_zero, _ = _run_cli(scalar_spec, ['--nchannels', '0'], tmp_path, 'scalar_zero', capsys)
    rc_sing, out_sing, stdout_sing, _ = _run_cli(singleton_spec, ['--nchannels', '0'], tmp_path, 'sing_zero', capsys)
    assert rc_base == rc_zero == rc_sing == 0
    res_base, res_zero, res_sing = map(json.loads, (stdout_base, stdout_zero, stdout_sing))
    assert res_base['finished_flows'] == res_zero['finished_flows'] == res_sing['finished_flows'] == 3840
    assert res_base['makespan_us'] == res_zero['makespan_us'] == res_sing['makespan_us']
    assert (out_base / 'tm.cm').read_bytes() == (out_zero / 'tm.cm').read_bytes() == (out_sing / 'tm.cm').read_bytes()

    rc_grp, out_grp, _, err_grp = _run_cli(group_spec, ['--nchannels', '0'], tmp_path, 'group_zero', capsys)
    assert rc_grp == 2 and not out_grp.exists() and '1..64' in err_grp


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_scalar_singleton_and_custom_profile_specs_reject_mismatched_gpus_per_server_before_sim(tmp_path):
    """Mismatched --gpus-per-server rejects scalar, singleton, grouped, and custom specs before simulation."""
    parts = list(range(8)) + list(range(16, 24))

    def build_spec(kind, payload, profile='h200_rail'):
        return Scenario.from_dict({
            'scenario_profile': profile,
            'cluster': {'servers': 4, 'gpus_per_server': 8},
            'parallelism': {'ep': 32},
            'collective': {
                'kind': kind,
                'tensor_bytes': payload,
                'domain_dims': ['EP'],
                'placement_order': ['EP'],
                'nchannels': 16,
                'participant_ranks': parts,
            },
        }).to_runner_spec()

    custom_name = 'f005_custom_h200_8gpu_test'
    register_scenario_profile(custom_name, scenario_profile_h200_rail, overwrite=True)
    try:
        cases = {
            'ag_scalar': (build_spec('allgather', 8192), 'h200_rail'),
            'rs_scalar': (build_spec('reducescatter', [8192]), 'h200_rail'),
            'ag_grouped': (build_spec('allgather', [24, 48, 8192]), 'h200_rail'),
            'custom_ag_scalar': (build_spec('allgather', 8192, profile=custom_name), custom_name),
        }
    finally:
        _SCENARIO_PROFILE_REGISTRY.pop(custom_name, None)

    env = dict(os.environ)
    env['PYTHONPATH'] = f"{REPO / 'python'}{os.pathsep}{env['PYTHONPATH']}" if env.get('PYTHONPATH') else str(REPO / 'python')

    def run_direct(label, spec_dict, servers, gpus_per_server):
        spec_path = tmp_path / f'{label}.json'
        out_dir = tmp_path / f'out_{label}'
        spec_path.write_text(json.dumps(spec_dict))
        proc = subprocess.run(
            [sys.executable, str(REPO / 'htsim_runner.py'), '--spec', str(spec_path), '--no-build',
             '--stop-on-finished', '--servers', str(servers), '--gpus-per-server', str(gpus_per_server),
             '--out-dir', str(out_dir)],
            capture_output=True, text=True, env=env, cwd=tmp_path,
        )
        return proc, out_dir

    for label, (spec_dict, pname) in cases.items():
        proc, out_dir = run_direct(f'bad_{label}', spec_dict, servers=2, gpus_per_server=16)
        assert proc.returncode == 2
        assert f"scenario profile {pname!r} describes servers with 8 GPUs; the cluster has 16" in proc.stderr
        assert not out_dir.exists()

    for label in ('ag_scalar', 'rs_scalar'):
        spec_dict, _ = cases[label]
        proc, out_dir = run_direct(f'ok_{label}', spec_dict, servers=4, gpus_per_server=8)
        assert proc.returncode == 0
        payload = json.loads(proc.stdout)
        assert (out_dir / 'tm.cm').is_file()
        assert payload['finished_flows'] == payload['expected_flows'] == 480
        assert payload['tm_total_bytes'] == 491_520
        assert payload['makespan_us'] == 12.6113
        assert 'protocol_source' not in payload
        assert 'overridden_hardware_fields' not in payload
        assert 'ring_tuning_record' not in payload


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_f011_to_f015_width_binding_export_integer_and_cwd_guards(tmp_path, monkeypatch, capsys):
    """Cover non-ring/collective width checks, dynamic custom & legacy C8 overrides, inactive records, fractional widths, and caller idmap.txt isolation."""
    parts_ep16 = list(range(8)) + list(range(16, 24))
    env = dict(os.environ)
    env['PYTHONPATH'] = f"{REPO / 'python'}{os.pathsep}{env['PYTHONPATH']}" if env.get('PYTHONPATH') else str(REPO / 'python')

    def run_cli_sub(label, spec_dict, extra_args=()):
        work_dir = tmp_path / label
        work_dir.mkdir(parents=True, exist_ok=True)
        spec_path = work_dir / 'spec.json'
        out_dir = work_dir / 'out'
        spec_path.write_text(json.dumps(spec_dict))
        proc = subprocess.run(
            [sys.executable, str(REPO / 'htsim_runner.py'), '--spec', str(spec_path), '--no-build',
             '--stop-on-finished', '--out-dir', str(out_dir), *extra_args],
            capture_output=True, text=True, env=env, cwd=work_dir,
        )
        return proc, out_dir

    def mk_spec(profile, *, servers=4, gpus_per_server=8, kind='allgather', payload=8192,
                domain='EP', placement=None, parallel=None, nchannels=16, model_key='allgather_model', model_val='nccl_ring',
                parts=None):
        par = parallel or {'ep': servers * gpus_per_server}
        coll = {
            'kind': kind,
            'tensor_bytes': payload,
            'domain_dims': [domain],
            'placement_order': placement or [domain],
            'nchannels': nchannels,
            model_key: model_val,
        }
        if parts is not None:
            coll['participant_ranks'] = parts
        return Scenario.from_dict({
            'scenario_profile': profile,
            'cluster': {'servers': servers, 'gpus_per_server': gpus_per_server},
            'parallelism': par,
            'collective': coll,
        }).to_runner_spec()

    # F011: built-in non-ring models and non-AG/RS collectives validate stock server width before output,
    # while valid 4x8 and anonymous 2x16 controls succeed.
    ag_h200 = mk_spec('h200_rail', parts=parts_ep16)
    rs_h200 = mk_spec('h200_rail', kind='reducescatter', payload=8192, model_key='reducescatter_model', parts=parts_ep16)
    ar_h200 = mk_spec('h200_rail', kind='allreduce', domain='TP', placement=['TP', 'DP'], parallel={'tp': 8, 'dp': 4},
                      model_key='allreduce_model', model_val='nccl_ring')
    a2a_h200 = mk_spec('h200_rail', kind='alltoall', model_key='alltoall_model', model_val='pairwise_steps')

    mismatch_jobs = (
        ('f011_ag_ring_steps_bad', ag_h200, ['--servers', '2', '--gpus-per-server', '16', '--allgather-model', 'ring_steps']),
        ('f011_ag_hier_bad', ag_h200, ['--servers', '2', '--gpus-per-server', '16', '--allgather-model', 'hierarchical']),
        ('f011_rs_ring_steps_bad', rs_h200, ['--servers', '2', '--gpus-per-server', '16', '--reducescatter-model', 'ring_steps']),
        ('f011_ar_bad', ar_h200, ['--servers', '2', '--gpus-per-server', '16']),
        ('f011_a2a_bad', a2a_h200, ['--servers', '2', '--gpus-per-server', '16']),
    )
    for label, spec_dict, cli_args in mismatch_jobs:
        proc, out_dir = run_cli_sub(label, spec_dict, cli_args)
        assert proc.returncode == 2 and not out_dir.exists()
        assert "scenario profile 'h200_rail' describes servers with 8 GPUs; the cluster has 16" in proc.stderr

    custom_hier_name = 'f011_custom_hier_8gpu'
    register_scenario_profile(custom_hier_name, scenario_profile_h200_rail, overwrite=True)
    try:
        custom_hier_spec = mk_spec(custom_hier_name, parts=parts_ep16)
    finally:
        _SCENARIO_PROFILE_REGISTRY.pop(custom_hier_name, None)
    proc_ch, out_ch = run_cli_sub('f011_custom_hier_bad', custom_hier_spec,
                                  ['--servers', '2', '--gpus-per-server', '16', '--allgather-model', 'hierarchical'])
    assert proc_ch.returncode == 2 and not out_ch.exists()
    assert f"scenario profile {custom_hier_name!r} describes servers with 8 GPUs; the cluster has 16" in proc_ch.stderr

    for label, spec_dict, cli_args in (
        ('f011_ag_ring_steps_ok', ag_h200, ['--allgather-model', 'ring_steps']),
        ('f011_ag_hier_ok', ag_h200, ['--allgather-model', 'hierarchical']),
        ('f011_rs_ring_steps_ok', rs_h200, ['--reducescatter-model', 'ring_steps']),
        ('f011_ar_ok', ar_h200, []),
        ('f011_a2a_ok', a2a_h200, []),
        ('f011_anon_a2a_2x16', mk_spec(None, servers=2, gpus_per_server=16, kind='alltoall',
                                       model_key='alltoall_model', model_val='pairwise_steps'), []),
    ):
        proc_ok, _ = run_cli_sub(label, spec_dict, cli_args)
        assert proc_ok.returncode == 0

    # F012: dynamic custom builder binding changes, missing scenario_profile_stock, and legacy C8 ll_only scalar overrides reject before output.
    dyn_name = 'f012_dynamic_width_custom'
    register_scenario_profile(
        dyn_name,
        lambda *, servers, collective, parallelism, network=None, runner=None: scenario_template(
            cluster=ClusterConfig(servers=servers, gpus_per_server=8 if servers == 4 else 16),
            topology=topology_rail_optimized(servers=servers, gpus_per_server=8 if servers == 4 else 16),
            collective=collective,
            parallelism=parallelism,
            network=network or NetworkConfig(linkspeed_mbps=400_000, q=64, cwnd=64),
            runner=runner,
            intra_server=intra_h200_nvlink(),
        ),
        overwrite=True,
    )
    try:
        dyn_spec_4x8 = mk_spec(dyn_name, servers=4, gpus_per_server=8)
        with pytest.raises(ValueError, match='describes servers with 16 GPUs; the cluster has 8'):
            Scenario.from_dict({
                'scenario_profile': dyn_name,
                'cluster': {'servers': 2, 'gpus_per_server': 8},
                'parallelism': {'ep': 16},
                'collective': {
                    'kind': 'allgather', 'tensor_bytes': 8192, 'domain_dims': ['EP'],
                    'placement_order': ['EP'], 'nchannels': 16, 'allgather_model': 'nccl_ring',
                },
            })
    finally:
        _SCENARIO_PROFILE_REGISTRY.pop(dyn_name, None)

    proc_dyn, out_dyn = run_cli_sub('f012_dyn_rebind', dyn_spec_4x8, ['--servers', '2', '--nodes', '16', '--ep', '16'])
    assert proc_dyn.returncode == 2 and not out_dyn.exists() and 'process-local' in proc_dyn.stderr

    no_stock = json.loads(json.dumps(custom_hier_spec))
    no_stock.pop('scenario_profile_stock', None)
    proc_ns, out_ns = run_cli_sub('f012_no_stock_bad', no_stock, ['--servers', '2', '--gpus-per-server', '16'])
    assert proc_ns.returncode == 2 and not out_ns.exists() and 'scenario_profile_stock' in proc_ns.stderr
    proc_ns2, out_ns2 = run_cli_sub('f012_no_stock_plain', no_stock)
    assert proc_ns2.returncode == 2 and not out_ns2.exists() and 'scenario_profile_stock' in proc_ns2.stderr

    named_c8_grouped = mk_spec('h200_rail', payload=[24, 48, 8192], nchannels=8, parts=parts_ep16)
    legacy_c8_grouped = json.loads(json.dumps(named_c8_grouped))
    legacy_c8_grouped.pop('scenario_profile', None)
    legacy_c8_grouped.pop('scenario_profile_is_builtin', None)
    assert legacy_c8_grouped['collective']['protocol_source'] == 'll_only'
    assert legacy_c8_grouped['collective']['ring_tuning_record'] is None
    proc_leg_sc, out_leg_sc = run_cli_sub('f012_legacy_c8_scalar', legacy_c8_grouped, ['--tensor-bytes', '8192'])
    assert proc_leg_sc.returncode == 2 and not out_leg_sc.exists() and 'scenario_profile' in proc_leg_sc.stderr
    proc_pos_c16, _ = run_cli_sub('f012_named_c8_to_c16_scalar', named_c8_grouped,
                                    ['--nchannels', '16', '--tensor-bytes', '8192'])
    assert proc_pos_c16.returncode == 0
    pos_payload = json.loads(proc_pos_c16.stdout)
    assert pos_payload['finished_flows'] == pos_payload['expected_flows'] == 480
    assert pos_payload['tm_total_bytes'] == 491_520
    assert pos_payload['makespan_us'] == 12.6113

    # F013: inactive ring_tuning_record never leaks into unrelated anonymous runner exports, while active scalar AG/RS retains it.
    explicit_record = resolve_ring_tuning_record(
        'h200_rail', gpus_per_server=8,
        collective=CollectiveConfig(kind='allgather', tensor_bytes=8192, domain_dims=('EP',),
                                    placement_order=('EP',), allgather_model='nccl_ring', nchannels=16),
        parallelism=ParallelismConfig(ep=16),
    )
    anon_ag_active = Scenario(
        cluster=ClusterConfig(servers=2, gpus_per_server=8),
        topology=topology_rail_optimized(servers=2, gpus_per_server=8),
        parallelism=ParallelismConfig(ep=16),
        collective=CollectiveConfig(kind='allgather', tensor_bytes=8192, domain_dims=('EP',),
                                    placement_order=('EP',), allgather_model='nccl_ring', nchannels=16),
        ring_tuning_record=explicit_record,
    )
    assert anon_ag_active.to_runner_spec()['scenario_profile'] is None
    assert anon_ag_active.to_runner_spec()['collective']['ring_tuning_record'] is not None

    anon_rs_active = replace(anon_ag_active, collective=replace(anon_ag_active.collective, kind='reducescatter',
                                                                reducescatter_model='nccl_ring'))
    assert anon_rs_active.to_runner_spec()['scenario_profile'] is None
    assert anon_rs_active.to_runner_spec()['collective']['ring_tuning_record'] is not None

    ar_coll = replace(anon_ag_active.collective, kind='allreduce', allreduce_model='nccl_ring')
    for inactive_coll in (
        ar_coll,
        replace(anon_ag_active.collective, kind='alltoall', alltoall_model='pairwise_steps'),
        replace(anon_ag_active.collective, kind='allgather', allgather_model='ring_steps'),
    ):
        inactive_spec = replace(anon_ag_active, collective=inactive_coll).to_runner_spec()
        assert 'scenario_profile' not in inactive_spec
        assert 'ring_tuning_record' not in inactive_spec['collective']

    ar_inactive_spec = replace(anon_ag_active, collective=ar_coll).to_runner_spec()
    ar_ctrl_spec = replace(anon_ag_active, ring_tuning_record=None, collective=ar_coll).to_runner_spec()
    proc_f013, _ = run_cli_sub('f013_ar_replay_as_ag', ar_inactive_spec, ['--collective-type', 'allgather', '--allgather-model', 'nccl_ring'])
    proc_ctrl, _ = run_cli_sub('f013_ar_replay_ctrl', ar_ctrl_spec, ['--collective-type', 'allgather', '--allgather-model', 'nccl_ring'])
    assert proc_f013.returncode == 0 and proc_ctrl.returncode == 0
    f013_payload, ctrl_payload = json.loads(proc_f013.stdout), json.loads(proc_ctrl.stdout)
    assert f013_payload['finished_flows'] == ctrl_payload['finished_flows'] == 3840
    assert f013_payload['tm_total_bytes'] == ctrl_payload['tm_total_bytes']
    assert f013_payload['makespan_us'] == ctrl_payload['makespan_us']

    # F014: fractional and boolean widths fail before out_dir creation.
    frac_custom = json.loads(json.dumps(custom_hier_spec))
    frac_custom['scenario_profile_stock']['gpus_per_server'] = 8.5
    frac_builtin = json.loads(json.dumps(ag_h200))
    frac_builtin['job'] = {'servers': 2, 'gpus_per_server': 8.5, 'nodes': 17}
    bool_builtin = json.loads(json.dumps(ag_h200))
    bool_builtin['job'] = {'servers': 4, 'gpus_per_server': True, 'nodes': 32}
    for label, spec_dict in (('f014_frac_stock', frac_custom), ('f014_frac_job', frac_builtin), ('f014_bool_job', bool_builtin)):
        proc_f, out_f = run_cli_sub(label, spec_dict)
        assert proc_f.returncode == 2 and not out_f.exists() and 'positive integer' in proc_f.stderr

    # F015: isolated caller CWD sentinel idmap.txt remains byte-identical across subprocess and in-process runs.
    sentinel_cwd = tmp_path / 'caller_sentinel'
    sentinel_cwd.mkdir(parents=True, exist_ok=True)
    sentinel_idmap = sentinel_cwd / 'idmap.txt'
    sentinel_bytes = b'f015_idmap_sentinel\n'
    sentinel_idmap.write_bytes(sentinel_bytes)
    monkeypatch.chdir(sentinel_cwd)
    sub_tmp = tmp_path / 'f015_inner_tmp'
    sub_tmp.mkdir(parents=True, exist_ok=True)
    test_scalar_singleton_and_custom_profile_specs_reject_mismatched_gpus_per_server_before_sim(sub_tmp)
    assert sentinel_idmap.read_bytes() == sentinel_bytes
    inproc_spec = sentinel_cwd / 'inproc_spec.json'
    inproc_spec.write_text(json.dumps(anon_ag_active.to_runner_spec()))
    rc_inproc = runner.main(['--spec', str(inproc_spec), '--no-build', '--stop-on-finished', '--out-dir', 'rel_f015_out'])
    capsys.readouterr()
    assert rc_inproc == 0
    assert (sentinel_cwd / 'rel_f015_out' / 'idmap.txt').is_file()
    assert sentinel_idmap.read_bytes() == sentinel_bytes


def test_runner_nchannels_help_distinguishes_scalar_and_grouped_payloads(capsys):
    with pytest.raises(SystemExit) as exc:
        runner.main(['--help'])
    assert exc.value.code == 0
    help_text = ' '.join(capsys.readouterr().out.split()).replace('one- element', 'one-element')
    assert 'Without a tuning record, scalar and one-element payloads split evenly across channels.' in help_text
    assert 'With a record, cross-server ring allgather/reducescatter uses the planned channels.' in help_text
    assert 'For grouped allgather vectors of two or more tensors, nchannels is the pool of available channels' in help_text
    assert 'unused channels carry no traffic' in help_text


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_replace_and_scenario_template_rebind_named_profile_for_local_and_runner(tmp_path):
    sizes = [155648, 155648]
    coll = CollectiveConfig(kind='allgather', tensor_bytes=sizes, domain_dims=('EP',),
                            placement_order=('EP',), allgather_model='nccl_ring', nchannels=16)
    par = ParallelismConfig(ep=16)
    base = scenario_profile_h200_rail(servers=2, collective=coll, parallelism=par)
    assert base.allgather_group_diagnostics() == {'protocol_source': 'tuning_record', 'overridden_hardware_fields': []}

    copied = replace(
        base,
        collective=replace(base.collective, participant_ranks=tuple(range(8))),
        runner=RunnerConfig(out_dir=str(tmp_path / 'copied'), stop_on_finished=True),
    )
    fresh = Scenario.from_dict(dict(
        data(sizes, 16, 2, 'h200_rail', nchannels=16, participant_ranks=list(range(8))),
        runner={'out_dir': str(tmp_path / 'fresh'), 'stop_on_finished': True},
    ))
    assert copied.ring_tuning_record is None and fresh.ring_tuning_record is None
    res_copied = predict_collective_time(copied)
    res_fresh = predict_collective_time(fresh)
    assert res_copied['assumptions']['protocol_source'] == res_fresh['assumptions']['protocol_source'] == 'll_only'
    assert res_copied['raw_runner_payload']['protocol_source'] == 'll_only'
    assert res_copied['assumptions']['estimated_steps'] == res_fresh['assumptions']['estimated_steps'] == 7
    assert res_copied['predicted_time_ms'] == res_fresh['predicted_time_ms']
    assert (tmp_path / 'copied' / 'tm.cm').read_bytes() == (tmp_path / 'fresh' / 'tm.cm').read_bytes()

    # Channel transitions via dataclasses.replace rebind in both directions.
    c8 = replace(base, collective=replace(base.collective, nchannels=8))
    assert c8.ring_tuning_record is None and c8.allgather_group_diagnostics()['protocol_source'] == 'll_only'
    c16_again = replace(c8, collective=replace(c8.collective, nchannels=16))
    assert c16_again.ring_tuning_record == base.ring_tuning_record

    # scenario_template given scenario_profile='h200_rail' binds stock record identically to Scenario.from_dict.
    tmpl = scenario_template(
        cluster=ClusterConfig(servers=2, gpus_per_server=8),
        topology=topology_rail_optimized(servers=2, gpus_per_server=8),
        collective=coll,
        parallelism=par,
        network=network_h200_ib(),
        intra_server=intra_h200_nvlink(),
        runner=RunnerConfig(out_dir=str(tmp_path / 'tmpl'), stop_on_finished=True),
        scenario_profile='h200_rail',
    )
    stock = Scenario.from_dict(dict(
        data(sizes, 16, 2, 'h200_rail', nchannels=16),
        runner={'out_dir': str(tmp_path / 'stock'), 'stop_on_finished': True},
    ))
    assert tmpl.ring_tuning_record == stock.ring_tuning_record
    assert tmpl.allgather_group_diagnostics() == stock.allgather_group_diagnostics()
    res_tmpl = predict_collective_time(tmpl)
    res_stock = predict_collective_time(stock)
    assert res_tmpl['predicted_time_ms'] == res_stock['predicted_time_ms']
    assert (tmp_path / 'tmpl' / 'tm.cm').read_bytes() == (tmp_path / 'stock' / 'tm.cm').read_bytes()


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_size_one_omitted_domain_dim_keeps_h200_tuning_record(tmp_path):
    sizes = [163840, 480, 960]
    spellings = [
        ('tp_ep_ep', ['TP', 'EP'], ['EP']),
        ('tp_ep_tp_ep', ['TP', 'EP'], ['TP', 'EP']),
        ('ep_ep', ['EP'], ['EP']),
    ]
    outs = []
    for label, ddims, porder in spellings:
        sc = Scenario.from_dict(dict(
            data(sizes, 16, 2, 'h200_rail', nchannels=16, domain_dims=ddims, placement_order=porder),
            runner={'out_dir': str(tmp_path / label), 'stop_on_finished': True},
        ))
        assert sc.allgather_group_diagnostics() == {'protocol_source': 'tuning_record', 'overridden_hardware_fields': []}
        res = predict_collective_time(sc)
        outs.append((res['raw_runner_payload']['finished_flows'], res['predicted_time_ms'],
                     (tmp_path / label / 'tm.cm').read_bytes()))
    assert outs[0] == outs[1] == outs[2]
    assert outs[0][0] == 3840

    bad = Scenario.from_dict({
        'scenario_profile': 'h200_rail',
        'cluster': {'servers': 2, 'gpus_per_server': 8},
        'parallelism': {'tp': 2, 'ep': 8},
        'collective': {'kind': 'allgather', 'tensor_bytes': sizes, 'nchannels': 16,
                       'domain_dims': ['EP'], 'placement_order': ['EP']},
    })
    with pytest.raises(ValueError, match='dimension TP has size 2 > 1'):
        bad.validate()


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_custom_and_overwritten_registered_profiles_work_across_runner_subprocess(tmp_path, capsys):
    sizes = [163840, 480, 960]
    custom_name = 'my_lab_h100_rail_test'
    orig_h200 = _SCENARIO_PROFILE_REGISTRY['h200_rail']
    try:
        register_scenario_profile(custom_name, scenario_profile_h100_rail, overwrite=True)
        sc_custom = Scenario.from_dict(dict(
            data(sizes, 16, 2, custom_name, nchannels=16),
            runner={'out_dir': str(tmp_path / 'custom'), 'stop_on_finished': True},
        ))
        res_custom = predict_collective_time(sc_custom)
        assert res_custom['assumptions']['protocol_source'] == 'll_only'
        assert res_custom['raw_runner_payload']['protocol_source'] == 'll_only'
        assert res_custom['raw_runner_payload']['overridden_hardware_fields'] == []
        assert res_custom['raw_runner_payload']['finished_flows'] == 4320

        # Hardware CLI override on custom profile diffs against serialized stock; binding override rejects.
        custom_spec = sc_custom.to_runner_spec()
        # The inactive reduce-scatter selector does not change this AG communicator.
        rc_hw, _, stdout_hw, _ = _run_cli(custom_spec, ['--linkspeed-mbps', '200000', '--reducescatter-model',
                                                       'hierarchical'], tmp_path, 'custom_hw', capsys)
        assert rc_hw == 0
        assert json.loads(stdout_hw)['overridden_hardware_fields'] == ['network.linkspeed_mbps']
        rc_bind, out_bind, _, err_bind = _run_cli(custom_spec, ['--nchannels', '8'], tmp_path, 'custom_bind', capsys)
        assert rc_bind == 2 and not out_bind.exists() and 'process-local' in err_bind

        # Overwriting built-in h200_rail must not revert to built-in H200 tuning record or 400G stock.
        register_scenario_profile('h200_rail', scenario_profile_h800_rail, overwrite=True)
        sc_over = Scenario.from_dict(dict(
            data(sizes, 16, 2, 'h200_rail', nchannels=16),
            runner={'out_dir': str(tmp_path / 'overwritten'), 'stop_on_finished': True},
        ))
        assert sc_over.ring_tuning_record is None
        assert sc_over.allgather_group_diagnostics() == {'protocol_source': 'll_only', 'overridden_hardware_fields': []}
        res_over = predict_collective_time(sc_over)
        assert res_over['raw_runner_payload']['protocol_source'] == 'll_only'
        assert res_over['raw_runner_payload']['overridden_hardware_fields'] == []
        assert res_over['raw_runner_payload']['linkspeed_mbps'] == 200000
        assert res_over['raw_runner_payload']['finished_flows'] == 4320
    finally:
        _SCENARIO_PROFILE_REGISTRY.pop(custom_name, None)
        _SCENARIO_PROFILE_REGISTRY['h200_rail'] = orig_h200


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_hardware_override_diagnostics_only_report_active_topology_options(tmp_path, capsys):
    sizes = [163840, 480, 960]
    # Fat-tree ignores --hop-latency-us / --switch-latency-us and rail-only fields, but consumes --latency-ns.
    ft_sc = Scenario.from_dict(data(sizes, 32, 4, 'h800_fattree', nchannels=16))
    ft_spec = ft_sc.to_runner_spec()
    rc_base, out_base, stdout_base, _ = _run_cli(ft_spec, [], tmp_path, 'ft_base', capsys)
    rc_hop0, out_hop0, stdout_hop0, _ = _run_cli(ft_spec, ['--hop-latency-us', '0'], tmp_path, 'ft_hop0', capsys)
    rc_sw0, out_sw0, stdout_sw0, _ = _run_cli(ft_spec, ['--switch-latency-us', '0'], tmp_path, 'ft_sw0', capsys)
    rc_lat, out_lat, stdout_lat, _ = _run_cli(ft_spec, ['--latency-ns', '400'], tmp_path, 'ft_lat400', capsys)
    assert rc_base == rc_hop0 == rc_sw0 == rc_lat == 0
    res_base, res_hop0, res_sw0, res_lat = map(json.loads, (stdout_base, stdout_hop0, stdout_sw0, stdout_lat))
    assert res_base['overridden_hardware_fields'] == res_hop0['overridden_hardware_fields'] == res_sw0['overridden_hardware_fields'] == []
    assert res_base['makespan_us'] == res_hop0['makespan_us'] == res_sw0['makespan_us']
    assert res_lat['overridden_hardware_fields'] == ['topology.latency_ns']
    assert res_lat['makespan_us'] < res_base['makespan_us']

    # Schema diff_hardware_fields also ignores rail-only fields on fattree3.
    ft_rail_field = Scenario.from_dict(dict(data(sizes, 32, 4, 'h800_fattree', nchannels=16), topology={'spines': 16}))
    assert ft_rail_field.allgather_group_diagnostics()['overridden_hardware_fields'] == []

    # Rail ignores mixnet-only flags while still reporting active rail delay overrides.
    rail_spec = Scenario.from_dict(data(sizes, 16, 2, 'h200_rail', nchannels=16)).to_runner_spec()
    rc_rbase, out_rbase, stdout_rbase, _ = _run_cli(rail_spec, [], tmp_path, 'rail_base', capsys)
    rc_rmix, out_rmix, stdout_rmix, _ = _run_cli(rail_spec, ['--mixnet-ocs-queue-pkts', '42'], tmp_path, 'rail_mix', capsys)
    assert rc_rbase == rc_rmix == 0
    res_rbase, res_rmix = json.loads(stdout_rbase), json.loads(stdout_rmix)
    assert res_rmix['overridden_hardware_fields'] == []
    assert res_rmix['makespan_us'] == res_rbase['makespan_us']
    assert (out_rmix / 'tm.cm').read_bytes() == (out_rbase / 'tm.cm').read_bytes()


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_positional_scenario_constructor_matches_keyword_invocation(tmp_path):
    sizes = [163840, 480, 960]
    cluster = ClusterConfig(servers=2, gpus_per_server=8)
    par = ParallelismConfig(ep=16)
    topo = topology_rail_optimized(servers=2, gpus_per_server=8)
    coll = CollectiveConfig(kind='allgather', tensor_bytes=sizes, domain_dims=('EP',),
                            placement_order=('EP',), allgather_model='nccl_ring', nchannels=16)
    net = network_h200_ib()
    intra = intra_h200_nvlink()
    rec = ring_allgather_record('h200_rail', 16, 2, 16)

    pos = Scenario(cluster, par, topo, coll, net,
                   RunnerConfig(out_dir=str(tmp_path / 'pos'), stop_on_finished=True),
                   intra, rec, ())
    kw = Scenario(cluster=cluster, parallelism=par, topology=topo, collective=coll, network=net,
                  runner=RunnerConfig(out_dir=str(tmp_path / 'kw'), stop_on_finished=True),
                  intra_server=intra, ring_tuning_record=rec, overridden_hardware_fields=())
    assert pos.ring_tuning_record == kw.ring_tuning_record == rec
    assert pos.allgather_group_diagnostics() == kw.allgather_group_diagnostics()
    res_pos = predict_collective_time(pos)
    res_kw = predict_collective_time(kw)
    assert res_pos['predicted_time_ms'] == res_kw['predicted_time_ms']
    assert (tmp_path / 'pos' / 'tm.cm').read_bytes() == (tmp_path / 'kw' / 'tm.cm').read_bytes()


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_concurrent_h200_profile_construction_preserves_tuning_record_and_price(tmp_path, monkeypatch):
    import collective_sim_core.scenario_profiles as sp

    sizes = [163840, 480, 960]
    serial = Scenario.from_dict(dict(
        data(sizes, 16, 2, 'h200_rail', nchannels=16),
        runner={'out_dir': str(tmp_path / 'serial'), 'stop_on_finished': True},
    ))
    res_serial = predict_collective_time(serial)
    serial_tm = (tmp_path / 'serial' / 'tm.cm').read_bytes()

    orig_raw = sp._get_raw_scenario_profile_builder
    entered = threading.Event()
    release = threading.Event()
    first_paused = {'done': False}
    lock = threading.Lock()

    def paused_raw(name):
        builder = orig_raw(name)
        def wrapped(*args, **kwargs):
            should_pause = False
            with lock:
                if not first_paused['done']:
                    first_paused['done'] = True
                    should_pause = True
            if should_pause:
                entered.set()
                assert release.wait(timeout=10.0)
            return builder(*args, **kwargs)
        return wrapped

    monkeypatch.setattr(sp, '_get_raw_scenario_profile_builder', paused_raw)
    out_sc = {}

    def build_in_thread(label):
        out_sc[label] = Scenario.from_dict(dict(
            data(sizes, 16, 2, 'h200_rail', nchannels=16),
            runner={'out_dir': str(tmp_path / label), 'stop_on_finished': True},
        ))

    t1 = threading.Thread(target=build_in_thread, args=('t1',))
    t1.start()
    assert entered.wait(timeout=10.0)
    t2 = threading.Thread(target=build_in_thread, args=('t2',))
    t2.start()
    t2.join(timeout=10.0)
    release.set()
    t1.join(timeout=10.0)

    monkeypatch.setattr(sp, '_get_raw_scenario_profile_builder', orig_raw)
    for label in ('t1', 't2'):
        sc = out_sc[label]
        spec = sc.to_runner_spec()
        assert sc.ring_tuning_record == serial.ring_tuning_record
        assert spec['scenario_profile'] == 'h200_rail'
        assert spec['scenario_profile_is_builtin'] is True
        res = predict_collective_time(sc)
        assert res['raw_runner_payload']['protocol_source'] == 'tuning_record'
        assert res['raw_runner_payload']['finished_flows'] == res_serial['raw_runner_payload']['finished_flows'] == 3840
        assert res['predicted_time_ms'] == res_serial['predicted_time_ms']
        assert (tmp_path / label / 'tm.cm').read_bytes() == serial_tm

    with ThreadPoolExecutor(max_workers=4) as pool:
        batch = list(pool.map(
            lambda _: Scenario.from_dict(data(sizes, 16, 2, 'h200_rail', nchannels=16)),
            range(32),
        ))
    assert all(sc.ring_tuning_record == serial.ring_tuning_record for sc in batch)
    assert all(sc.to_runner_spec()['scenario_profile_is_builtin'] is True for sc in batch)


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_registry_alias_and_delegating_builder_match_from_dict_across_subprocess(tmp_path):
    sizes = [163840, 480, 960]
    coll = CollectiveConfig(kind='allgather', tensor_bytes=sizes, domain_dims=('EP',),
                            placement_order=('EP',), allgather_model='nccl_ring', nchannels=16)
    par = ParallelismConfig(ep=16)

    def delegating_200g(*, servers, collective, parallelism, network=None, runner=None):
        return scenario_profile_h200_rail(
            servers=servers, collective=collective, parallelism=parallelism,
            network=network or NetworkConfig(linkspeed_mbps=200000), runner=runner,
        )

    names = ('lab_h200_alias_test', 'lab_h200_200g_delegate_test')
    try:
        register_scenario_profile(names[0], scenario_profile_h200_rail, overwrite=True)
        register_scenario_profile(names[1], delegating_200g, overwrite=True)
        for idx, name in enumerate(names):
            sc_reg = get_scenario_profile_builder(name)(
                servers=2, collective=coll, parallelism=par,
                runner=RunnerConfig(out_dir=str(tmp_path / f'reg_{idx}'), stop_on_finished=True),
            )
            sc_dict = Scenario.from_dict(dict(
                data(sizes, 16, 2, name, nchannels=16),
                runner={'out_dir': str(tmp_path / f'dict_{idx}'), 'stop_on_finished': True},
            ))
            assert sc_reg.scenario_profile == sc_dict.scenario_profile == name
            assert sc_reg.ring_tuning_record is None and sc_dict.ring_tuning_record is None
            assert sc_reg.overridden_hardware_fields == sc_dict.overridden_hardware_fields == ()
            assert sc_reg.to_runner_spec()['scenario_profile_is_builtin'] is False
            assert sc_dict.to_runner_spec()['scenario_profile_is_builtin'] is False
            res_reg = predict_collective_time(sc_reg)
            res_dict = predict_collective_time(sc_dict)
            assert res_reg['raw_runner_payload']['protocol_source'] == 'll_only'
            assert res_dict['raw_runner_payload']['protocol_source'] == 'll_only'
            assert res_reg['raw_runner_payload']['finished_flows'] == res_dict['raw_runner_payload']['finished_flows'] == 4320
            assert res_reg['predicted_time_ms'] == res_dict['predicted_time_ms']
            assert (tmp_path / f'reg_{idx}' / 'tm.cm').read_bytes() == (tmp_path / f'dict_{idx}' / 'tm.cm').read_bytes()
    finally:
        for name in names:
            _SCENARIO_PROFILE_REGISTRY.pop(name, None)


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_detaching_profile_via_replace_discards_derived_record_while_explicit_anonymous_keeps_it(tmp_path):
    sizes = [155648, 155648]
    base = scenario_profile_h200_rail(
        servers=2,
        parallelism=ParallelismConfig(ep=16),
        collective=CollectiveConfig(kind='allgather', tensor_bytes=sizes, domain_dims=('EP',),
                                    placement_order=('EP',), allgather_model='nccl_ring', nchannels=16),
    )
    assert base.ring_tuning_record is not None
    one_srv_coll = replace(base.collective, participant_ranks=tuple(range(8)))

    detached = replace(
        base, scenario_profile=None, collective=one_srv_coll,
        runner=RunnerConfig(out_dir=str(tmp_path / 'detached'), stop_on_finished=True),
    )
    fresh_anon = Scenario(
        cluster=base.cluster, parallelism=base.parallelism, topology=base.topology,
        collective=one_srv_coll, network=base.network,
        runner=RunnerConfig(out_dir=str(tmp_path / 'fresh_anon'), stop_on_finished=True),
        intra_server=base.intra_server,
    )
    explicit_anon = Scenario(
        cluster=base.cluster, parallelism=base.parallelism, topology=base.topology,
        collective=one_srv_coll, network=base.network,
        runner=RunnerConfig(out_dir=str(tmp_path / 'explicit_anon'), stop_on_finished=True),
        intra_server=base.intra_server, ring_tuning_record=base.ring_tuning_record,
        overridden_hardware_fields=(),
    )

    assert detached.ring_tuning_record is None and fresh_anon.ring_tuning_record is None
    assert explicit_anon.ring_tuning_record == base.ring_tuning_record
    res_det = predict_collective_time(detached)
    res_fresh = predict_collective_time(fresh_anon)
    res_exp = predict_collective_time(explicit_anon)

    assert res_det['assumptions']['protocol_source'] == res_fresh['assumptions']['protocol_source'] == 'll_only'
    assert res_det['assumptions']['estimated_steps'] == res_fresh['assumptions']['estimated_steps'] == 7
    assert res_det['raw_runner_payload']['finished_flows'] == res_fresh['raw_runner_payload']['finished_flows'] == 896
    assert res_det['predicted_time_ms'] == res_fresh['predicted_time_ms']
    assert (tmp_path / 'detached' / 'tm.cm').read_bytes() == (tmp_path / 'fresh_anon' / 'tm.cm').read_bytes()

    assert res_exp['assumptions']['protocol_source'] == 'tuning_record'
    assert res_exp['assumptions']['estimated_steps'] == 14
    assert res_exp['raw_runner_payload']['finished_flows'] == 952
    assert res_exp['predicted_time_ms'] > res_det['predicted_time_ms']

    # Detaching a hardware-overridden named scenario also drops its derived override list,
    # whereas explicitly passing a new record dict during detach preserves it.
    overridden = replace(base, network=replace(base.network, linkspeed_mbps=200000, cwnd=None))
    assert overridden.overridden_hardware_fields == ('network.cwnd', 'network.linkspeed_mbps')
    assert replace(overridden, scenario_profile=None).overridden_hardware_fields == ()
    keep_explicit = replace(base, scenario_profile=None, ring_tuning_record=dict(base.ring_tuning_record))
    assert keep_explicit.ring_tuning_record == base.ring_tuning_record


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_rail3_delay_precedence_legacy_guard_and_fattree3_tor_up_normalization(tmp_path, capsys):
    rail3_no_sw = tmp_path / 'rail3_no_sw.topo'
    rail3_no_sw.write_text(
        'Type Rail3\nPods 2\nPodsize 8\nGpusPerServer 8\nServersPerTor 1\n'
        'TorUp 2\nAggCount 2\nAggUp 2\nLinkSpeedGbps 400\nLinkLatencyNs 800\n'
    )
    rail3_with_sw = tmp_path / 'rail3_with_sw.topo'
    rail3_with_sw.write_text(
        'Type Rail3\nPods 2\nPodsize 8\nGpusPerServer 8\nServersPerTor 1\n'
        'TorUp 2\nAggCount 2\nAggUp 2\nLinkSpeedGbps 400\nLinkLatencyNs 800\nSwitchLatencyNs 800\n'
    )

    named_spec = Scenario.from_dict(data([64, 128], 16, 2, 'h200_rail', nchannels=16)).to_runner_spec()
    rc_sw2, _, out_sw2, _ = _run_cli(
        named_spec,
        ['--topology', 'rail3', '--rail3-topo-file', str(rail3_no_sw), '--switch-latency-us', '2'],
        tmp_path, 'r3_sw2', capsys,
    )
    rc_sw08, _, out_sw08, _ = _run_cli(
        named_spec,
        ['--topology', 'rail3', '--rail3-topo-file', str(rail3_no_sw), '--switch-latency-us', '0.8'],
        tmp_path, 'r3_sw08', capsys,
    )
    rc_sw0, _, out_sw0, _ = _run_cli(
        named_spec,
        ['--topology', 'rail3', '--rail3-topo-file', str(rail3_no_sw)],
        tmp_path, 'r3_sw0', capsys,
    )
    assert rc_sw2 == rc_sw08 == rc_sw0 == 0
    j_sw2, j_sw08, j_sw0 = map(json.loads, (out_sw2, out_sw08, out_sw0))
    assert j_sw2['makespan_us'] > j_sw0['makespan_us'] + 15.0
    assert 'topology.switch_latency_us' in j_sw2['overridden_hardware_fields']
    assert 'topology.switch_latency_us' in j_sw0['overridden_hardware_fields']
    assert 'topology.switch_latency_us' not in j_sw08['overridden_hardware_fields']

    # When SwitchLatencyNs is pinned in the Rail3 file, CLI --switch-latency-us is ignored.
    rc_pin_base, _, out_pin_base, _ = _run_cli(
        named_spec, ['--topology', 'rail3', '--rail3-topo-file', str(rail3_with_sw)],
        tmp_path, 'r3_pin_base', capsys,
    )
    rc_pin_sw2, _, out_pin_sw2, _ = _run_cli(
        named_spec,
        ['--topology', 'rail3', '--rail3-topo-file', str(rail3_with_sw), '--switch-latency-us', '2'],
        tmp_path, 'r3_pin_sw2', capsys,
    )
    assert rc_pin_base == rc_pin_sw2 == 0
    j_pin_base, j_pin_sw2 = json.loads(out_pin_base), json.loads(out_pin_sw2)
    assert j_pin_base['makespan_us'] == j_pin_sw2['makespan_us']
    assert 'topology.switch_latency_us' not in j_pin_sw2['overridden_hardware_fields']

    # Legacy unnamed Rail3 spec: active --switch-latency-us rejects pre-out_dir; file-overridden flag passes.
    legacy_r3_no_sw = {k: v for k, v in named_spec.items() if not k.startswith('scenario_profile')}
    legacy_r3_no_sw['topology'] = {**legacy_r3_no_sw['topology'], 'type': 'rail3', 'rail3_topo_file': str(rail3_no_sw)}
    rc_leg_bad, out_leg_bad, _, err_leg_bad = _run_cli(
        legacy_r3_no_sw, ['--switch-latency-us', '2'], tmp_path, 'leg_r3_bad', capsys,
    )
    assert rc_leg_bad == 2 and not out_leg_bad.exists() and 'legacy profile metadata' in err_leg_bad

    legacy_r3_with_sw = {**legacy_r3_no_sw, 'topology': {**legacy_r3_no_sw['topology'], 'rail3_topo_file': str(rail3_with_sw)}}
    rc_leg_ok, _, out_leg_ok, _ = _run_cli(
        legacy_r3_with_sw, ['--switch-latency-us', '2'], tmp_path, 'leg_r3_ok', capsys,
    )
    assert rc_leg_ok == 0 and json.loads(out_leg_ok)['makespan_us'] == j_pin_base['makespan_us']

    # H800 fattree3 tor_up=0 resolves to stock tor_up=8 (tor_down // oversub) without false disclosure.
    ft_stock = Scenario.from_dict(data([64, 128], 32, 4, 'h800_fattree', nchannels=16))
    ft_zero = Scenario.from_dict(dict(data([64, 128], 32, 4, 'h800_fattree', nchannels=16), topology={'tor_up': 0}))
    assert ft_zero.overridden_hardware_fields == ()
    rc_ft_stock, out_ft_stock, stdout_ft_stock, _ = _run_cli(ft_stock.to_runner_spec(), [], tmp_path, 'ft_stock', capsys)
    rc_ft_zero, out_ft_zero, stdout_ft_zero, _ = _run_cli(ft_zero.to_runner_spec(), [], tmp_path, 'ft_zero', capsys)
    assert rc_ft_stock == rc_ft_zero == 0
    j_ft_stock, j_ft_zero = json.loads(stdout_ft_stock), json.loads(stdout_ft_zero)
    assert j_ft_zero['overridden_hardware_fields'] == []
    assert j_ft_zero['makespan_us'] == j_ft_stock['makespan_us']
    assert next(out_ft_zero.glob('*.topo')).read_bytes() == next(out_ft_stock.glob('*.topo')).read_bytes()


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_saved_custom_spec_json_hardware_edit_matches_cli_and_clears_on_restore(tmp_path, capsys):
    sizes = [163840, 480, 960]
    name = 'lab_h200_saved_edit_test'
    try:
        register_scenario_profile(name, scenario_profile_h200_rail, overwrite=True)
        base_spec = Scenario.from_dict(data(sizes, 16, 2, name, nchannels=16)).to_runner_spec()
        assert base_spec['scenario_profile_is_builtin'] is False

        edited_spec = json.loads(json.dumps(base_spec))
        edited_spec['network']['linkspeed_mbps'] = 200000
        rc_file, out_file, stdout_file, _ = _run_cli(edited_spec, [], tmp_path, 'file_edit', capsys)
        rc_cli, out_cli, stdout_cli, _ = _run_cli(base_spec, ['--linkspeed-mbps', '200000'], tmp_path, 'cli_edit', capsys)
        assert rc_file == rc_cli == 0
        j_file, j_cli = json.loads(stdout_file), json.loads(stdout_cli)
        assert j_file['overridden_hardware_fields'] == j_cli['overridden_hardware_fields'] == ['network.linkspeed_mbps']
        assert j_file['finished_flows'] == j_cli['finished_flows'] == 4320
        assert j_file['makespan_us'] == j_cli['makespan_us']
        assert (out_file / 'tm.cm').read_bytes() == (out_cli / 'tm.cm').read_bytes()

        restored_spec = json.loads(json.dumps(edited_spec))
        restored_spec['network']['linkspeed_mbps'] = 400000
        restored_spec['collective']['overridden_hardware_fields'] = ['network.linkspeed_mbps']
        rc_rest, _, stdout_rest, _ = _run_cli(restored_spec, [], tmp_path, 'restored', capsys)
        assert rc_rest == 0
        assert json.loads(stdout_rest)['overridden_hardware_fields'] == []
    finally:
        _SCENARIO_PROFILE_REGISTRY.pop(name, None)


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_nested_delegated_h200_builder_and_lru_cache_preserve_binding_in_both_orders(tmp_path):
    sizes = [163840, 480, 960]
    coll = CollectiveConfig(kind='allgather', tensor_bytes=sizes, domain_dims=('EP',),
                            placement_order=('EP',), allgather_model='nccl_ring', nchannels=16)
    par = ParallelismConfig(ep=16)

    @lru_cache(maxsize=None)
    def cached_h200(servers, c, p):
        return scenario_profile_h200_rail(servers=servers, collective=c, parallelism=p)

    def conditional_builder(*, servers, collective, parallelism, network=None, runner=None):
        h = cached_h200(servers, collective, parallelism)
        speed = 400000 if h.ring_tuning_record is not None else 200000
        return replace(
            h,
            network=network or replace(h.network, linkspeed_mbps=speed, cwnd=None),
            runner=runner or RunnerConfig(),
        )

    name = 'cond_h200_f301_test'
    try:
        register_scenario_profile(name, conditional_builder, overwrite=True)
        # Order 1: populate cached_h200 through Scenario.from_dict(custom) FIRST.
        sc_dict = Scenario.from_dict(dict(
            data(sizes, 16, 2, name, nchannels=16),
            runner={'out_dir': str(tmp_path / 'cond_dict'), 'stop_on_finished': True},
        ))
        sc_reg = get_scenario_profile_builder(name)(
            servers=2, collective=coll, parallelism=par,
            runner=RunnerConfig(out_dir=str(tmp_path / 'cond_reg'), stop_on_finished=True),
        )
        assert sc_dict.network.linkspeed_mbps == sc_reg.network.linkspeed_mbps == 400000
        assert sc_dict.overridden_hardware_fields == sc_reg.overridden_hardware_fields == ()
        res_dict = predict_collective_time(sc_dict)
        res_reg = predict_collective_time(sc_reg)
        assert res_dict['predicted_time_ms'] == res_reg['predicted_time_ms']
        assert res_dict['raw_runner_payload']['finished_flows'] == res_reg['raw_runner_payload']['finished_flows'] == 4320
        assert (tmp_path / 'cond_dict' / 'tm.cm').read_bytes() == (tmp_path / 'cond_reg' / 'tm.cm').read_bytes()

        # The cached built-in H200 scenario populated during custom stock lookup must be fully bound.
        h_first = cached_h200(2, coll, par)
        assert h_first.ring_tuning_record is not None
        assert h_first.to_runner_spec()['scenario_profile_is_builtin'] is True
        res_h1 = predict_collective_time(replace(
            h_first, runner=RunnerConfig(out_dir=str(tmp_path / 'h_order1'), stop_on_finished=True)
        ))

        # Order 2: populate cached_h200 directly FIRST.
        cached_h200.cache_clear()
        h_direct = cached_h200(2, coll, par)
        assert h_direct.ring_tuning_record == h_first.ring_tuning_record
        assert h_direct.to_runner_spec()['scenario_profile_is_builtin'] is True
        res_h2 = predict_collective_time(replace(
            h_direct, runner=RunnerConfig(out_dir=str(tmp_path / 'h_order2'), stop_on_finished=True)
        ))
        assert res_h1['raw_runner_payload']['finished_flows'] == res_h2['raw_runner_payload']['finished_flows'] == 3840
        assert res_h1['predicted_time_ms'] == res_h2['predicted_time_ms']
        assert (tmp_path / 'h_order1' / 'tm.cm').read_bytes() == (tmp_path / 'h_order2' / 'tm.cm').read_bytes()
    finally:
        _SCENARIO_PROFILE_REGISTRY.pop(name, None)


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_prewarmed_memoized_h200_overwriting_builtin_rebinds_to_custom(tmp_path):
    sizes = [163840, 480, 960]
    coll = CollectiveConfig(kind='allgather', tensor_bytes=sizes, domain_dims=('EP',),
                            placement_order=('EP',), allgather_model='nccl_ring', nchannels=16)
    par = ParallelismConfig(ep=16)
    orig_h200 = _SCENARIO_PROFILE_REGISTRY['h200_rail']

    @lru_cache(maxsize=None)
    def memo_h200(servers, collective, parallelism):
        return orig_h200(servers=servers, collective=collective, parallelism=parallelism)

    try:
        # Prewarm cache while h200_rail is still built-in.
        prewarmed = memo_h200(2, coll, par)
        assert prewarmed.scenario_profile == 'h200_rail'
        assert prewarmed.to_runner_spec()['scenario_profile_is_builtin'] is True
        assert prewarmed.ring_tuning_record is not None

        register_scenario_profile(
            'h200_rail',
            lambda *, servers, collective, parallelism, **kw: memo_h200(servers, collective, parallelism),
            overwrite=True,
        )
        sc_reg = replace(
            get_scenario_profile_builder('h200_rail')(servers=2, collective=coll, parallelism=par),
            runner=RunnerConfig(out_dir=str(tmp_path / 'f302_reg'), stop_on_finished=True),
        )
        sc_dict = Scenario.from_dict(dict(
            data(sizes, 16, 2, 'h200_rail', nchannels=16),
            runner={'out_dir': str(tmp_path / 'f302_dict'), 'stop_on_finished': True},
        ))
        assert sc_reg.ring_tuning_record is None and sc_dict.ring_tuning_record is None
        assert sc_reg.to_runner_spec()['scenario_profile_is_builtin'] is False
        assert sc_dict.to_runner_spec()['scenario_profile_is_builtin'] is False
        res_reg = predict_collective_time(sc_reg)
        res_dict = predict_collective_time(sc_dict)
        assert res_reg['raw_runner_payload']['protocol_source'] == 'll_only'
        assert res_dict['raw_runner_payload']['protocol_source'] == 'll_only'
        assert res_reg['raw_runner_payload']['finished_flows'] == res_dict['raw_runner_payload']['finished_flows'] == 4320
        assert res_reg['predicted_time_ms'] == res_dict['predicted_time_ms']
        assert (tmp_path / 'f302_reg' / 'tm.cm').read_bytes() == (tmp_path / 'f302_dict' / 'tm.cm').read_bytes()
    finally:
        _SCENARIO_PROFILE_REGISTRY['h200_rail'] = orig_h200


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_replace_detach_option_a_and_dataclass_compatibility(tmp_path):
    sizes = [155648, 155648]
    base = scenario_profile_h200_rail(
        servers=2,
        parallelism=ParallelismConfig(ep=16),
        collective=CollectiveConfig(kind='allgather', tensor_bytes=sizes, domain_dims=('EP',),
                                    placement_order=('EP',), allgather_model='nccl_ring', nchannels=16),
    )
    one_srv_coll = replace(base.collective, participant_ranks=tuple(range(8)))

    # F406: preserve public 10-field dataclass serialization, __match_args__, positional args, and repr.
    dumped = asdict(base)
    assert dumped['ring_tuning_record']['LL'] == (23.3, 41.6)
    assert dumped['overridden_hardware_fields'] == ()
    assert Scenario.__match_args__ == (
        'cluster', 'parallelism', 'topology', 'collective', 'network',
        'runner', 'intra_server', 'ring_tuning_record', 'overridden_hardware_fields', 'scenario_profile',
    )
    pos_sc = Scenario(
        base.cluster, base.parallelism, base.topology, one_srv_coll,
        base.network, RunnerConfig(out_dir=str(tmp_path / 'f406_pos'), stop_on_finished=True),
        base.intra_server, base.ring_tuning_record, (), None,
    )
    assert pos_sc.ring_tuning_record == base.ring_tuning_record

    omitted = replace(
        base, scenario_profile=None, collective=one_srv_coll,
        runner=RunnerConfig(out_dir=str(tmp_path / 'f307_omit'), stop_on_finished=True),
    )
    # Python 3.10 stdlib dataclasses.replace populates omitted init=True fields via getattr(base, name),
    # so passing the identical derived dict object is indistinguishable from omitting it (Option A boundary).
    same_obj = replace(
        base, scenario_profile=None, collective=one_srv_coll,
        ring_tuning_record=base.ring_tuning_record,
        runner=RunnerConfig(out_dir=str(tmp_path / 'f307_same'), stop_on_finished=True),
    )
    copied_obj = replace(
        base, scenario_profile=None, collective=one_srv_coll,
        ring_tuning_record=dict(base.ring_tuning_record),
        runner=RunnerConfig(out_dir=str(tmp_path / 'f307_copy'), stop_on_finished=True),
    )
    fresh_exp = Scenario(
        cluster=base.cluster, parallelism=base.parallelism, topology=base.topology,
        collective=one_srv_coll, network=base.network,
        runner=RunnerConfig(out_dir=str(tmp_path / 'f307_fresh'), stop_on_finished=True),
        intra_server=base.intra_server, ring_tuning_record=base.ring_tuning_record,
        overridden_hardware_fields=(),
    )

    # Distinct repr for explicit-record vs LL-only anonymous scenarios that compare unequal.
    assert copied_obj != omitted
    assert repr(copied_obj) != repr(omitted)
    assert 'ring_tuning_record={' in repr(copied_obj)
    assert 'ring_tuning_record=None' in repr(omitted)

    r_omit = predict_collective_time(omitted)
    r_same = predict_collective_time(same_obj)
    r_copy = predict_collective_time(copied_obj)
    r_fresh = predict_collective_time(fresh_exp)

    for res in (r_omit, r_same):
        assert res['assumptions']['protocol_source'] == 'll_only'
        assert res['assumptions']['estimated_steps'] == 7
        assert res['raw_runner_payload']['finished_flows'] == 896
    assert r_omit['predicted_time_ms'] == r_same['predicted_time_ms']
    for res, tag in ((r_copy, 'f307_copy'), (r_fresh, 'f307_fresh')):
        assert res['assumptions']['protocol_source'] == 'tuning_record'
        assert res['assumptions']['estimated_steps'] == 14
        assert res['raw_runner_payload']['finished_flows'] == 952
        assert res['predicted_time_ms'] == r_fresh['predicted_time_ms']
        assert (tmp_path / tag / 'tm.cm').read_bytes() == (tmp_path / 'f307_fresh' / 'tm.cm').read_bytes()

    # Follow-on replace preserves explicit anonymous record; explicit None clears it; rebind+detach clears it.
    assert replace(copied_obj, runner=RunnerConfig(seed=9)).ring_tuning_record == base.ring_tuning_record
    assert replace(copied_obj, ring_tuning_record=None).ring_tuning_record is None
    assert replace(replace(copied_obj, scenario_profile='h200_rail'), scenario_profile=None).ring_tuning_record is None
    assert copy.deepcopy(base) == base
    assert replace(copy.deepcopy(base), scenario_profile=None).ring_tuning_record is None
    assert pickle.loads(pickle.dumps(base)) == base
    assert replace(pickle.loads(pickle.dumps(base)), scenario_profile=None).ring_tuning_record is None
    # The named profile must derive its record when reconstructing a scenario dictionary.
    with pytest.raises(ValueError, match='ring_tuning_record cannot be combined with scenario_profile'):
        Scenario.from_dict(dumped)
    del dumped['ring_tuning_record']
    assert Scenario.from_dict(dumped) == base


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_rail_ocs_generate_and_file_mode_defaults_disclosure_and_legacy_guard(tmp_path, capsys):
    sizes = [163840, 480, 960]
    base_h200 = Scenario.from_dict(data(sizes, 16, 2, 'h200_rail', nchannels=16)).to_runner_spec()
    gen_spec = json.loads(json.dumps(base_h200))
    gen_spec['topology'].update({
        'type': 'rail_ocs', 'spines': 8, 'servers_per_tor': 2,
        'rail_ocs': {'generate': True, 'schedule': {'pairs': [[0, 1], [2, 3], [4, 5], [6, 7]]}},
    })
    rc_base, _, out_base, _ = _run_cli(gen_spec, [], tmp_path, 'ocs_gen_base', capsys)
    rc_sw, _, out_sw, _ = _run_cli(gen_spec, ['--switch-latency-ns', '2000'], tmp_path, 'ocs_gen_sw', capsys)
    rc_spd, _, out_spd, _ = _run_cli(gen_spec, ['--linkspeed-mbps', '100000'], tmp_path, 'ocs_gen_spd', capsys)
    assert rc_base == rc_sw == rc_spd == 0
    j_base, j_sw, j_spd = map(json.loads, (out_base, out_sw, out_spd))
    # Generated RailOCS defaults ocs_link_latency_ns=50 (vs h200_rail 800ns) and ocs_switch_latency_ns=0 (inherits switch_latency_ns).
    assert j_base['overridden_hardware_fields'] == ['topology.kind', 'topology.ocs_link_latency_ns']
    assert j_sw['overridden_hardware_fields'] == [
        'topology.kind', 'topology.ocs_link_latency_ns', 'topology.ocs_switch_latency_ns', 'topology.switch_latency_ns',
    ]
    assert j_spd['overridden_hardware_fields'] == ['network.linkspeed_mbps', 'topology.kind', 'topology.ocs_link_latency_ns']
    assert j_sw['makespan_us'] > j_base['makespan_us']
    assert j_spd['makespan_us'] > j_base['makespan_us']

    # Legacy unnamed generate=true rejects active CLI speed and switch delay overrides pre-out_dir.
    legacy_gen = {k: v for k, v in gen_spec.items() if not k.startswith('scenario_profile')}
    rc_lsw, out_lsw, _, _ = _run_cli(legacy_gen, ['--switch-latency-ns', '2000'], tmp_path, 'ocs_leg_sw', capsys)
    rc_lspd, out_lspd, _, _ = _run_cli(legacy_gen, ['--linkspeed-mbps', '100000'], tmp_path, 'ocs_leg_spd', capsys)
    assert rc_lsw == 2 and not out_lsw.exists()
    assert rc_lspd == 2 and not out_lspd.exists()

    # YAML-pinned generate=true ignores CLI speed and switch delay overrides (with explicit cwnd).
    pinned_gen = json.loads(json.dumps(gen_spec))
    pinned_gen['topology']['rail_ocs'].update({'link_speed_gbps': 400, 'switch_latency_ns': 800})
    rc_pin, _, out_pin, _ = _run_cli(
        pinned_gen, ['--linkspeed-mbps', '100000', '--switch-latency-ns', '2000'], tmp_path, 'ocs_pin', capsys
    )
    assert rc_pin == 0
    j_pin = json.loads(out_pin)
    assert j_pin['overridden_hardware_fields'] == ['topology.kind', 'topology.ocs_link_latency_ns']
    assert j_pin['makespan_us'] == j_base['makespan_us']

    # File mode: omitting native defaults (1000ns/0ns) matches explicit LinkLatencyNs 1000 / SwitchLatencyNs 0.
    sched = tmp_path / 'ocs.schedule'
    runner.generate_rail_ocs_schedule(sched, tors=8, planes=8, pairs=[(0, 1), (2, 3), (4, 5), (6, 7)])
    topo_omit = tmp_path / 'ocs_omit.topo'
    topo_omit.write_text(
        f'Type RailOCS\nServers 2\nGpusPerServer 8\nServersPerTor 2\nPlanes 8\n'
        f'LinkSpeedGbps 400\nSlotUs 5\nReconfigUs 0\nScheduleFile {sched}\n'
    )
    topo_expl = tmp_path / 'ocs_expl.topo'
    topo_expl.write_text(
        f'Type RailOCS\nServers 2\nGpusPerServer 8\nServersPerTor 2\nPlanes 8\n'
        f'LinkSpeedGbps 400\nLinkLatencyNs 1000\nSwitchLatencyNs 0\nSlotUs 5\nReconfigUs 0\nScheduleFile {sched}\n'
    )
    rc_fo, _, out_fo, _ = _run_cli(
        base_h200, ['--topology', 'rail_ocs', '--ocs-topo-file', str(topo_omit)], tmp_path, 'ocs_fo', capsys
    )
    rc_fe, _, out_fe, _ = _run_cli(
        base_h200, ['--topology', 'rail_ocs', '--ocs-topo-file', str(topo_expl)], tmp_path, 'ocs_fe', capsys
    )
    assert rc_fo == rc_fe == 0
    j_fo, j_fe = json.loads(out_fo), json.loads(out_fe)
    assert j_fo['makespan_us'] == j_fe['makespan_us']
    assert j_fo['overridden_hardware_fields'] == j_fe['overridden_hardware_fields']
    assert 'topology.latency_ns' in j_fo['overridden_hardware_fields']
    assert 'topology.switch_latency_ns' in j_fo['overridden_hardware_fields']
    assert 'topology.ocs_link_latency_ns' in j_fo['overridden_hardware_fields']
    assert 'topology.ocs_switch_latency_ns' in j_fo['overridden_hardware_fields']


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_mixnet_pacer_and_rail3_derived_cwnd_linkspeed_classification(tmp_path, capsys, monkeypatch):
    sizes = [4194304, 128]
    # 1. MixNet: NdpPullPacer consumes CLI -linkspeed even when OCS speed is pinned and cwnd is explicit.
    caller = tmp_path / 'mix space'
    caller.mkdir()
    monkeypatch.chdir(caller)
    eps_topo = Path('mix_eps.topo')
    runner.generate_leaf_spine_topo(
        eps_topo, nodes=4, link_gbps=400, tor_down=2, tor_up=2, spines=2,
        latency_ns=800, switch_latency_ns=800, oversub=1,
    )
    ocs_sched = Path('mix_ocs.schedule')
    runner.generate_rail_ocs_schedule(
        ocs_sched, tors=16, planes=1, pairs=[(i, (i + 8) % 16) for i in range(8)],
    )
    mix_spec = Scenario.from_dict(dict(
        data(sizes, 16, 2, 'h200_rail', nchannels=16),
        network={'rail_selection': 'sender_gpu'},
    )).to_runner_spec()
    mix_spec['topology'].update({
        'type': 'mixnet',
        'mixnet': {
            'eps_topo_file': str(eps_topo), 'ocs_schedule_file': str(ocs_sched),
            'ocs_planes': 1, 'ocs_link_speed_gbps': 400.0,
        },
    })
    rc_m400, dir_m400, out_m400, _ = _run_cli(mix_spec, [], Path('.'), 'mix_400', capsys)
    rc_m25, _, out_m25, _ = _run_cli(mix_spec, ['--linkspeed-mbps', '25000'], Path('.'), 'mix_25', capsys)
    assert rc_m400 == rc_m25 == 0
    j_m400, j_m25 = json.loads(out_m400), json.loads(out_m25)
    assert j_m400['finished_flows'] == j_m400['expected_flows'] == 4080
    assert (dir_m400 / 'idmap.txt').stat().st_size > 0 and not Path('idmap.txt').exists()
    assert j_m25['makespan_us'] != j_m400['makespan_us']
    assert 'network.linkspeed_mbps' in j_m25['overridden_hardware_fields']
    legacy_mix = {k: v for k, v in mix_spec.items() if not k.startswith('scenario_profile')}
    rc_lMix, out_lMix, _, _ = _run_cli(legacy_mix, ['--linkspeed-mbps', '25000'], Path('.'), 'mix_leg', capsys)
    assert rc_lMix == 2 and not out_lMix.exists()

    # 2. Rail3 pinned LinkSpeedGbps 400: omitted cwnd makes --linkspeed-mbps active; explicit cwnd makes it inert.
    rail3_pin = tmp_path / 'rail3_pin400.topo'
    rail3_pin.write_text(
        'Type Rail3\nPods 2\nPodsize 8\nGpusPerServer 8\nServersPerTor 1\n'
        'TorUp 2\nAggCount 2\nAggUp 2\nLinkSpeedGbps 400\nLinkLatencyNs 800\nSwitchLatencyNs 800\n'
    )
    r3_named = Scenario.from_dict(data(sizes, 16, 2, 'h200_rail', nchannels=16)).to_runner_spec()
    r3_named['topology'].update({'type': 'rail3', 'rail3_topo_file': str(rail3_pin)})
    r3_no_cwnd = json.loads(json.dumps(r3_named))
    r3_no_cwnd['network'].pop('cwnd', None)

    rc_nc_base, _, out_nc_base, _ = _run_cli(r3_no_cwnd, [], tmp_path, 'r3_nc_400', capsys)
    rc_nc_25, _, out_nc_25, _ = _run_cli(r3_no_cwnd, ['--linkspeed-mbps', '25000'], tmp_path, 'r3_nc_25', capsys)
    assert rc_nc_base == rc_nc_25 == 0
    j_nc_base, j_nc_25 = json.loads(out_nc_base), json.loads(out_nc_25)
    assert j_nc_25['makespan_us'] != j_nc_base['makespan_us']
    assert 'network.cwnd' in j_nc_25['overridden_hardware_fields']

    legacy_nc = {k: v for k, v in r3_no_cwnd.items() if not k.startswith('scenario_profile')}
    rc_lnc, out_lnc, _, _ = _run_cli(legacy_nc, ['--linkspeed-mbps', '25000'], tmp_path, 'r3_leg_nc', capsys)
    assert rc_lnc == 2 and not out_lnc.exists()

    # Explicit cwnd=64 + pinned LinkSpeedGbps 400 -> --linkspeed-mbps 25000 is truly inert.
    rc_ex_base, _, out_ex_base, _ = _run_cli(r3_named, [], tmp_path, 'r3_ex_400', capsys)
    rc_ex_25, _, out_ex_25, _ = _run_cli(r3_named, ['--linkspeed-mbps', '25000'], tmp_path, 'r3_ex_25', capsys)
    assert rc_ex_base == rc_ex_25 == 0
    j_ex_base, j_ex_25 = json.loads(out_ex_base), json.loads(out_ex_25)
    assert j_ex_25['makespan_us'] == j_ex_base['makespan_us']
    assert 'network.linkspeed_mbps' not in j_ex_25['overridden_hardware_fields']
    assert 'network.cwnd' not in j_ex_25['overridden_hardware_fields']
    legacy_ex = {k: v for k, v in r3_named.items() if not k.startswith('scenario_profile')}
    rc_lex, _, out_lex, _ = _run_cli(legacy_ex, ['--linkspeed-mbps', '25000'], tmp_path, 'r3_leg_ex', capsys)
    assert rc_lex == 0 and json.loads(out_lex)['makespan_us'] == j_ex_base['makespan_us']


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_fabric_reader_native_prefix_parsing_bounded_memory_and_regular_file_check(tmp_path, capsys):
    rail3_plain = tmp_path / 'r3_plain.topo'
    rail3_plain.write_text(
        'Type Rail3\nPods 2\nPodsize 8\nGpusPerServer 8\nServersPerTor 1\n'
        'TorUp 2\nAggCount 2\nAggUp 2\nLinkSpeedGbps 400\nLinkLatencyNs 800\nSwitchLatencyNs 800\n'
    )
    rail3_suffix = tmp_path / 'r3_suffix.topo'
    rail3_suffix.write_text(
        'Type Rail3\nPods 2\nPodsize 8\nGpusPerServer 8\nServersPerTor 1\n'
        'TorUp 2\nAggCount 2\nAggUp 2\nLinkSpeedGbps 400G\nLinkLatencyNs 800\nSwitchLatencyNs 800ns\n'
    )
    named_spec = Scenario.from_dict(data([64, 128], 16, 2, 'h200_rail', nchannels=16)).to_runner_spec()
    rc_p, out_p, stdout_p, _ = _run_cli(
        named_spec, ['--topology', 'rail3', '--rail3-topo-file', str(rail3_plain), '--switch-latency-us', '2'],
        tmp_path, 'f305_plain', capsys,
    )
    rc_s, out_s, stdout_s, _ = _run_cli(
        named_spec, ['--topology', 'rail3', '--rail3-topo-file', str(rail3_suffix), '--switch-latency-us', '2'],
        tmp_path, 'f305_suffix', capsys,
    )
    assert rc_p == rc_s == 0
    j_p, j_s = json.loads(stdout_p), json.loads(stdout_s)
    assert j_p['makespan_us'] == j_s['makespan_us']
    assert j_p['overridden_hardware_fields'] == j_s['overridden_hardware_fields']
    assert 'topology.hop_latency_us' not in j_s['overridden_hardware_fields']
    assert 'topology.switch_latency_us' not in j_s['overridden_hardware_fields']
    assert (out_p / 'tm.cm').read_bytes() == (out_s / 'tm.cm').read_bytes()

    # Legacy spec accepts redundant --switch-latency-us 2 for both 800 and 800ns.
    for tag, topo_file in (('plain', rail3_plain), ('suffix', rail3_suffix)):
        leg = {k: v for k, v in named_spec.items() if not k.startswith('scenario_profile')}
        leg['topology'] = {**leg['topology'], 'type': 'rail3', 'rail3_topo_file': str(topo_file)}
        rc_l, _, stdout_l, _ = _run_cli(leg, ['--switch-latency-us', '2'], tmp_path, f'f305_leg_{tag}', capsys)
        assert rc_l == 0 and json.loads(stdout_l)['makespan_us'] == j_p['makespan_us']

    # Non-regular file (FIFO) rejects before out_dir creation on grouped runner entry point.
    fifo = tmp_path / 'not_regular.topo'
    os.mkfifo(fifo)
    rc_fifo, out_fifo, _, err_fifo = _run_cli(
        named_spec, ['--topology', 'rail3', '--rail3-topo-file', str(fifo)],
        tmp_path, 'f305_fifo', capsys,
    )
    assert rc_fifo == 2 and not out_fifo.exists() and 'not a regular file' in err_fifo

    # Unreadable value rejects cleanly pre-out_dir rather than silently falling back.
    bad_file = tmp_path / 'r3_bad.topo'
    bad_file.write_text(
        'Type Rail3\nPods 2\nPodsize 8\nGpusPerServer 8\nServersPerTor 1\n'
        'TorUp 2\nAggCount 2\nAggUp 2\nLinkLatencyNs 800\nSwitchLatencyNs bogus\n'
    )
    rc_bad, out_bad, _, err_bad = _run_cli(
        named_spec, ['--topology', 'rail3', '--rail3-topo-file', str(bad_file)],
        tmp_path, 'f305_bad', capsys,
    )
    assert rc_bad == 2 and not out_bad.exists() and 'unreadable line' in err_bad

    # Bounded-memory check: 8 MiB ignored comment line uses < 1/10th its size in peak memory.
    big_file = tmp_path / 'r3_big.topo'
    big_line = b'# ' + b'x' * (8 << 20) + b'\n'
    big_file.write_bytes(
        b'Type Rail3\nPods 2\nPodsize 8\nGpusPerServer 8\nServersPerTor 1\n'
        b'TorUp 2\nAggCount 2\nAggUp 2\n' + big_line +
        b'LinkSpeedGbps 400\nLinkLatencyNs 800\nSwitchLatencyNs 800ns\n'
    )
    probe = (
        'import sys, tracemalloc; sys.path.insert(0, sys.argv[1]); import htsim_runner; '
        'tracemalloc.start(); cfg = htsim_runner._read_fabric_file_settings("rail3", sys.argv[2]); '
        'print(cfg["switch_latency_ns"], tracemalloc.get_traced_memory()[1])'
    )
    proc = subprocess.run([sys.executable, '-I', '-B', '-c', probe, str(REPO), str(big_file)],
                          capture_output=True, text=True, check=True)
    sw_ns, peak = map(int, proc.stdout.split())
    assert sw_ns == 800 and peak < (8 << 20) // 10


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_custom_profile_with_ignore_intra_server_and_none_nvlink_bw_runs_cleanly(tmp_path):
    sizes = [163840, 480, 960]

    def make_builder(unused_bw):
        def _builder(*, servers, collective, parallelism, network=None, runner=None):
            return scenario_template(
                cluster=ClusterConfig(servers=servers, gpus_per_server=8),
                topology=topology_rail_optimized(servers=servers, gpus_per_server=8),
                collective=collective,
                parallelism=parallelism,
                network=network or network_h200_ib(),
                runner=runner,
                intra_server=IntraServerConfig(model='ignore', nvlink_one_way_bw_GBps=unused_bw),
            )
        return _builder

    names = ('f306_ignore_none_test', 'f306_ignore_450_test')
    try:
        register_scenario_profile(names[0], make_builder(None), overwrite=True)
        register_scenario_profile(names[1], make_builder(450.0), overwrite=True)
        sc_none = Scenario.from_dict(dict(
            data(sizes, 16, 2, names[0], nchannels=16),
            runner={'out_dir': str(tmp_path / 'f306_none'), 'stop_on_finished': True},
        ))
        sc_num = Scenario.from_dict(dict(
            data(sizes, 16, 2, names[1], nchannels=16),
            runner={'out_dir': str(tmp_path / 'f306_num'), 'stop_on_finished': True},
        ))
        res_none = predict_collective_time(sc_none)
        res_num = predict_collective_time(sc_num)
        assert res_none['raw_runner_payload']['overridden_hardware_fields'] == []
        assert res_num['raw_runner_payload']['overridden_hardware_fields'] == []
        assert res_none['predicted_time_ms'] == res_num['predicted_time_ms']
    finally:
        for name in names:
            _SCENARIO_PROFILE_REGISTRY.pop(name, None)


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_saved_non_stock_nvlink_bw_edit_matches_cli_and_preserves_unchanged_component(tmp_path, capsys):
    sizes = [163840, 480, 960]
    name = 'f308_lab_h200_nvlink_test'
    try:
        register_scenario_profile(name, scenario_profile_h200_rail, overwrite=True)
        sc = Scenario.from_dict(dict(
            data(sizes, 16, 2, name, nchannels=16),
            intra_server={'nvlink_one_way_bw_GBps': 225.0},
        ))
        base_spec = sc.to_runner_spec()
        assert base_spec['scenario_profile_exported_nvlink_bw_GBps'] == 180.0

        # Untouched export preserves original component attribution.
        rc_orig, _, out_orig, _ = _run_cli(base_spec, [], tmp_path, 'f308_orig', capsys)
        assert rc_orig == 0
        assert json.loads(out_orig)['overridden_hardware_fields'] == ['intra_server.nvlink_one_way_bw_GBps']

        # Editing aggregate nvlink_bw_GBps to another non-stock value matches CLI attribution and price.
        edited = json.loads(json.dumps(base_spec))
        edited['intra_server']['nvlink_bw_GBps'] = 270.0
        rc_file, out_file, stdout_file, _ = _run_cli(edited, [], tmp_path, 'f308_file', capsys)
        rc_cli, out_cli, stdout_cli, _ = _run_cli(base_spec, ['--nvlink_bw_GBps', '270'], tmp_path, 'f308_cli', capsys)
        assert rc_file == rc_cli == 0
        j_file, j_cli = json.loads(stdout_file), json.loads(stdout_cli)
        assert j_file['overridden_hardware_fields'] == j_cli['overridden_hardware_fields'] == ['intra_server.nvlink_bw_GBps']
        assert j_file['finished_flows'] == j_cli['finished_flows'] == 4320
        assert j_file['makespan_us'] == j_cli['makespan_us']
        assert (out_file / 'tm.cm').read_bytes() == (out_cli / 'tm.cm').read_bytes()

        # Restoring to stock (450 * 0.8 = 360) clears overrides.
        restored = json.loads(json.dumps(edited))
        restored['intra_server']['nvlink_bw_GBps'] = 360.0
        rc_rest, _, stdout_rest, _ = _run_cli(restored, [], tmp_path, 'f308_rest', capsys)
        assert rc_rest == 0 and json.loads(stdout_rest)['overridden_hardware_fields'] == []
    finally:
        _SCENARIO_PROFILE_REGISTRY.pop(name, None)


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_same_profile_different_args_stock_lookup_cache_order_invariance(tmp_path):
    sizes = [163840, 480, 960]
    name = 'f401_same_name_multi_args_test'

    def run_variant(warm_first: bool, use_registry: bool, tag: str):
        cached_child = {}

        def get_child_override():
            if 'child' not in cached_child:
                cached_child['child'] = Scenario.from_dict(dict(
                    data(sizes, 8, 1, name, nchannels=16),
                    network={'linkspeed_mbps': 200_000},
                ))
            return cached_child['child']

        def builder(*, servers, collective, parallelism, network=None, runner=None):
            if servers == 1:
                speed = 400_000
            else:
                child = get_child_override()
                speed = 400_000 if 'network.linkspeed_mbps' in child.overridden_hardware_fields else 200_000
            return scenario_template(
                cluster=ClusterConfig(servers=servers, gpus_per_server=8),
                topology=topology_rail_optimized(servers=servers, gpus_per_server=8),
                collective=collective,
                parallelism=parallelism,
                network=network or NetworkConfig(linkspeed_mbps=speed, rail_selection='receiver_gpu'),
                runner=runner,
                intra_server=intra_h200_nvlink(),
                scenario_profile=name,
            )

        register_scenario_profile(name, builder, overwrite=True)
        try:
            if warm_first:
                get_child_override()
            out_dir = str(tmp_path / tag)
            if use_registry:
                sc = get_scenario_profile_builder(name)(
                    servers=2,
                    parallelism=ParallelismConfig(ep=16),
                    collective=CollectiveConfig(
                        kind='allgather', tensor_bytes=sizes, domain_dims=('EP',),
                        placement_order=('EP',), allgather_model='nccl_ring', nchannels=16,
                    ),
                    runner=RunnerConfig(out_dir=out_dir, stop_on_finished=True),
                )
            else:
                sc = Scenario.from_dict(dict(
                    data(sizes, 16, 2, name, nchannels=16),
                    runner={'out_dir': out_dir, 'stop_on_finished': True},
                ))
            child = cached_child['child']
            res = predict_collective_time(sc)
            return child, sc, res
        finally:
            _SCENARIO_PROFILE_REGISTRY.pop(name, None)

    results = []
    for warm_first, use_registry, tag in (
        (False, False, 'f401_cold_dict'),
        (True, False, 'f401_warm_dict'),
        (False, True, 'f401_cold_reg'),
        (True, True, 'f401_warm_reg'),
    ):
        child, sc, res = run_variant(warm_first, use_registry, tag)
        assert child.network.linkspeed_mbps == 200_000
        assert child._profile_stock['network']['linkspeed_mbps'] == 400_000
        assert child.overridden_hardware_fields == ('network.cwnd', 'network.linkspeed_mbps')
        assert sc.network.linkspeed_mbps == 400_000
        assert sc.overridden_hardware_fields == ()
        assert res['raw_runner_payload']['finished_flows'] == 4320
        assert res['raw_runner_payload']['overridden_hardware_fields'] == []
        results.append(res['predicted_time_ms'])
    assert len(set(results)) == 1


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_link_speed_gbps_hex_and_long_decimal_native_stod_parity(tmp_path, capsys):
    # Direct _stod_finite C-locale std::stod unit coverage.
    assert runner._stod_finite(b'400') == 400.0
    assert runner._stod_finite(b'0x1.9p8') == 400.0
    assert runner._stod_finite(b'+0x1.9p8') == 400.0
    assert runner._stod_finite(b'0x1.9') == 1.5625
    assert runner._stod_finite(b'0x') == 0.0
    assert runner._stod_finite(b'0x1p') == 1.0
    assert runner._stod_finite(b'0.' + b'0' * 520 + b'4e523') == 400.0
    assert runner._stod_finite(b'400gbps') == 400.0
    assert runner._stod_finite(b'0') == 0.0
    assert runner._stod_finite(b'0.0') == 0.0
    assert runner._stod_finite(b'0x0p0') == 0.0
    assert runner._stod_finite(b'1e-400') is None
    assert runner._stod_finite(b'0x1p-10000') is None
    assert runner._stod_finite(b'1e999') is None
    assert runner._stod_finite(b'0x1p10000') is None
    assert runner._stod_finite(b'inf') is None
    assert runner._stod_finite(b'nan') is None
    assert runner._stod_finite(b'') is None

    sizes = [163840, 480, 960]
    base_h200 = Scenario.from_dict(data(sizes, 16, 2, 'h200_rail', nchannels=16)).to_runner_spec()
    base_h200['network']['cwnd'] = 64
    legacy_h200 = {k: v for k, v in base_h200.items() if not k.startswith('scenario_profile')}
    spellings = {
        'dec': '400',
        'hex': '0x1.9p8',
        'longdec': '0.' + '0' * 520 + '4e523',
    }
    named_results = {}
    for tag, spelling in spellings.items():
        r3 = tmp_path / f'f402_{tag}.topo'
        r3.write_text(
            f'Type Rail3\nPods 1\nPodsize 16\nGpusPerServer 8\nServersPerTor 2\n'
            f'TorUp 4\nAggCount 4\nAggUp 4\nLinkSpeedGbps {spelling}\n'
            f'LinkLatencyNs 800\nSwitchLatencyNs 800\n'
        )
        cfg = runner._read_fabric_file_settings('rail3', str(r3))
        assert cfg['link_speed_gbps'] == 400.0
        cli = ['--topology', 'rail3', '--rail3-topo-file', str(r3), '--linkspeed-mbps', '25000']
        rc_n, out_n, stdout_n, _ = _run_cli(base_h200, cli, tmp_path, f'f402_named_{tag}', capsys)
        assert rc_n == 0
        jn = json.loads(stdout_n)
        assert jn['finished_flows'] == 3840
        assert 'network.linkspeed_mbps' not in jn['overridden_hardware_fields']
        named_results[tag] = (jn['makespan_us'], (out_n / 'tm.cm').read_bytes(), jn['overridden_hardware_fields'])

        # Legacy d1a2b728-style export (rail3_topo_file already in spec, explicit cwnd, inert --linkspeed-mbps).
        leg_spec = json.loads(json.dumps(legacy_h200))
        leg_spec['topology'].update({'type': 'rail3', 'rail3_topo_file': str(r3)})
        rc_l, _, stdout_l, _ = _run_cli(leg_spec, ['--linkspeed-mbps', '25000'], tmp_path, f'f402_leg_{tag}', capsys)
        assert rc_l == 0
        assert json.loads(stdout_l)['makespan_us'] == jn['makespan_us']

    assert named_results['dec'] == named_results['hex'] == named_results['longdec']


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_rail_ocs_optical_delay_disclosure_generated_and_file_mode(tmp_path, capsys):
    sizes = [163840, 480, 960]
    base_h200 = Scenario.from_dict(data(sizes, 16, 2, 'h200_rail', nchannels=16)).to_runner_spec()
    pairs = [[2 * i, 2 * i + 1] for i in range(8)]

    def make_gen(ocs_link_ns: int, ocs_sw_ns: int):
        sp = json.loads(json.dumps(base_h200))
        sp['topology'].update({
            'type': 'rail_ocs', 'spines': 8, 'servers_per_tor': 1,
            'rail_ocs': {
                'generate': True,
                'ocs_link_latency_ns': ocs_link_ns,
                'ocs_switch_latency_ns': ocs_sw_ns,
                'schedule': {'pairs': pairs},
            },
        })
        return sp

    rc_inh, _, out_inh, _ = _run_cli(make_gen(0, 0), [], tmp_path, 'f403_gen_inh', capsys)
    rc_50, _, out_50, _ = _run_cli(make_gen(50, 0), [], tmp_path, 'f403_gen_50', capsys)
    rc_2000, _, out_2000, _ = _run_cli(make_gen(2000, 0), [], tmp_path, 'f403_gen_2000', capsys)
    rc_sw, _, out_sw, _ = _run_cli(make_gen(50, 2500), [], tmp_path, 'f403_gen_sw', capsys)
    assert rc_inh == rc_50 == rc_2000 == rc_sw == 0
    j_inh, j_50, j_2000, j_sw = map(json.loads, (out_inh, out_50, out_2000, out_sw))
    assert j_inh['overridden_hardware_fields'] == ['topology.kind', 'topology.servers_per_tor']
    assert j_50['overridden_hardware_fields'] == [
        'topology.kind', 'topology.ocs_link_latency_ns', 'topology.servers_per_tor',
    ]
    assert j_2000['overridden_hardware_fields'] == [
        'topology.kind', 'topology.ocs_link_latency_ns', 'topology.servers_per_tor',
    ]
    assert j_sw['overridden_hardware_fields'] == [
        'topology.kind', 'topology.ocs_link_latency_ns', 'topology.ocs_switch_latency_ns', 'topology.servers_per_tor',
    ]
    assert j_50['makespan_us'] < j_inh['makespan_us'] < j_2000['makespan_us'] < j_sw['makespan_us']

    # File-mode RailOCS equivalent (inherited 800/800 vs OcsLinkLatencyNs 2000 vs OcsSwitchLatencyNs 2500).
    sched = tmp_path / 'f403_file.schedule'
    runner.generate_rail_ocs_schedule(sched, tors=16, planes=8, pairs=[tuple(p) for p in pairs])
    for tag, extra_lines, expect_ocs in (
        ('inh', '', ()),
        ('link', 'OcsLinkLatencyNs 2000\n', ('topology.ocs_link_latency_ns',)),
        ('sw', 'OcsSwitchLatencyNs 2500\n', ('topology.ocs_switch_latency_ns',)),
    ):
        tf = tmp_path / f'f403_file_{tag}.topo'
        tf.write_text(
            f'Type RailOCS\nServers 2\nGpusPerServer 8\nServersPerTor 1\nPlanes 8\n'
            f'LinkSpeedGbps 400\nLinkLatencyNs 800\nSwitchLatencyNs 800\n'
            f'{extra_lines}SlotUs 5\nReconfigUs 0\nScheduleFile {sched}\n'
        )
        rc_f, _, out_f, _ = _run_cli(
            base_h200, ['--topology', 'rail_ocs', '--ocs-topo-file', str(tf)], tmp_path, f'f403_f_{tag}', capsys
        )
        assert rc_f == 0
        ov = set(json.loads(out_f)['overridden_hardware_fields'])
        for key in ('topology.ocs_link_latency_ns', 'topology.ocs_switch_latency_ns'):
            assert (key in ov) == (key in expect_ocs)


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_fractional_link_speed_native_bps_precision_and_generated_formatting(tmp_path, capsys):
    sizes = [163840, 480, 960]
    name = 'f404_1g_stock_test'
    name100 = 'f404_100g_stock_test'

    def make_builder(mbps: int):
        def _builder(*, servers, collective, parallelism, network=None, runner=None):
            return scenario_template(
                cluster=ClusterConfig(servers=servers, gpus_per_server=8),
                topology=topology_rail_optimized(servers=servers, gpus_per_server=8),
                collective=collective,
                parallelism=parallelism,
                network=network or NetworkConfig(linkspeed_mbps=mbps, cwnd=64, rail_selection='receiver_gpu'),
                runner=runner,
                intra_server=intra_h200_nvlink(),
            )
        return _builder

    try:
        register_scenario_profile(name, make_builder(1000), overwrite=True)
        register_scenario_profile(name100, make_builder(100_000), overwrite=True)
        base_1g = Scenario.from_dict(data(sizes, 16, 2, name, nchannels=16)).to_runner_spec()
        prices = {}
        for tag, gbps, expect_diff in (('1_0', '1.0', False), ('1_0004', '1.0004', True), ('1_001', '1.001', True)):
            r3 = tmp_path / f'f404_{tag}.topo'
            r3.write_text(
                f'Type Rail3\nPods 1\nPodsize 16\nGpusPerServer 8\nServersPerTor 2\n'
                f'TorUp 4\nAggCount 4\nAggUp 4\nLinkSpeedGbps {gbps}\n'
                f'LinkLatencyNs 800\nSwitchLatencyNs 800\n'
            )
            rc, _, stdout, _ = _run_cli(
                base_1g, ['--topology', 'rail3', '--rail3-topo-file', str(r3)], tmp_path, f'f404_{tag}', capsys
            )
            assert rc == 0
            j = json.loads(stdout)
            assert j['finished_flows'] == 4320
            assert ('network.linkspeed_mbps' in j['overridden_hardware_fields']) is expect_diff
            prices[tag] = j['makespan_us']
        assert prices['1_0'] > prices['1_0004'] > prices['1_001']

        # Generated RailOCS formats LinkSpeedGbps with :g (1.0004 stays 1.0004 != 1.0; 100.0004 rounds to 100 == 100).
        base_100g = Scenario.from_dict(data(sizes, 16, 2, name100, nchannels=16)).to_runner_spec()
        for base_sp, gbps, expect_diff, tag in (
            (base_1g, 1.0004, True, 'f404_ocs_1_0004'),
            (base_100g, 100.0004, False, 'f404_ocs_100_0004'),
        ):
            sp = json.loads(json.dumps(base_sp))
            sp['topology'].update({
                'type': 'rail_ocs', 'spines': 8, 'servers_per_tor': 2,
                'rail_ocs': {
                    'generate': True, 'link_speed_gbps': gbps, 'ocs_link_latency_ns': 0,
                    'schedule': {'pairs': [[0, 1], [2, 3], [4, 5], [6, 7]]},
                },
            })
            rc, _, stdout, _ = _run_cli(sp, [], tmp_path, tag, capsys)
            assert rc == 0
            assert ('network.linkspeed_mbps' in json.loads(stdout)['overridden_hardware_fields']) is expect_diff
    finally:
        _SCENARIO_PROFILE_REGISTRY.pop(name, None)
        _SCENARIO_PROFILE_REGISTRY.pop(name100, None)


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_plain_rail_shadowed_ns_flags_and_inactive_nvlink_latency_legacy_admission(tmp_path, capsys):
    sizes = [163840, 480, 960]
    base_h200 = Scenario.from_dict(data(sizes, 16, 2, 'h200_rail', nchannels=16)).to_runner_spec()

    # Test each microsecond/nanosecond precedence pair separately AND both together.
    for tag, pinned_fields, inert_cli, active_cli in (
        ('hop', {'hop_latency_us': 2.0}, ['--latency-ns', '4321'], ['--switch-latency-ns', '4321']),
        ('sw', {'switch_latency_us': 2.0}, ['--switch-latency-ns', '4321'], ['--latency-ns', '4321']),
        ('both', {'hop_latency_us': 2.0, 'switch_latency_us': 2.0},
         ['--latency-ns', '4321', '--switch-latency-ns', '4321'], ['--hop-latency-us', '3.0']),
    ):
        named_sp = json.loads(json.dumps(base_h200))
        named_sp['topology'].update(pinned_fields)
        rc_b, out_b, stdout_b, _ = _run_cli(named_sp, [], tmp_path, f'f405_nb_{tag}', capsys)
        rc_c, out_c, stdout_c, _ = _run_cli(named_sp, inert_cli, tmp_path, f'f405_nc_{tag}', capsys)
        assert rc_b == rc_c == 0
        jb, jc = json.loads(stdout_b), json.loads(stdout_c)
        assert jb['makespan_us'] == jc['makespan_us']
        assert jb['finished_flows'] == jc['finished_flows'] == 3840
        assert jb['overridden_hardware_fields'] == jc['overridden_hardware_fields']
        assert (out_b / 'tm.cm').read_bytes() == (out_c / 'tm.cm').read_bytes()

        leg_sp = {k: v for k, v in named_sp.items() if not k.startswith('scenario_profile')}
        rc_lb, _, stdout_lb, _ = _run_cli(leg_sp, [], tmp_path, f'f405_lb_{tag}', capsys)
        rc_li, _, stdout_li, _ = _run_cli(leg_sp, inert_cli, tmp_path, f'f405_li_{tag}', capsys)
        rc_la, out_la, _, _ = _run_cli(leg_sp, active_cli, tmp_path, f'f405_la_{tag}', capsys)
        assert rc_lb == rc_li == 0
        assert json.loads(stdout_lb)['makespan_us'] == json.loads(stdout_li)['makespan_us'] == jb['makespan_us']
        assert rc_la == 2 and not out_la.exists()

    # Inactive NVLink analytic model discards nvlink_latency_us from active CLI flags.
    dummy_args = runner.argparse.Namespace(
        topology='rail', paths=8, linkspeed_mbps=400_000, spines=8, servers_per_tor=2,
        hop_latency_us=2.0, switch_latency_us=None, latency_ns=800, switch_latency_ns=800,
        nvlink_bw_GBps=None, nvlink_latency_us=0.5,
    )
    eff_inactive = runner._resolve_effective_runner_hardware(
        dummy_args, cwnd_was_derived=False, paths_was_derived=False, rail_ocs_gen=None,
    )
    assert 'nvlink_latency_us' not in eff_inactive['active_cli_flags']
    assert 'latency_ns' not in eff_inactive['active_cli_flags']
    assert 'switch_latency_ns' in eff_inactive['active_cli_flags']


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_nvlink_equal_product_component_attribution_and_edit_controls(tmp_path, capsys):
    sizes = [163840, 480, 960]
    sc_eq = Scenario.from_dict(dict(
        data(sizes, 16, 2, 'h200_rail', nchannels=16),
        intra_server={'nvlink_one_way_bw_GBps': 400.0, 'nvlink_efficiency': 0.9},
    ))
    assert sc_eq.overridden_hardware_fields == ('intra_server.nvlink_efficiency', 'intra_server.nvlink_one_way_bw_GBps')
    spec_eq = sc_eq.to_runner_spec()
    assert spec_eq['scenario_profile_exported_nvlink_bw_GBps'] == 360.0

    # Unedited equal-product export retains both component overrides.
    rc_u, _, out_u, _ = _run_cli(spec_eq, [], tmp_path, 'f407_eq_unedited', capsys)
    assert rc_u == 0
    ju = json.loads(out_u)
    assert ju['finished_flows'] == 3840
    assert ju['overridden_hardware_fields'] == ['intra_server.nvlink_efficiency', 'intra_server.nvlink_one_way_bw_GBps']

    # File edit 360 -> 270 reports aggregate intra_server.nvlink_bw_GBps.
    edited_eq = json.loads(json.dumps(spec_eq))
    edited_eq['intra_server']['nvlink_bw_GBps'] = 270.0
    rc_e, _, out_e, _ = _run_cli(edited_eq, [], tmp_path, 'f407_eq_edit270', capsys)
    assert rc_e == 0
    assert json.loads(out_e)['overridden_hardware_fields'] == ['intra_server.nvlink_bw_GBps']

    # CLI --nvlink_bw_GBps 360 on the 400*0.9 export explicitly overrides aggregate to stock -> [].
    rc_cli, _, out_cli, _ = _run_cli(spec_eq, ['--nvlink_bw_GBps', '360'], tmp_path, 'f407_eq_cli360', capsys)
    assert rc_cli == 0
    assert json.loads(out_cli)['overridden_hardware_fields'] == []

    # Stock export emits no extra scenario_profile_exported_nvlink_bw_GBps key.
    stock_spec = Scenario.from_dict(data(sizes, 16, 2, 'h200_rail', nchannels=16)).to_runner_spec()
    assert 'scenario_profile_exported_nvlink_bw_GBps' not in stock_spec


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_alltoallv_array_and_custom_sequence_matrices_bind_cleanly(tmp_path):
    class RowSeq(collections.abc.Sequence):
        def __init__(self, items):
            self._items = items

        def __getitem__(self, idx):
            return self._items[idx]

        def __len__(self):
            return len(self._items)

    variants = {
        'list': [[0, 32], [32, 0]],
        'array': [array.array('Q', [0, 32]), array.array('Q', [32, 0])],
        'custom': RowSeq([RowSeq([0, 32]), RowSeq([32, 0])]),
    }
    prices = {}
    tms = {}
    for tag, mat in variants.items():
        out_dir = tmp_path / f'f501_{tag}'
        sc = Scenario.from_dict({
            'scenario_profile': 'h200_rail',
            'cluster': {'servers': 2, 'gpus_per_server': 8},
            'parallelism': {'ep': 16},
            'collective': {
                'kind': 'alltoall',
                'alltoall_model': 'nccl_pairwise',
                'tensor_bytes': mat,
                'participant_ranks': [0, 8],
                'domain_dims': ['EP'],
                'placement_order': ['EP'],
            },
            'runner': {'build': False, 'stop_on_finished': True, 'out_dir': str(out_dir)},
        })
        assert sc.overridden_hardware_fields == ()
        res = predict_collective_time(sc)
        assert res['raw_runner_payload']['finished_flows'] == 2
        prices[tag] = res['predicted_time_ms']
        tms[tag] = (out_dir / 'tm.cm').read_bytes()
    assert prices['list'] == prices['array'] == prices['custom']
    assert tms['list'] == tms['array'] == tms['custom']

    # Value-based discrimination in _stock_lookup_key is preserved for distinct array-backed matrices.
    from collective_sim_core.schema import _stock_lookup_key
    c_a = CollectiveConfig(
        kind='alltoall', alltoall_model='nccl_pairwise',
        tensor_bytes=[array.array('Q', [0, 32]), array.array('Q', [32, 0])],
        participant_ranks=(0, 8), domain_dims=('EP',), placement_order=('EP',),
    )
    c_b = CollectiveConfig(
        kind='alltoall', alltoall_model='nccl_pairwise',
        tensor_bytes=[array.array('Q', [0, 64]), array.array('Q', [64, 0])],
        participant_ranks=(0, 8), domain_dims=('EP',), placement_order=('EP',),
    )
    assert _stock_lookup_key('h200_rail', 2, c_a, ParallelismConfig(ep=16)) != _stock_lookup_key(
        'h200_rail', 2, c_b, ParallelismConfig(ep=16)
    )

    # 256x256 list matrix construction stays fast (no per-cell Python recursion).
    m256 = [[0 if i == j else 64 for j in range(256)] for i in range(256)]
    d256 = {
        'scenario_profile': 'h200_rail',
        'cluster': {'servers': 32, 'gpus_per_server': 8},
        'parallelism': {'ep': 256},
        'collective': {
            'kind': 'alltoall', 'alltoall_model': 'nccl_pairwise',
            'tensor_bytes': m256, 'domain_dims': ['EP'], 'placement_order': ['EP'],
        },
    }
    times_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        Scenario.from_dict(d256)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    assert statistics.median(times_ms) < 100.0, times_ms


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_scenario_setstate_migrates_parent_8f1df5d8_pickle_layout(tmp_path):
    sizes = [155648, 155648]
    base = scenario_profile_h200_rail(
        servers=2,
        parallelism=ParallelismConfig(ep=16),
        collective=CollectiveConfig(
            kind='allgather', tensor_bytes=sizes, domain_dims=('EP',),
            placement_order=('EP',), allgather_model='nccl_ring', nchannels=16,
        ),
    )
    one_srv = replace(base.collective, participant_ranks=tuple(range(8)))

    def load_8f1d_state(state_dict: dict) -> Scenario:
        inst = Scenario.__new__(Scenario)
        inst.__setstate__(state_dict)
        return pickle.loads(pickle.dumps(inst))

    # Simulate exact 8f1df5d8 __dict__ layout for anonymous explicit tuning, anonymous LL-only, and named h200_rail.
    anon_exp_state = {
        'cluster': base.cluster, 'parallelism': base.parallelism, 'topology': base.topology,
        'collective': one_srv, 'network': base.network,
        'runner': RunnerConfig(out_dir=str(tmp_path / 'f502_exp'), stop_on_finished=True),
        'intra_server': base.intra_server, 'scenario_profile': None,
        '_explicit_ring_tuning_record': copy.deepcopy(base.ring_tuning_record),
        '_explicit_overridden_hardware_fields': (),
        '_ring_tuning_record': copy.deepcopy(base.ring_tuning_record),
        '_overridden_hardware_fields': (),
        '_profile_is_builtin': None, '_profile_stock': None,
    }
    anon_ll_state = {
        **anon_exp_state,
        'runner': RunnerConfig(out_dir=str(tmp_path / 'f502_ll'), stop_on_finished=True),
        '_explicit_ring_tuning_record': None, '_ring_tuning_record': None,
    }
    named_state = {
        'cluster': base.cluster, 'parallelism': base.parallelism, 'topology': base.topology,
        'collective': one_srv, 'network': base.network,
        'runner': RunnerConfig(out_dir=str(tmp_path / 'f502_named'), stop_on_finished=True),
        'intra_server': base.intra_server, 'scenario_profile': 'h200_rail',
        '_explicit_ring_tuning_record': None, '_explicit_overridden_hardware_fields': None,
        '_ring_tuning_record': copy.deepcopy(base.ring_tuning_record),
        '_overridden_hardware_fields': (),
        '_profile_is_builtin': True, '_profile_stock': copy.deepcopy(base._profile_stock),
    }

    sc_exp = load_8f1d_state(anon_exp_state)
    sc_ll = load_8f1d_state(anon_ll_state)
    sc_named = load_8f1d_state(named_state)

    r_exp = predict_collective_time(sc_exp)
    r_ll = predict_collective_time(sc_ll)
    assert r_exp['assumptions']['protocol_source'] == 'tuning_record'
    assert abs(r_exp['predicted_time_ms'] * 1000.0 - 13.05298) < 1e-4
    assert r_ll['assumptions']['protocol_source'] == 'll_only'
    assert abs(r_ll['predicted_time_ms'] * 1000.0 - 9.55298) < 1e-4
    # Explicit anonymous survives replace; named detaches cleanly on replace(scenario_profile=None).
    assert replace(sc_exp, runner=RunnerConfig(seed=3)).ring_tuning_record == base.ring_tuning_record
    detached = replace(
        sc_named, scenario_profile=None,
        runner=RunnerConfig(out_dir=str(tmp_path / 'f502_det'), stop_on_finished=True),
    )
    assert detached.ring_tuning_record is None
    assert abs(predict_collective_time(detached)['predicted_time_ms'] * 1000.0 - 9.55298) < 1e-4


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_custom_file_backed_stock_snapshot_freezes_speed_and_delays_against_inplace_edits(tmp_path, capsys):
    @dataclass(frozen=True)
    class Rail3Topology(TopologyConfig):
        rail3_topo_file: str = ''

    sizes = [163840, 480, 960]
    r3 = tmp_path / 'f503_stock.topo'

    def write_r3(gbps: str, link_ns: int = 800, sw_ns: int = 800):
        r3.write_text(
            f'Type Rail3\nPods 1\nPodsize 16\nGpusPerServer 8\nServersPerTor 2\n'
            f'TorUp 4\nAggCount 4\nAggUp 4\nLinkSpeedGbps {gbps}\n'
            f'LinkLatencyNs {link_ns}\nSwitchLatencyNs {sw_ns}\n'
        )

    write_r3('400', 800, 800)
    name = 'f503_custom_rail3_test'
    name_frac = 'f503_custom_rail3_frac_test'

    def make_builder(mbps: int):
        def _b(*, servers, collective, parallelism, network=None, runner=None):
            return scenario_template(
                cluster=ClusterConfig(servers=servers, gpus_per_server=8),
                topology=Rail3Topology(kind='rail3', paths=8, rail3_topo_file=str(r3)),
                collective=collective,
                parallelism=parallelism,
                network=network or NetworkConfig(linkspeed_mbps=mbps, cwnd=64, rail_selection='receiver_gpu'),
                runner=runner,
                intra_server=intra_h200_nvlink(),
            )
        return _b

    coll = CollectiveConfig(
        kind='allgather', tensor_bytes=sizes, domain_dims=('EP',),
        placement_order=('EP',), allgather_model='nccl_ring', nchannels=16,
    )
    par = ParallelismConfig(ep=16)

    try:
        register_scenario_profile(name, make_builder(400_000), overwrite=True)
        sc = get_scenario_profile_builder(name)(servers=2, collective=coll, parallelism=par)
        saved_spec = sc.to_runner_spec()
        assert saved_spec['scenario_profile_stock']['effective_linkspeed_bps'] == 400_000_000_000
        assert saved_spec['scenario_profile_stock']['effective_delays_us'] == [0.8, 0.8, 0.8, 0.8]

        cli = ['--topology', 'rail3', '--rail3-topo-file', str(r3)]
        rc0, _, out0, _ = _run_cli(saved_spec, cli, tmp_path, 'f503_base', capsys)
        assert rc0 == 0
        j0 = json.loads(out0)
        assert j0['overridden_hardware_fields'] == []

        # Edit LinkSpeedGbps in place from 400 -> 200 between runs: must disclose network.linkspeed_mbps.
        write_r3('200', 800, 800)
        rc1, _, out1, _ = _run_cli(saved_spec, cli, tmp_path, 'f503_edit200', capsys)
        assert rc1 == 0
        j1 = json.loads(out1)
        assert j1['overridden_hardware_fields'] == ['network.linkspeed_mbps']
        assert j1['makespan_us'] > j0['makespan_us']

        # Edit LinkLatencyNs in place from 800 -> 2000: must disclose topology.latency_ns.
        write_r3('400', 2000, 800)
        rc2, _, out2, _ = _run_cli(saved_spec, cli, tmp_path, 'f503_editlat', capsys)
        assert rc2 == 0
        assert json.loads(out2)['overridden_hardware_fields'] == ['topology.latency_ns']

        # Restore original values: returns cleanly to [].
        write_r3('400', 800, 800)
        rc3, _, out3, _ = _run_cli(saved_spec, cli, tmp_path, 'f503_rest', capsys)
        assert rc3 == 0
        j3 = json.loads(out3)
        assert j3['overridden_hardware_fields'] == []
        assert j3['makespan_us'] == j0['makespan_us']

        # Fractional stock 1.0004 Gb/s frozen at export: unchanged -> []; in-place edit to 1.0 -> network.linkspeed_mbps.
        write_r3('1.0004', 800, 800)
        register_scenario_profile(name_frac, make_builder(1000), overwrite=True)
        frac_spec = get_scenario_profile_builder(name_frac)(servers=2, collective=coll, parallelism=par).to_runner_spec()
        assert frac_spec['scenario_profile_stock']['effective_linkspeed_bps'] == 1_000_400_000
        rc_f0, _, out_f0, _ = _run_cli(frac_spec, cli, tmp_path, 'f503_frac0', capsys)
        assert rc_f0 == 0 and json.loads(out_f0)['overridden_hardware_fields'] == []
        write_r3('1.0', 800, 800)
        rc_f1, _, out_f1, _ = _run_cli(frac_spec, cli, tmp_path, 'f503_frac1', capsys)
        assert rc_f1 == 0 and json.loads(out_f1)['overridden_hardware_fields'] == ['network.linkspeed_mbps']
    finally:
        _SCENARIO_PROFILE_REGISTRY.pop(name, None)
        _SCENARIO_PROFILE_REGISTRY.pop(name_frac, None)


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_subnormal_erange_preflight_matches_native_stod_and_preserves_sentinel(tmp_path, capsys):
    from collective_sim_core.fabric_config import _stod_finite_py_fallback

    for raw, ok in (
        (b'1e-310', False), (b'0x1.1p-1074', False), (b'1e-400', False), (b'0x1p-10000', False),
        (b'0x1p-1023', True), (b'0x1p-1074', True), (b'0', True), (b'0x0p-10000', True),
    ):
        assert (runner._stod_finite(raw) is not None) is ok
        assert (_stod_finite_py_fallback(raw) is not None) is ok
        assert runner._stod_finite(raw) == _stod_finite_py_fallback(raw)

    sizes = [163840, 480, 960]
    base_h200 = Scenario.from_dict(data(sizes, 16, 2, 'h200_rail', nchannels=16)).to_runner_spec()
    for tag, first_val, expect_rc in (
        ('dec_sub', '1e-310', 2),
        ('hex_inexact', '0x1.1p-1074', 2),
        ('zero_uf', '1e-400', 2),
        ('hex_exact', '0x1p-1023', 0),
        ('zero', '0', 0),
        ('hex_zero', '0x0p-10000', 0),
    ):
        r3 = tmp_path / f'f504_{tag}.topo'
        r3.write_text(
            f'Type Rail3\nPods 1\nPodsize 16\nGpusPerServer 8\nServersPerTor 2\n'
            f'TorUp 4\nAggCount 4\nAggUp 4\nLinkSpeedGbps {first_val}\nLinkSpeedGbps 400\n'
            f'LinkLatencyNs 800\nSwitchLatencyNs 800\n'
        )
        out_dir = tmp_path / f'f504_out_{tag}'
        out_dir.mkdir(parents=True, exist_ok=True)
        sentinel = out_dir / 'tm.cm'
        sentinel.write_bytes(b'KEEP')
        spec_p = tmp_path / f'f504_spec_{tag}.json'
        spec_p.write_text(json.dumps(base_h200))
        rc = runner.main([
            '--spec', str(spec_p), '--no-build', '--out-dir', str(out_dir), '--stop-on-finished',
            '--topology', 'rail3', '--rail3-topo-file', str(r3),
        ])
        capsys.readouterr()
        assert rc == expect_rc
        if expect_rc == 2:
            assert sentinel.read_bytes() == b'KEEP'
        else:
            assert len(sentinel.read_bytes()) > 4


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_lookup_key_typed_sequence_discrimination_preserves_cache_invariance(tmp_path):
    from collective_sim_core.schema import _stock_lookup_key

    sizes = [163840, 480, 960]
    name = 'f601_typed_seq_cache_test'
    par = ParallelismConfig(ep=16)

    # Distinct typed sequences (bool vs int, 2D bool vs int, float vs int) must never collide.
    for lp_a, lp_b in (
        ({'ports': [True, False]}, {'ports': [1, 0]}),
        ({'grid': [[True, False], [False, True]]}, {'grid': [[1, 0], [0, 1]]}),
        ({'scale': [1.0, 0.0]}, {'scale': [1, 0]}),
    ):
        ca = CollectiveConfig(
            kind='allgather', tensor_bytes=sizes, domain_dims=('EP',),
            placement_order=('EP',), allgather_model='nccl_ring', nchannels=16,
            local_parameters=lp_a,
        )
        cb = CollectiveConfig(
            kind='allgather', tensor_bytes=sizes, domain_dims=('EP',),
            placement_order=('EP',), allgather_model='nccl_ring', nchannels=16,
            local_parameters=lp_b,
        )
        assert _stock_lookup_key(name, 2, ca, par) != _stock_lookup_key(name, 2, cb, par)

    # NaN in local_parameters produces a self-equal lookup key.
    cnan = CollectiveConfig(
        kind='allgather', tensor_bytes=sizes, domain_dims=('EP',),
        placement_order=('EP',), allgather_model='nccl_ring', nchannels=16,
        local_parameters={'x': float('nan')},
    )
    assert _stock_lookup_key(name, 2, cnan, par) == _stock_lookup_key(name, 2, cnan, par)

    # Exact Codex F601 reproducer across all 4 cold/warm x from_dict/registry paths.
    def run_variant(warm_first: bool, use_registry: bool, lp_outer: dict, lp_child: dict, tag: str) -> float:
        cached = {}

        def get_child():
            if 'child' not in cached:
                cached['child'] = Scenario.from_dict(dict(
                    data(sizes, 16, 2, name, nchannels=16, local_parameters=lp_child),
                    network={'linkspeed_mbps': 200_000},
                ))
            return cached['child']

        def builder(*, servers, collective, parallelism, network=None, runner=None):
            if collective.local_parameters == lp_child and repr(collective.local_parameters) == repr(lp_child):
                speed = 400_000
            else:
                ch = get_child()
                speed = 400_000 if 'network.linkspeed_mbps' in ch.overridden_hardware_fields else 200_000
            return scenario_template(
                cluster=ClusterConfig(servers=servers, gpus_per_server=8),
                topology=topology_rail_optimized(servers=servers, gpus_per_server=8),
                collective=collective,
                parallelism=parallelism,
                network=network or NetworkConfig(linkspeed_mbps=speed, rail_selection='receiver_gpu'),
                runner=runner,
                intra_server=intra_h200_nvlink(),
                scenario_profile=name,
            )

        register_scenario_profile(name, builder, overwrite=True)
        try:
            if warm_first:
                get_child()
            out_dir = str(tmp_path / tag)
            if use_registry:
                sc = get_scenario_profile_builder(name)(
                    servers=2,
                    parallelism=par,
                    collective=CollectiveConfig(
                        kind='allgather', tensor_bytes=sizes, domain_dims=('EP',),
                        placement_order=('EP',), allgather_model='nccl_ring', nchannels=16,
                        local_parameters=lp_outer,
                    ),
                    runner=RunnerConfig(build=False, stop_on_finished=True, out_dir=out_dir),
                )
            else:
                sc = Scenario.from_dict(dict(
                    data(sizes, 16, 2, name, nchannels=16, local_parameters=lp_outer),
                    runner={'build': False, 'stop_on_finished': True, 'out_dir': out_dir},
                ))
            ch = cached['child']
            assert ch._profile_stock['network']['linkspeed_mbps'] == 400_000
            assert 'network.linkspeed_mbps' in ch.overridden_hardware_fields
            assert sc.network.linkspeed_mbps == 400_000
            res = predict_collective_time(sc)
            assert res['raw_runner_payload']['finished_flows'] == 4320
            assert res['raw_runner_payload']['tm_total_bytes'] == 2 * 15 * 2 * sum(sizes)
            return res['predicted_time_ms'] * 1000.0
        finally:
            _SCENARIO_PROFILE_REGISTRY.pop(name, None)

    for pair_tag, lp_outer, lp_child in (
        ('1d', {'ports': [1, 0]}, {'ports': [True, False]}),
        ('2d', {'grid': [[1, 0], [0, 1]]}, {'grid': [[True, False], [False, True]]}),
        ('flt', {'scale': [1, 0]}, {'scale': [1.0, 0.0]}),
    ):
        vals = [
            run_variant(warm, reg, lp_outer, lp_child, f'f601_{pair_tag}_{int(warm)}_{int(reg)}')
            for warm in (False, True) for reg in (False, True)
        ]
        assert len(set(vals)) == 1
        assert abs(vals[0] - 37.7725) < 1e-3, vals

    # 256x256 exact-int list and array('Q') matrices keep C-speed construction.
    for tag, mat in (
        ('list', [[0 if i == j else 64 for j in range(256)] for i in range(256)]),
        ('array', [array.array('Q', [0 if i == j else 64 for j in range(256)]) for i in range(256)]),
    ):
        d256 = {
            'scenario_profile': 'h200_rail',
            'cluster': {'servers': 32, 'gpus_per_server': 8},
            'parallelism': {'ep': 256},
            'collective': {
                'kind': 'alltoall', 'alltoall_model': 'nccl_pairwise',
                'tensor_bytes': mat, 'domain_dims': ['EP'], 'placement_order': ['EP'],
            },
        }
        times_ms = []
        for _ in range(5):
            t0 = time.perf_counter()
            Scenario.from_dict(d256)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert statistics.median(times_ms) < 100.0, (tag, times_ms)


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_legacy_file_backed_stock_snapshot_without_frozen_baseline_rejected_pre_outdir(tmp_path, capsys):
    @dataclass(frozen=True)
    class Rail3Topology(TopologyConfig):
        rail3_topo_file: str = ''

    sizes = [163840, 480, 960]
    r3 = tmp_path / 'f602_200g.topo'
    r3.write_text(
        'Type Rail3\nPods 1\nPodsize 16\nGpusPerServer 8\nServersPerTor 2\n'
        'TorUp 4\nAggCount 4\nAggUp 4\nLinkSpeedGbps 200\n'
        'LinkLatencyNs 800\nSwitchLatencyNs 800\n'
    )
    name = 'f602_custom_rail3_test'

    def builder(*, servers, collective, parallelism, network=None, runner=None):
        return scenario_template(
            cluster=ClusterConfig(servers=servers, gpus_per_server=8),
            topology=Rail3Topology(kind='rail3', paths=8, rail3_topo_file=str(r3)),
            collective=collective,
            parallelism=parallelism,
            network=network or NetworkConfig(linkspeed_mbps=400_000, cwnd=64, rail_selection='receiver_gpu'),
            runner=runner,
            intra_server=intra_h200_nvlink(),
        )

    coll = CollectiveConfig(
        kind='allgather', tensor_bytes=sizes, domain_dims=('EP',),
        placement_order=('EP',), allgather_model='nccl_ring', nchannels=16,
    )
    par = ParallelismConfig(ep=16)

    try:
        register_scenario_profile(name, builder, overwrite=True)
        head_spec = get_scenario_profile_builder(name)(servers=2, collective=coll, parallelism=par).to_runner_spec()
        cli = ['--topology', 'rail3', '--rail3-topo-file', str(r3)]
        rc_h, _, out_h, _ = _run_cli(head_spec, cli, tmp_path, 'f602_head', capsys)
        assert rc_h == 0
        jh = json.loads(out_h)
        assert jh['overridden_hardware_fields'] == []
        assert jh['tm_total_bytes'] == 2 * 15 * 2 * sum(sizes)
        assert abs(jh['makespan_us'] - 45.0288) < 0.05

        # Legacy 1216c1b9-shaped snapshot missing frozen fields (and corrupted bool/NaN variants) must exit 2
        # before touching pre-seeded tm.cm sentinel.
        for tag, mutator in (
            ('missing_both', lambda s: (s.pop('effective_linkspeed_bps', None), s.pop('effective_delays_us', None))),
            ('missing_speed', lambda s: s.pop('effective_linkspeed_bps', None)),
            ('bool_speed', lambda s: s.__setitem__('effective_linkspeed_bps', True)),
            ('bad_delays', lambda s: s.__setitem__('effective_delays_us', [0.8, 0.8])),
        ):
            bad_spec = json.loads(json.dumps(head_spec))
            mutator(bad_spec['scenario_profile_stock'])
            out_dir = tmp_path / f'f602_{tag}'
            out_dir.mkdir(parents=True, exist_ok=True)
            sentinel = out_dir / 'tm.cm'
            sentinel.write_bytes(b'KEEP')
            spec_p = tmp_path / f'f602_{tag}.json'
            spec_p.write_text(json.dumps(bad_spec))
            rc = runner.main([
                '--spec', str(spec_p), '--no-build', '--out-dir', str(out_dir), '--stop-on-finished', *cli,
            ])
            captured = capsys.readouterr()
            assert rc == 2 and 're-export' in captured.err
            assert sentinel.read_bytes() == b'KEEP'
    finally:
        _SCENARIO_PROFILE_REGISTRY.pop(name, None)


def test_unreadable_explicit_stock_fabric_file_fails_snapshot_creation(tmp_path):
    @dataclass(frozen=True)
    class Rail3Topology(TopologyConfig):
        rail3_topo_file: str = ''

    @dataclass(frozen=True)
    class RailOcsTopology(TopologyConfig):
        ocs_topo_file: str = ''

    bad_speed = tmp_path / 'f603_bad_speed.topo'
    bad_speed.write_text('Type Rail3\nPods 1\nPodsize 16\nGpusPerServer 8\nLinkSpeedGbps bad\n')
    no_gpu = tmp_path / 'f603_no_gpu.topo'
    no_gpu.write_text('Type Rail3\nPods 1\nPodsize 16\nLinkSpeedGbps 400\n')
    missing = tmp_path / 'f603_missing.topo'
    fifo = tmp_path / 'f603.fifo'
    os.mkfifo(fifo)
    ocs_no_spd = tmp_path / 'f603_ocs_nospd.topo'
    ocs_no_spd.write_text('Type RailOCS\nServers 2\nGpusPerServer 8\nPlanes 8\n')

    coll = CollectiveConfig(
        kind='allgather', tensor_bytes=[163840, 480, 960], domain_dims=('EP',),
        placement_order=('EP',), allgather_model='nccl_ring', nchannels=16,
    )
    par = ParallelismConfig(ep=16)

    for tag, topo_obj in (
        ('bad_speed', Rail3Topology(kind='rail3', paths=8, rail3_topo_file=str(bad_speed))),
        ('no_gpu', Rail3Topology(kind='rail3', paths=8, rail3_topo_file=str(no_gpu))),
        ('missing', Rail3Topology(kind='rail3', paths=8, rail3_topo_file=str(missing))),
        ('fifo', Rail3Topology(kind='rail3', paths=8, rail3_topo_file=str(fifo))),
        ('ocs_no_spd', RailOcsTopology(kind='rail_ocs', paths=8, ocs_topo_file=str(ocs_no_spd))),
    ):
        pname = f'f603_err_{tag}'
        try:
            register_scenario_profile(
                pname,
                lambda *, servers, collective, parallelism, network=None, runner=None, _t=topo_obj: scenario_template(
                    cluster=ClusterConfig(servers=servers, gpus_per_server=8),
                    topology=_t, collective=collective, parallelism=parallelism,
                    network=network or NetworkConfig(linkspeed_mbps=400_000, cwnd=64, rail_selection='receiver_gpu'),
                    runner=runner, intra_server=intra_h200_nvlink(),
                ),
                overwrite=True,
            )
            with pytest.raises(ValueError):
                get_scenario_profile_builder(pname)(servers=2, collective=coll, parallelism=par)
        finally:
            _SCENARIO_PROFILE_REGISTRY.pop(pname, None)

    # Omitted/empty optional stock fabric path still builds cleanly.
    pname_ok = 'f603_empty_ok'
    try:
        register_scenario_profile(
            pname_ok,
            lambda *, servers, collective, parallelism, network=None, runner=None: scenario_template(
                cluster=ClusterConfig(servers=servers, gpus_per_server=8),
                topology=Rail3Topology(kind='rail3', paths=8, rail3_topo_file=''),
                collective=collective, parallelism=parallelism,
                network=network or NetworkConfig(linkspeed_mbps=400_000, cwnd=64, rail_selection='receiver_gpu'),
                runner=runner, intra_server=intra_h200_nvlink(),
            ),
            overwrite=True,
        )
        sc_ok = get_scenario_profile_builder(pname_ok)(servers=2, collective=coll, parallelism=par)
        assert sc_ok._profile_stock['effective_linkspeed_bps'] == 400_000_000_000
    finally:
        _SCENARIO_PROFILE_REGISTRY.pop(pname_ok, None)


@pytest.mark.skipif(not (REPO/'sim/datacenter/htsim_ndp').is_file(), reason='needs htsim_ndp')
def test_fallback_and_libc_stod_match_dbl_min_rounding_and_huge_zero_exponents(tmp_path, capsys, monkeypatch):
    import collective_sim_core.fabric_config as fc

    cases = (
        ('dec_round_min_err', '2.2250738585072012e-308', 2),
        ('dec_edge_err', '2.2250738585072012595e-308', 2),
        ('hex_round_min_err', '0x0.fffffffffffff8p-1022', 2),
        ('hex_neg_round_min_err', '-0x0.fffffffffffff8p-1022', 2),
        ('hex_edge_err', '0x0.fffffffffffffbffffp-1022', 2),
        ('dec_sub', '1e-310', 2),
        ('hex_inexact', '0x1.1p-1074', 2),
        ('zero_uf', '1e-400', 2),
        ('dec_edge_ok', '2.2250738585072012596e-308', 0),
        ('dec_round_min_ok', '2.2250738585072013e-308', 0),
        ('hex_edge_ok', '0x0.fffffffffffffcp-1022', 0),
        ('hex_dbl_min', '0x1p-1022', 0),
        ('hex_above_min', '0x1.0000000000000001p-1022', 0),
        ('hex_exact_sub', '0x1p-1023', 0),
        ('hex_min_sub', '0x1p-1074', 0),
        ('zero', '0', 0),
        ('hex_zero_neg_huge', '0x0p-10000', 0),
        ('hex_zero_pos_huge', '0x0p+999999999999', 0),
        ('dec_zero_pos_huge', '0e+999999999999', 0),
        ('f402_dec', '400', 0),
        ('f402_hex', '0x1.9p8', 0),
        ('f402_long', '0.' + '0' * 520 + '4e523', 0),
    )

    for _, raw_s, expect_rc in cases:
        raw_b = raw_s.encode('ascii')
        v_libc = fc._stod_finite(raw_b)
        v_py = fc._stod_finite_py_fallback(raw_b)
        assert (v_libc is not None) is (expect_rc == 0), (raw_s, v_libc)
        assert (v_py is not None) is (expect_rc == 0), (raw_s, v_py)
        assert v_libc == v_py, (raw_s, v_libc, v_py)

    # End-to-end sentinel test under both native libc strtod_l AND forced pure-Python fallback.
    sizes = [163840, 480, 960]
    base_h200 = Scenario.from_dict(data(sizes, 16, 2, 'h200_rail', nchannels=16)).to_runner_spec()
    sentinel_cases = (
        ('dec_min_err', '2.2250738585072012e-308', 2),
        ('hex_min_err', '0x0.fffffffffffff8p-1022', 2),
        ('dec_min_ok', '2.2250738585072013e-308', 0),
        ('hex_min_ok', '0x1p-1022', 0),
        ('hex_zero_huge', '0x0p+999999999999', 0),
    )
    for mode in ('libc', 'fallback'):
        with monkeypatch.context() as mp:
            if mode == 'fallback':
                mp.setattr(fc, '_C_STRTOD_L', None)
            for tag, first_val, expect_rc in sentinel_cases:
                r3 = tmp_path / f'f604_{mode}_{tag}.topo'
                r3.write_text(
                    f'Type Rail3\nPods 1\nPodsize 16\nGpusPerServer 8\nServersPerTor 2\n'
                    f'TorUp 4\nAggCount 4\nAggUp 4\nLinkSpeedGbps {first_val}\nLinkSpeedGbps 400\n'
                    f'LinkLatencyNs 800\nSwitchLatencyNs 800\n'
                )
                out_dir = tmp_path / f'f604_out_{mode}_{tag}'
                out_dir.mkdir(parents=True, exist_ok=True)
                sentinel = out_dir / 'tm.cm'
                sentinel.write_bytes(b'KEEP')
                spec_p = tmp_path / f'f604_spec_{mode}_{tag}.json'
                spec_p.write_text(json.dumps(base_h200))
                rc = runner.main([
                    '--spec', str(spec_p), '--no-build', '--out-dir', str(out_dir), '--stop-on-finished',
                    '--topology', 'rail3', '--rail3-topo-file', str(r3),
                ])
                capsys.readouterr()
                assert rc == expect_rc, (mode, tag, rc)
                if expect_rc == 2:
                    assert sentinel.read_bytes() == b'KEEP'
                else:
                    assert len(sentinel.read_bytes()) > 4


def test_stock_fabric_snapshot_enforces_gpus_per_server_equality(tmp_path):
    from collective_sim_core.fabric_config import resolve_stock_fabric_hardware

    @dataclass(frozen=True)
    class Rail3Topology(TopologyConfig):
        rail3_topo_file: str = ''

    @dataclass(frozen=True)
    class RailOcsTopology(TopologyConfig):
        ocs_topo_file: str = ''

    checked_in_rail3 = REPO / 'sim/datacenter/topologies/rail3_p2_pod256_tu32_aggs32_aggu8_sw0.topo'
    rail3_zero = tmp_path / 'f703_zero_gpu.topo'
    rail3_zero.write_text('Type Rail3\nPods 1\nPodsize 16\nGpusPerServer 0\nLinkSpeedGbps 400\n')
    rail3_four = tmp_path / 'f703_four_gpu.topo'
    rail3_four.write_text('Type Rail3\nPods 1\nPodsize 8\nGpusPerServer 4\nLinkSpeedGbps 400\n')
    ocs_explicit = tmp_path / 'f703_ocs_explicit.topo'
    ocs_explicit.write_text('Type RailOCS\nServers 2\nGpusPerServer 8\nPlanes 8\nLinkSpeedGbps 400\n')
    ocs_default = tmp_path / 'f703_ocs_default.topo'
    ocs_default.write_text('Type RailOCS\nServers 2\nPlanes 8\nLinkSpeedGbps 400\n')

    net = NetworkConfig(linkspeed_mbps=400_000, cwnd=64, rail_selection='receiver_gpu')
    coll = CollectiveConfig(
        kind='allgather', tensor_bytes=[163840, 480, 960], domain_dims=('EP',),
        placement_order=('EP',), allgather_model='nccl_ring', nchannels=16,
    )

    def build(pname, topo, gpus_per_server):
        register_scenario_profile(
            pname,
            lambda *, servers, collective, parallelism, network=None, runner=None, _t=topo, _g=gpus_per_server: scenario_template(
                cluster=ClusterConfig(servers=servers, gpus_per_server=_g),
                topology=_t, collective=collective, parallelism=parallelism,
                network=network or net, runner=runner, intra_server=intra_h200_nvlink(),
            ),
            overwrite=True,
        )
        return get_scenario_profile_builder(pname)(servers=2, collective=coll, parallelism=ParallelismConfig(ep=2 * gpus_per_server))

    pnames = (
        ('f703_rail3_mismatch', Rail3Topology(kind='rail3', paths=8, rail3_topo_file=str(checked_in_rail3)), 4,
         'has GpusPerServer 8, but the job has gpus_per_server=4'),
        ('f703_rail3_zero', Rail3Topology(kind='rail3', paths=8, rail3_topo_file=str(rail3_zero)), 8,
         'has GpusPerServer 0, but the job has gpus_per_server=8'),
        ('f703_ocs_explicit_mismatch', RailOcsTopology(kind='rail_ocs', paths=8, ocs_topo_file=str(ocs_explicit)), 4,
         'has GpusPerServer 8, but the job has gpus_per_server=4'),
        ('f703_ocs_default_mismatch', RailOcsTopology(kind='rail_ocs', paths=8, ocs_topo_file=str(ocs_default)), 4,
         'has GpusPerServer 8, but the job has gpus_per_server=4'),
    )
    ok_names = ('f703_rail3_ok', 'f703_rail3_four_ok', 'f703_ocs_explicit_ok', 'f703_ocs_default_ok')
    try:
        for pname, topo_obj, gpus, err_msg in pnames:
            with pytest.raises(ValueError, match=err_msg):
                build(pname, topo_obj, gpus)

        sc_rail3 = build('f703_rail3_ok', Rail3Topology(kind='rail3', paths=8, rail3_topo_file=str(checked_in_rail3)), 8)
        spec_rail3 = sc_rail3.to_runner_spec()
        assert spec_rail3['scenario_profile_stock']['gpus_per_server'] == 8
        assert sc_rail3._profile_stock['gpus_per_server'] == 8

        sc_rail3_4 = build('f703_rail3_four_ok', Rail3Topology(kind='rail3', paths=8, rail3_topo_file=str(rail3_four)), 4)
        assert sc_rail3_4.to_runner_spec()['scenario_profile_stock']['gpus_per_server'] == 4

        sc_ocs_exp = build('f703_ocs_explicit_ok', RailOcsTopology(kind='rail_ocs', paths=8, ocs_topo_file=str(ocs_explicit)), 8)
        assert sc_ocs_exp._profile_stock['gpus_per_server'] == 8

        sc_ocs_def = build('f703_ocs_default_ok', RailOcsTopology(kind='rail_ocs', paths=8, ocs_topo_file=str(ocs_default)), 8)
        assert sc_ocs_def._profile_stock['gpus_per_server'] == 8
        assert resolve_stock_fabric_hardware({'kind': 'rail_ocs', 'ocs_topo_file': str(ocs_default)}, {'linkspeed_mbps': 400_000}, 8)[0] == 400_000_000_000
    finally:
        for pname, *_ in pnames:
            _SCENARIO_PROFILE_REGISTRY.pop(pname, None)
        for ok_name in ok_names:
            _SCENARIO_PROFILE_REGISTRY.pop(ok_name, None)


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='needs htsim_ndp')
@pytest.mark.parametrize('topology', ['rail_ocs', 'rail_ocs3'])
def test_relative_optical_schedules_use_caller_directory(tmp_path, monkeypatch, capsys, topology):
    from test_rail_selection import FABRIC_FILES, STATES_EIGHT, one_transfer_on_a_fabric_file

    caller = tmp_path / 'caller with spaces'
    caller.mkdir()
    monkeypatch.chdir(caller)
    spec_path, fabric = one_transfer_on_a_fabric_file(Path('.'), topology, STATES_EIGHT, 8, 'sender_gpu')
    relative_topo = Path('external fabric.topo')
    fabric.rename(relative_topo)
    spec = json.loads(spec_path.read_text())
    spec['topology'][FABRIC_FILES[topology][0]] = str(relative_topo)
    rc, out, stdout, stderr = _run_cli(spec, [], Path('.'), 'optical replay', capsys)
    assert rc == 0, stderr
    result = json.loads(stdout)
    assert result['finished_flows'] == result['expected_flows'] == 1
    assert (out / 'idmap.txt').stat().st_size > 0
    assert not Path('idmap.txt').exists()


@pytest.fixture
def custom_binding_profile():
    name = 'test_custom_effective_binding'
    register_scenario_profile(name, scenario_profile_h200_rail)
    try:
        yield name
    finally:
        _SCENARIO_PROFILE_REGISTRY.pop(name)


@pytest.fixture
def custom_binding_spec(custom_binding_profile):
    def export(kind, payload=8192, servers=4, **fields):
        src = data(payload, servers * 8, servers, custom_binding_profile, kind=kind, **fields)
        if fields.get('exclude_intra_server') is False:
            src['intra_server'] = {'model': 'legacy_fabric'}
        return Scenario.from_dict(src).to_runner_spec()
    return export


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='needs htsim_ndp')
@pytest.mark.parametrize('kind,payload', [('allgather', 8192), ('allgather', [8192, 24]),
                                          ('reducescatter', [8192]), ('p2p', 8192)])
def test_custom_profile_equal_bindings_replay_identically(custom_binding_spec, kind, payload, tmp_path, capsys):
    fields = {'p2p_dst_index': 8} if kind == 'p2p' else {'participant_ranks': [0, 8]}
    spec = custom_binding_spec(kind, payload, exclude_intra_server=False, **fields)
    # Exercise inferred/default values as well as explicit values from the export.
    spec['job'].pop('servers')
    spec['collective'].pop('exclude_intra_server')
    extra = (['--p2p-dst-index', '8', '--p2p-direction', 'forward'] if kind == 'p2p' else
             ['--participant-ranks', '0,8', '--nchannels', '16', f'--{kind}-model', 'nccl_ring'])
    flags = ['--servers', '4', '--gpus-per-server', '8', '--domain-dims', 'ep', '--placement-order', ' ep ',
             '--no-exclude-intra-server', *extra]
    results = []
    for label, cli in [('saved', []), ('repeated', flags)]:
        rc, out, stdout, stderr = _run_cli(spec, cli, tmp_path, label, capsys)
        assert rc == 0, stderr
        payload_out = json.loads(stdout)
        assert payload_out['finished_flows'] == payload_out['expected_flows'] > 0
        results.append(((out / 'tm.cm').read_bytes(), {k: v for k, v in payload_out.items()
                                                       if k not in ('out_dir', 'out_log', 'err_log')}))
    assert results[0] == results[1]


@pytest.mark.parametrize('kind,fields,flags', [
    ('p2p', {'p2p_dst_index': 8}, ['--p2p-dst-index', '16']),
    ('p2p', {}, ['--p2p-src-index', '2']), ('p2p', {}, ['--p2p-direction', 'bidir']),
    ('allgather', {'exclude_intra_server': False}, ['--exclude-intra-server']),
    ('allgather', {}, ['--no-exclude-intra-server']), ('allgather', {}, ['--nchannels', '8']),
    ('allreduce', {'use_triggers': False}, ['--use-triggers']), ('allreduce', {}, ['--no-use-triggers']),
    ('allreduce', {}, ['--nchannels', '8']), ('allreduce', {}, ['--allreduce-model', 'ring_steps']),
    ('reducescatter', {}, ['--reducescatter-model', 'ring_steps']),
    ('alltoall', {}, ['--alltoall-channels', '1']), ('alltoall', {}, ['--alltoall-chunk-bytes', '512']),
    ('alltoall', {}, ['--alltoall-chunk-inflight-per-peer', '4']),
])
def test_custom_profile_binding_changes_fail_before_output(custom_binding_spec, kind, fields, flags, tmp_path, capsys):
    spec = custom_binding_spec(kind, **fields)
    rc, out, _, stderr = _run_cli(spec, flags, tmp_path, 'changed', capsys)
    assert rc == 2 and 'process-local' in stderr and not out.exists()


@pytest.mark.parametrize('meta', ['custom', 'legacy', 'anonymous'])
def test_metadata_guard_scans_hardware_only_for_hardware_flags(custom_binding_spec, tmp_path, meta):
    from contextlib import nullcontext
    from unittest.mock import patch
    from test_rail_selection import STATES_EIGHT, one_transfer_on_a_fabric_file

    _, fabric = one_transfer_on_a_fabric_file(tmp_path, 'rail3', STATES_EIGHT, 8, 'sender_gpu')
    spec = custom_binding_spec('allgather', servers=2, participant_ranks=[0, 8])
    spec['topology'].update(type='rail3', rail3_topo_file=str(fabric))
    spec['collective']['ring_tuning_record'] = {'LL': [1, 400], 'LL128': [0, 0], 'Simple': [1, 200]}
    if meta == 'legacy':
        spec.pop('scenario_profile')
    elif meta == 'anonymous':
        spec['scenario_profile'] = None
    parser = runner._runner_parser()
    for cli in ([], ['--reducescatter-model', 'hierarchical'], ['--mtu', '1500', '--q', '32']):
        args = parser.parse_args(cli)
        flags = {key for key in runner._TRACKED_CLI_FLAGS if getattr(args, key) is not None}
        runner._merge_spec_into_args(args, spec)
        runner._normalize_runner_binding(args, spec, cli_nchannels=None)
        conflict = meta != 'custom' and 'mtu' in flags
        expected = pytest.raises(ValueError, match='scenario_profile') if conflict else nullcontext()
        with patch.object(runner, '_resolve_effective_runner_hardware', wraps=runner._resolve_effective_runner_hardware) as hw, \
             patch.object(runner, '_read_fabric_file_settings', wraps=runner._read_fabric_file_settings) as read, expected:
            runner._resolve_runner_group_profile(args, spec, parser=parser, cli_flags=flags, cli_nvlink_bw_GBps=None,
                                                 cwnd_was_derived=False, paths_was_derived=False, rail_ocs_gen=None)
        assert hw.call_count == read.call_count == int(conflict)


@pytest.mark.parametrize('kind', ['allgather', 'reducescatter'])
@pytest.mark.parametrize('payload', [8192, [8192]], ids=['scalar', 'singleton'])
@pytest.mark.parametrize('bad', [16.5, True, False, 0.0, -1])
def test_scalar_ring_channels_require_exact_positive_integer(tmp_path, capsys, kind, payload, bad):
    src = data(payload, kind=kind)
    spec = Scenario.from_dict(src).to_runner_spec()
    src['collective']['nchannels'] = spec['collective']['nchannels'] = bad
    with pytest.raises(ValueError, match='collective.nchannels'):
        Scenario.from_dict(src)
    rc, out, _, err = _run_cli(spec, [], tmp_path, 'bad_channels', capsys)
    assert rc == 2 and 'collective.nchannels' in err and not out.exists()


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='needs htsim_ndp')
@pytest.mark.parametrize('kind,payload', [('allgather', 8192), ('reducescatter', [8192])])
def test_unset_scalar_ring_channels_default_to_one(tmp_path, capsys, kind, payload):
    spec = Scenario.from_dict(data(payload, kind=kind, participant_ranks=[0, 8])).to_runner_spec()
    spec['collective'].pop('nchannels')
    matrices = []
    for channels in ('0', '1'):
        rc, out, stdout, err = _run_cli(spec, ['--nchannels', channels], tmp_path, channels, capsys)
        assert rc == 0, err
        result = json.loads(stdout)
        assert result['finished_flows'] == result['expected_flows'] == 2
        matrices.append((out / 'tm.cm').read_bytes())
    assert matrices[0] == matrices[1]


@pytest.mark.parametrize('section,field', [('job', 'servers'), ('parallel', 'cp'), ('parallel', 'dp'), ('parallel', 'ep')])
@pytest.mark.parametrize('bad', [False, 0.0])
def test_non_integer_zero_is_not_a_missing_job_dimension(tmp_path, capsys, section, field, bad):
    spec = Scenario.from_dict(data(8192)).to_runner_spec()
    spec[section][field] = bad
    rc, out, _, err = _run_cli(spec, [], tmp_path, 'bad_dimension', capsys)
    assert rc == 2 and f'{section}.{field} must be a positive integer' in err and not out.exists()


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='needs htsim_ndp')
@pytest.mark.parametrize('kind', ['allgather', 'reducescatter'])
@pytest.mark.parametrize('model,servers', [('ring_steps', 2), ('hierarchical_ring', 4)])
def test_custom_triggered_ring_binding(custom_binding_spec, kind, model, servers, tmp_path, capsys):
    spec = custom_binding_spec(kind, servers=servers, use_triggers=True, **{f'{kind}_model': model})
    rc, out, stdout, err = _run_cli(spec, ['--use-triggers'], tmp_path, 'equal', capsys)
    assert rc == 0, err
    result = json.loads(stdout)
    assert result['finished_flows'] == result['expected_flows'] > 0
    assert ' barrier count ' in (out / 'tm.cm').read_text()
    rc, out, _, err = _run_cli(spec, ['--no-use-triggers'], tmp_path, 'changed', capsys)
    assert rc == 2 and 'use_triggers' in err and not out.exists()


@pytest.fixture
def hierarchical_dp_spec(custom_binding_profile):
    def export(kind, ranks=None):
        src = data(8192, 16, 2, custom_binding_profile, kind=kind, domain_dims=['DP'],
                   placement_order=['TP', 'DP'], participant_ranks=ranks, use_triggers=True,
                   exclude_intra_server=False, **{f'{kind}_model': 'hierarchical'})
        src.update(parallelism={'tp': 8, 'dp': 2}, intra_server={'model': 'legacy_fabric'})
        return Scenario.from_dict(src).to_runner_spec()
    return export


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='needs htsim_ndp')
@pytest.mark.parametrize('kind', ['allgather', 'reducescatter'])
def test_plain_hierarchical_builds_layout_once(kind, tmp_path, capsys):
    from unittest.mock import patch

    src = data(8192, n=4, profile=None, kind=kind, **{f'{kind}_model': 'hierarchical'})
    spec = Scenario.from_dict(src).to_runner_spec()
    with patch.object(runner, '_build_layout', wraps=runner._build_layout) as layout:
        rc, _, stdout, err = _run_cli(spec, [], tmp_path, 'plain', capsys)
    assert rc == 0, err
    result = json.loads(stdout)
    assert result['finished_flows'] == result['expected_flows'] == 4
    assert layout.call_count == 1


def _hierarchical_spec(kind, topology):
    return {
        'job': {'nodes': 16, 'servers': 2, 'gpus_per_server': 8},
        'parallel': {'tp': 8, 'dp': 2},
        'collective': {'type': kind, f'{kind}_model': 'hierarchical', 'tensor_bytes': 8192,
                       'domain_dims': ['DP'], 'placement_order': ['TP', 'DP']},
        'topology': {'type': topology, 'spines': 8, 'servers_per_tor': 2},
        'sim': {'end_us': 100},
    }


def _run_saved_spec(spec_path, out):
    return subprocess.run([sys.executable, str(REPO / 'htsim_runner.py'), '--spec', str(spec_path),
                           '--out-dir', str(out), '--no-build', '--no-print-args', '--stop-on-finished'],
                          cwd=spec_path.parent, capture_output=True, text=True)


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='needs htsim_ndp')
def test_saved_rail_ocs_idmap_collision_and_replay(tmp_path):
    out = tmp_path / 'run_dir'
    out.mkdir()
    schedule = tmp_path / 'rail.schedule'
    runner.generate_rail_ocs_schedule(schedule, tors=8, planes=8, pairs=[(0, 1), (2, 3), (4, 5), (6, 7)])
    fabric_bytes = (f'Type RailOCS\nServers 2\nGpusPerServer 8\nPlanes 8\nLinkSpeedGbps 400\n'
                    f'SlotUs 5\nScheduleFile {schedule}\n').encode()
    idmap = out / 'idmap.txt'
    idmap.write_bytes(fabric_bytes)
    alias = tmp_path / 'alias.topo'
    alias.symlink_to(idmap)
    spec = _hierarchical_spec('allgather', 'rail_ocs')
    spec_path = tmp_path / 'spec.json'
    for fabric in (idmap, alias):
        spec['topology']['ocs_topo_file'] = str(fabric)
        spec_path.write_text(json.dumps(spec))
        result = _run_saved_spec(spec_path, out)
        assert result.returncode == 2, result.stderr
        assert 'Error:' in result.stderr and 'Traceback' not in result.stderr
        assert 'ocs_topo_file' in result.stderr and str(fabric) in result.stderr and str(idmap) in result.stderr
        assert idmap.read_bytes() == fabric_bytes
        assert not (out / 'tm.cm').exists() and not (out / 'run.out').exists()

    fabric = idmap.rename(out / 'fabric.txt')
    spec['topology']['ocs_topo_file'] = str(fabric)
    spec_path.write_text(json.dumps(spec))
    for previous_map in (None, b'old unrelated map\n'):
        if previous_map is not None:
            idmap.write_bytes(previous_map)
        result = _run_saved_spec(spec_path, out)
        assert result.returncode == 0, result.stderr
        counts = json.loads(result.stdout)
        assert counts['finished_flows'] == counts['expected_flows'] == 16
        assert fabric.read_bytes() == fabric_bytes
        assert idmap.stat().st_size > 0 and idmap.read_bytes() != previous_map


@pytest.mark.parametrize('kind', ['allgather', 'reducescatter'])
@pytest.mark.parametrize('topology', [
    'rail', pytest.param('rail_ocs', marks=pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='needs htsim_ndp')),
])
@pytest.mark.parametrize('servers,tp,dp,error', [
    (3, 8, 2, 'nodes(16) must equal servers(3)*gpus_per_server(8)'),
    (2, 16, 1, 'require gpus_per_server % tp == 0'),
], ids=['server-count', 'tp-packing'])
def test_invalid_hierarchical_layout_preserves_output(kind, topology, servers, tp, dp, error, tmp_path):
    spec = _hierarchical_spec(kind, topology)
    spec_path, out = tmp_path / 'spec.json', tmp_path / 'out'

    def replay():
        spec_path.write_text(json.dumps(spec))
        return _run_saved_spec(spec_path, out)

    before = {}
    if topology == 'rail_ocs':
        spec['topology']['rail_ocs'] = {'generate': True, 'schedule': {'pairs': [[0, 1], [2, 3], [4, 5], [6, 7]]}}
        valid = replay()
        assert valid.returncode == 0, valid.stderr
        result = json.loads(valid.stdout)
        assert result['finished_flows'] == result['expected_flows'] > 0
        before = {name: (out / name).read_bytes() for name in ('rail_ocs.topo', 'rail_ocs.schedule', 'tm.cm', 'run.out')}

    spec['job']['servers'] = servers
    spec['parallel'].update(tp=tp, dp=dp)
    invalid = replay()
    assert invalid.returncode == 2, invalid.stderr
    assert f'Error: {error}' in invalid.stderr and 'Traceback' not in invalid.stderr
    if topology == 'rail_ocs':
        for name, content in before.items():
            assert (out / name).read_bytes() == content, name
    else:
        assert not out.exists()


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='needs htsim_ndp')
@pytest.mark.parametrize('kind', ['allgather', 'reducescatter'])
@pytest.mark.parametrize('ranks,flag,flows,barriers,us', [
    ([0, 1, 2, 3], '--use-triggers', 12, 2, 30.2374),  # local override of the DP domain
    (None, '--no-use-triggers', 16, 0, 2.7712),         # eight cross-server DP groups
])
def test_hierarchical_trigger_replay(hierarchical_dp_spec, kind, ranks, flag, flows, barriers, us, tmp_path, capsys):
    spec = hierarchical_dp_spec(kind, ranks)
    matrices = []
    for label, flags in [('saved', []), ('replay', [flag])]:
        rc, out, stdout, err = _run_cli(spec, flags, tmp_path, label, capsys)
        assert rc == 0, err
        result = json.loads(stdout)
        assert result['finished_flows'] == result['expected_flows'] == flows
        assert result['makespan_us'] == us
        matrix = (out / 'tm.cm').read_bytes()
        assert matrix.count(b' barrier count ') == barriers
        matrices.append(matrix)
    assert matrices[0] == matrices[1]


@pytest.mark.parametrize('kind', ['allgather', 'reducescatter'])
@pytest.mark.parametrize('profile', ['custom', 'legacy', 'anonymous'])
def test_local_hierarchical_trigger_override_rejected(hierarchical_dp_spec, kind, profile, tmp_path, capsys):
    spec = hierarchical_dp_spec(kind, [0, 1, 2, 3])
    if profile != 'custom':
        spec.pop('scenario_profile')
        if profile == 'anonymous':
            spec['scenario_profile'] = None
        spec['collective']['overridden_hardware_fields'] = ['network.mtu']
    rc, out, _, err = _run_cli(spec, ['--no-use-triggers'], tmp_path, 'changed', capsys)
    assert rc == 2 and 'use_triggers' in err and not out.exists()


@pytest.fixture
def custom_step_spec(custom_binding_profile):
    from test_grouped_plan_input import scenario, workload

    def export(phase, model='nccl_ring', channels=11):
        sc = scenario(workload(phase=phase))
        selector = 'allgather_model' if phase == 'dispatch' else 'reducescatter_model'
        collective = replace(sc.collective, nchannels=channels, **{selector: model})
        return replace(sc, collective=collective, scenario_profile=custom_binding_profile).to_runner_spec()
    return export


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='needs htsim_ndp')
@pytest.mark.parametrize('phase,active,inactive,flows', [('dispatch', 'allgather', 'reducescatter', 656),
                                                       ('combine', 'reducescatter', 'allgather', 176)])
def test_custom_frozen_step_bindings(custom_step_spec, phase, active, inactive, flows, tmp_path, capsys):
    spec = custom_step_spec(phase)
    active_flag, inactive_flag = f'--{active}-model', f'--{inactive}-model'
    results = []
    for label, flags in [('saved', []), ('equal', [active_flag, 'nccl_ring', '--nchannels', '11', '--use-triggers']),
                         ('inactive', [inactive_flag, 'ring_steps']), ('inherit', ['--nchannels', '0'])]:
        rc, out, stdout, err = _run_cli(spec, flags, tmp_path, label, capsys)
        assert rc == 0, err
        result = json.loads(stdout)
        assert result['finished_flows'] == result['expected_flows'] == flows
        results.append(((out / 'tm.cm').read_bytes(), result['makespan_us']))
    assert all(r == results[0] for r in results)
    for field, flags in [('nchannels', ['--nchannels', '1']), (active + '_model', [active_flag, 'ring_steps']),
                         ('use_triggers', ['--no-use-triggers'])]:
        rc, out, _, err = _run_cli(spec, flags, tmp_path, field, capsys)
        assert rc == 2 and field in err and not out.exists()
    with pytest.raises(SystemExit) as exc:
        _run_cli(spec, ['--nchannels', '1.5'], tmp_path, 'fractional', capsys)
    assert exc.value.code == 2 and not (tmp_path / 'out_fractional').exists()


@pytest.mark.parametrize('phase', ['dispatch', 'combine'])
@pytest.mark.parametrize('model,custom', [('nccl_ring', True), ('ring_steps', True), ('ring_steps', False)])
@pytest.mark.parametrize('saved,override', [(11.5, '11'), (True, '1'), (0.0, '1')])
def test_frozen_step_rejects_invalid_saved_channels(custom_step_spec, phase, model, custom, saved, override,
                                                    tmp_path, capsys):
    spec = custom_step_spec(phase, model)
    if not custom:
        spec.pop('scenario_profile')
    spec['collective']['nchannels'] = saved
    for label, flags in [('saved', []), ('override', ['--nchannels', override])]:
        rc, out, _, err = _run_cli(spec, flags, tmp_path, label, capsys)
        assert rc == 2 and 'collective.nchannels must be a positive integer' in err and not out.exists()


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='needs htsim_ndp')
@pytest.mark.parametrize('phase,flows', [('dispatch', 64), ('combine', 16)])
def test_frozen_step_one_channel_schedule(custom_step_spec, phase, flows, tmp_path, capsys):
    steps = custom_step_spec(phase, 'ring_steps')
    rc, out, _, err = _run_cli(steps, ['--nchannels', '-1'], tmp_path, 'negative', capsys)
    assert rc == 2 and 'collective.nchannels' in err and not out.exists()

    def schedule(spec, flags, label):
        rc, out, stdout, err = _run_cli(spec, flags, tmp_path, label, capsys)
        assert rc == 0, err
        result = json.loads(stdout)
        assert result['finished_flows'] == result['expected_flows'] == flows
        return (out / 'tm.cm').read_bytes(), result['makespan_us']

    assert schedule(steps, [], 'saved') == schedule(steps, ['--nchannels', '7'], 'inactive')
    nccl = custom_step_spec(phase, channels=1)
    one = schedule(nccl, [], 'one')
    nccl['collective']['nchannels'] = 0
    assert schedule(nccl, ['--nchannels', '0'], 'zero') == one


@pytest.mark.parametrize('meta', ['legacy', 'anonymous'])
@pytest.mark.parametrize('flags', [['--use-triggers'], ['--allgather-model', 'ring_steps'], ['--nchannels', '11']])
def test_step_metadata_guards_active_flags_without_profile(meta, flags, tmp_path, capsys):
    from test_grouped_plan_input import scenario, workload

    spec = scenario(workload(phase='dispatch')).to_runner_spec()
    spec['collective']['allgather_model'] = 'ring_steps'  # channels are inactive but still guarded for unbound metadata
    if meta == 'anonymous':
        spec['scenario_profile'] = None
    # Explicit override metadata is enough to protect an exported non-ring binding.
    spec['collective']['overridden_hardware_fields'] = ['network.mtu']
    rc, out, _, err = _run_cli(spec, flags, tmp_path, 'guard', capsys)
    assert rc == 2 and 'cannot resolve CLI override' in err and not out.exists()


@pytest.fixture
def one_flow_network_spec():
    src = data(8192, profile=None, kind='p2p', p2p_dst_index=8)
    src['topology'] = {'kind': 'rail', 'servers_per_tor': 2}
    spec = Scenario.from_dict(src).to_runner_spec()
    spec['sim']['end_us'] = 100
    return spec


@pytest.mark.skipif(os.name != 'posix', reason='requires POSIX file descriptors')
@pytest.mark.parametrize('stdout,stderr,invalid', [
    ('spec-link', None, ''), ('matrix', None, ''), (None, 'spec', 'syntax'),
    ('spec', 'stdout', ''), ('spec', 'matrix', ''), (None, 'matrix', 'network'),
    ('spec-link', 'diagnostic', 'syntax'), (None, 'matrix', 'topology'),
])
def test_runner_rejects_redirected_files(tmp_path, one_flow_network_spec, stdout, stderr, invalid):
    out = tmp_path / 'out'
    out.mkdir()
    # Take out_dir only from the spec, including when both streams alias different files.
    one_flow_network_spec['runner']['out_dir'] = str(out)
    if invalid == 'network':
        one_flow_network_spec['network']['mtu'] = -1
    elif invalid == 'topology':
        one_flow_network_spec['topology'] = {'type': 'fattree', 'oversub': 'invalid'}
    original = b'{' if invalid == 'syntax' else json.dumps(one_flow_network_spec).encode()
    paths = {'spec': tmp_path / 'spec.json', 'spec-link': tmp_path / 'alias', 'matrix': out / 'tm.cm',
             'diagnostic': tmp_path / 'diagnostic.log'}
    paths['spec'].write_bytes(original)
    os.link(paths['spec'], paths['spec-link'])
    paths['matrix'].write_bytes(b'previous matrix\n')
    with ExitStack() as stack:
        def sink(name):
            if name == 'stdout':
                return subprocess.STDOUT
            return stack.enter_context(paths[name].open('ab')) if name else subprocess.PIPE
        proc = subprocess.run([sys.executable, '-B', REPO / 'htsim_runner.py', '--spec', paths['spec'], '--no-build'],
                              cwd=tmp_path, stdout=sink(stdout), stderr=sink(stderr))
    assert proc.returncode == 2
    diagnostic = paths['diagnostic'].read_bytes() if stderr == 'diagnostic' else (proc.stderr or proc.stdout or b'')
    if not stdout or not stderr or stderr == 'diagnostic':
        assert b'Error:' in diagnostic and (b'stdout' if stdout else b'stderr') in diagnostic
    assert paths['spec'].read_bytes() == original
    assert {p.name: p.read_bytes() for p in out.iterdir()} == {'tm.cm': b'previous matrix\n'}


@pytest.mark.skipif(os.name != 'posix', reason='requires POSIX file descriptors')
def test_runner_checks_both_streams_against_topology_paths(tmp_path, one_flow_network_spec):
    fabric, reach = tmp_path / 'fabric', tmp_path / 'reach'
    fabric.write_bytes(b'previous topology\n')
    reach.write_bytes(b'previous reachability\n')
    spec = tmp_path / 'spec.json'
    one_flow_network_spec['topology'] = {'type': 'rail_ocs3', 'ocs3_topo_file': str(fabric)}
    one_flow_network_spec['runner']['ocs3_dump_reach_file'] = str(reach)
    spec.write_text(json.dumps(one_flow_network_spec))
    out = tmp_path / 'out'
    with fabric.open('ab') as stdout, reach.open('ab') as stderr:
        proc = subprocess.run([sys.executable, '-B', REPO / 'htsim_runner.py', '--spec', spec, '--out-dir', out],
                              cwd=tmp_path, stdout=stdout, stderr=stderr)
    assert proc.returncode == 2 and not out.exists()
    assert fabric.read_bytes() == b'previous topology\n' and reach.read_bytes() == b'previous reachability\n'


@pytest.mark.skipif(os.name != 'posix', reason='requires POSIX file descriptors')
@pytest.mark.parametrize('dest', ['reach', 'agg', 'pipe'])
def test_runner_protects_topology_paths_on_invalid_fattree_dim(tmp_path, one_flow_network_spec, dest):
    agg_schedule = tmp_path / 'agg.schedule'
    fabric = tmp_path / 'fabric.topo'
    reach = tmp_path / 'reach'
    agg_orig = b'previous agg schedule\n'
    fabric_orig = f'AggOcsScheduleFile {agg_schedule}\n'.encode()
    reach_orig = b'previous reachability\n'
    agg_schedule.write_bytes(agg_orig)
    fabric.write_bytes(fabric_orig)
    reach.write_bytes(reach_orig)
    spec = tmp_path / 'spec.json'
    one_flow_network_spec['topology'] = {'type': 'rail_ocs3', 'ocs3_topo_file': str(fabric), 'podsize': 8.0}
    one_flow_network_spec['runner']['ocs3_dump_reach_file'] = str(reach)
    spec_orig = json.dumps(one_flow_network_spec).encode()
    spec.write_bytes(spec_orig)
    out = tmp_path / 'out'
    target = {'reach': reach, 'agg': agg_schedule}.get(dest)
    with ExitStack() as stack:
        stderr = stack.enter_context(target.open('ab')) if target is not None else subprocess.PIPE
        proc = subprocess.run([sys.executable, '-B', REPO / 'htsim_runner.py', '--spec', spec, '--out-dir', out],
                              cwd=tmp_path, stdout=subprocess.PIPE, stderr=stderr)
    assert proc.returncode == 2 and not out.exists()
    if target is not None:
        assert b'Error:' in proc.stdout and b'stderr' in proc.stdout
    else:
        assert proc.stdout == b'' and b'Error: topology.podsize must be a non-negative integer, got 8.0.' in proc.stderr
    assert agg_schedule.read_bytes() == agg_orig and fabric.read_bytes() == fabric_orig
    assert reach.read_bytes() == reach_orig and spec.read_bytes() == spec_orig


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='requires htsim_ndp')
@pytest.mark.parametrize('to_file', [False, True], ids=['pipe', 'regular-file'])
def test_runner_distinct_result_destination(tmp_path, one_flow_network_spec, to_file):
    path, out = tmp_path / 'spec.json', tmp_path / 'out'
    original = json.dumps(one_flow_network_spec).encode()
    path.write_bytes(original)
    result = tmp_path / 'result.json'
    with ExitStack() as stack:
        stdout = stack.enter_context(result.open('ab')) if to_file else subprocess.PIPE
        proc = subprocess.run([sys.executable, '-B', REPO / 'htsim_runner.py', '--spec', path, '--out-dir', out,
                               '--no-build', '--stop-on-finished'], cwd=tmp_path, stdout=stdout, stderr=subprocess.PIPE)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(result.read_bytes() if to_file else proc.stdout)
    assert (payload['expected_flows'], payload['finished_flows'], payload['makespan_us']) == (1, 1, 2.7712)
    assert path.read_bytes() == original
    assert (out / 'tm.cm').read_bytes() == b'Nodes 16\nConnections 1\nTriggers 0\n0->8 id 1 start 0 size 8192\n'


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='needs htsim_ndp')
@pytest.mark.parametrize('field', ['linkspeed_mbps', 'mtu', 'q', 'cwnd'])
@pytest.mark.parametrize('sentinel', [0.0, False])
def test_saved_network_zero_uses_defaults(one_flow_network_spec, field, sentinel, tmp_path, capsys):
    spec = one_flow_network_spec
    spec['network'][field] = sentinel
    rc, _, stdout, err = _run_cli(spec, [], tmp_path, 'defaulted', capsys)
    assert rc == 0, err
    result = json.loads(stdout)
    assert [result[k] for k in ('linkspeed_mbps', 'mtu_bytes', 'q_pkts', 'cwnd_pkts')] == [400000, 9216, 64, 64]
    assert result['finished_flows'] == result['expected_flows'] == 1
    assert result['makespan_us'] == 2.7712


@pytest.mark.parametrize('field', ['linkspeed_mbps', 'mtu', 'q', 'cwnd'])
@pytest.mark.parametrize('source,value', [('cli', 0), ('cli', -1), ('spec', -1), ('spec', 1.5),
                                         ('spec', True), ('spec', 'invalid')])
def test_invalid_network_count_fails_before_output(one_flow_network_spec, source, field, value, tmp_path, capsys):
    spec = one_flow_network_spec
    flags = []
    if source == 'cli':
        flags = ['--' + field.replace('_', '-'), str(value)]
    else:
        spec['network'][field] = value
    rc, out, _, err = _run_cli(spec, flags, tmp_path, 'invalid', capsys)
    assert rc == 2 and f'network.{field} must be a positive integer' in err and not out.exists()


@pytest.mark.parametrize('source', ['cli', 'spec'])
@pytest.mark.parametrize('values,us,error_field', [
    ({'mtu': 65471}, 5.0214, None),
    ({'mtu': 65472}, None, 'mtu'),
    ({'mtu': 32768, 'cwnd': 131071}, 3.71328, None),
    ({'mtu': 32768, 'cwnd': 131072}, None, 'cwnd * network.mtu'),
    ({'mtu': 32768, 'linkspeed_mbps': 819_200_000}, None, 'cwnd * network.mtu'),  # derived cwnd = 131072
    ({'q': 1 << 31}, None, 'q'),
    ({'cwnd': 1 << 31, 'mtu': 1}, None, 'cwnd'),
    ({'linkspeed_mbps': 18_446_744_073_710, 'cwnd': 8}, None, 'linkspeed_mbps'),
    ({'mtu': 0}, None, 'mtu'),
])
def test_native_network_limits(one_flow_network_spec, source, values, us, error_field, tmp_path, capsys):
    if us is not None and not runner.HTSIM_BIN.is_file():
        pytest.skip('needs htsim_ndp')
    spec = one_flow_network_spec
    spec['network'].pop('cwnd')  # exercise derivation whenever no explicit window is supplied
    flags = []
    if source == 'cli':
        for field, value in values.items():
            flags.extend(['--' + field.replace('_', '-'), str(value)])
    else:
        spec['network'].update(values)
    rc, out, stdout, err = _run_cli(spec, flags, tmp_path, 'boundary', capsys)
    if error_field is not None:
        assert rc == 2 and f'network.{error_field}' in err and not out.exists()
        if error_field == 'mtu':
            assert f"Invalid -mtu '{values['mtu']}': NDP payload" in err
            assert 'network.mtu must be a positive integer' in err
    else:
        assert rc == 0, err
        result = json.loads(stdout)
        assert result['finished_flows'] == result['expected_flows'] == 1
        assert result['makespan_us'] == us


@pytest.mark.parametrize(('topology', 'key', 'schedule'), [
    ('rail_ocs', 'ScheduleFile', 'rail'), ('rail_ocs3', 'AggOcsScheduleFile', 'agg'),
    ('rail_ocs3', 'CoreOcsScheduleFile', 'core'),
])
@pytest.mark.parametrize('dest', ['idmap.txt', 'run'])
def test_saved_optical_schedule_alias_preserves_every_output(tmp_path, monkeypatch, topology, key, schedule, dest):
    from test_all_to_allv import RAIL_RUN
    from test_rail_selection import FABRIC_FILES, STATES_EIGHT, one_transfer_on_a_fabric_file

    monkeypatch.chdir(tmp_path)
    spec_path, fabric = one_transfer_on_a_fabric_file(tmp_path, topology, STATES_EIGHT, 8, 'sender_gpu')
    out = tmp_path / 'out'
    out.mkdir()
    originals = {name: f'previous {name}\n'.encode() for name in ['tm.cm', 'run.out', 'run.err', 'idmap.txt', 'run']}
    originals[dest] = (tmp_path / f'{schedule}.schedule').read_bytes()
    for name, data in originals.items():
        (out / name).write_bytes(data)
    os.link(out / dest, 'schedule.alias')
    # The last active key wins; the alias exists only in the caller's cwd.
    subdir = tmp_path / 'config'
    subdir.mkdir()
    fabric = fabric.rename(subdir / 'optical.topo')
    with fabric.open('ab') as config:
        config.write(f'{key} schedule.alias unused\n {key} ignored\n#{key} ignored\n'.encode())
    field = FABRIC_FILES[topology][0]
    spec = json.loads(spec_path.read_text())
    spec['topology'][field] = str(fabric)
    spec_path.write_text(json.dumps(spec))
    cli = _run_saved_spec(spec_path, out)
    assert cli.returncode == 2 and 'Traceback' not in cli.stderr, cli.stderr
    assert key in cli.stderr and 'schedule.alias' in cli.stderr and str(out / dest) in cli.stderr
    assert {p.name: p.read_bytes() for p in out.iterdir()} == originals

    options = dict(RAIL_RUN, topology=topology, **{field: str(fabric)})
    with pytest.raises(ValueError, match=key) as error:
        runner.run_htsim(out, collective_spec=runner.CollectiveSpec('p2p', ('EP',), ('EP',), False),
                         nodes=16, servers=2, gpus_per_server=8, tp=1, cp=1, dp=1, ep=16,
                         tensor_bytes=2048, seed=0, **options)
    assert 'schedule.alias' in str(error.value) and str(out / dest) in str(error.value)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == originals


def test_file_schedule_reader_uses_native_bytes_and_bounded_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, '_READ_CHUNK_BYTES', 7)
    fabric = tmp_path / 'supplied.topo'
    fabric.write_bytes(b'ScheduleFile ignored\n Space ignored\n\n#' + b'x' * 1000 + b'\n'
                       + b'ScheduleFile\tignored x\nScheduleFile ./path-\xff-with-tabs\tand-cr\r tail')
    assert runner._read_fabric_schedule_paths('rail_ocs', str(fabric)) == [
        ('RailOCS ScheduleFile', os.fsdecode(b'./path-\xff-with-tabs\tand-cr\r'))]
    assert runner._read_fabric_schedule_paths('rail_ocs', str(tmp_path)) == []
    assert runner._read_fabric_schedule_paths('rail_ocs', str(tmp_path / 'missing')) == []


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='needs htsim_ndp')
def test_generated_optical_fabric_ignores_file_mode_schedule(tmp_path):
    out = tmp_path / 'out'
    out.mkdir()
    ignored = tmp_path / 'ignored.topo'
    idmap = out / 'idmap.txt'
    idmap.write_text('previous map')
    ignored.write_text(f'ScheduleFile {idmap}\n')
    spec = _hierarchical_spec('allgather', 'rail_ocs')
    spec['topology'].update(ocs_topo_file=str(ignored), rail_ocs={
        'generate': True, 'schedule': {'pairs': [(0, 1), (2, 3), (4, 5), (6, 7)]}})
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(spec))
    result = _run_saved_spec(path, out)
    assert result.returncode == 0, result.stderr
    counts = json.loads(result.stdout)
    assert counts['finished_flows'] == counts['expected_flows'] == 16
    assert (out / 'rail_ocs.schedule').is_file() and idmap.read_text() != 'previous map'


def test_runner_reach_output_collision_precedes_build_and_directory_creation(tmp_path, monkeypatch, capsys):
    from test_rail_selection import STATES_EIGHT, one_transfer_on_a_fabric_file
    path, _ = one_transfer_on_a_fabric_file(tmp_path, 'rail_ocs3', STATES_EIGHT, 8, 'sender_gpu')
    out = tmp_path / 'fresh'
    monkeypatch.setattr(runner, '_build_htsim_if_needed', lambda *_: pytest.fail('preflight must precede build'))
    assert runner.main(['--spec', str(path), '--out-dir', str(out), '--build', '--ocs3-dump-reach-file',
                        str(out / 'run.out')]) == 2
    assert str(out / 'run.out') in capsys.readouterr().err and not out.exists()


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='needs htsim_ndp')
@pytest.mark.parametrize('kind', ['allgather', 'reducescatter'])
def test_custom_singleton_equal_scalar_override_preserves_matrix_and_price(custom_binding_spec, kind, tmp_path, capsys):
    spec = custom_binding_spec(kind, [8192], servers=2, participant_ranks=[0, 8])
    matrices = []
    for label, flags in [('saved', []), ('equal', ['--tensor-bytes', '8192'])]:
        rc, out, stdout, stderr = _run_cli(spec, flags, tmp_path, label, capsys)
        assert rc == 0, stderr
        result = json.loads(stdout)
        assert (result['finished_flows'], result['expected_flows'], result['makespan_us']) == (32, 32, 5.55648)
        matrices.append((out / 'tm.cm').read_bytes())
    assert matrices[0] == matrices[1]
    rc, out, _, stderr = _run_cli(spec, ['--tensor-bytes', '8193'], tmp_path, 'unequal', capsys)
    assert rc == 2 and 'tensor_bytes' in stderr and not out.exists()
    if kind == 'allgather':
        multi = custom_binding_spec(kind, [8192, 8192], servers=2, participant_ranks=[0, 8])
        rc, out, _, stderr = _run_cli(multi, ['--tensor-bytes', '8192'], tmp_path, 'multi', capsys)
        assert rc == 2 and 'tensor_bytes' in stderr and not out.exists()


@pytest.mark.parametrize('case', ['mixnet-space', 'mixnet-eps-utf8', 'mixnet-ocs-utf8', 'mixnet-map-utf8',
                                  'rail-nul', 'missing-schedule'])
def test_cli_and_direct_optical_path_preflight_preserves_inputs_and_outputs(tmp_path, monkeypatch, capsys, case):
    from test_all_to_allv import RAIL_RUN
    from test_rail_selection import STATES_EIGHT, one_transfer_on_a_fabric_file

    monkeypatch.chdir(tmp_path)
    path, fabric = one_transfer_on_a_fabric_file(tmp_path, 'rail_ocs', STATES_EIGHT, 8, 'sender_gpu')
    config = fabric.read_bytes()
    spec = json.loads(path.read_text())
    out = tmp_path / (os.fsdecode(b'out-\xff') if case == 'mixnet-map-utf8' else 'out')
    out.mkdir()
    for name in ('run.out', 'run.err', 'run', 'idmap.txt', 'tm.cm', 'ep_group.map', 'mixnet.topo'):
        if not (name == 'tm.cm' and case == 'missing-schedule'):
            (out / name).write_bytes(f'previous {name}'.encode())
    options = dict(RAIL_RUN, mtu=9216, paths=1, seed=1, topology='rail_ocs', ocs_topo_file=str(fabric))
    if case.startswith('mixnet-'):
        eps_copy = tmp_path / {'mixnet-space': 'run.err copy', 'mixnet-eps-utf8': os.fsdecode(b'eps-\xff')}.get(case, 'eps')
        schedule = tmp_path / (os.fsdecode(b'ocs-\xff') if case == 'mixnet-ocs-utf8' else 'rail.schedule')
        runner.generate_leaf_spine_topo(eps_copy, nodes=4, link_gbps=400, tor_down=2, tor_up=2, spines=2,
                                        latency_ns=800, switch_latency_ns=800, oversub=1)
        (out / 'run.err').write_bytes(eps_copy.read_bytes())
        mix = dict(eps_topo_file=str(eps_copy), ocs_schedule_file=str(schedule), ocs_planes=2,
                   ocs_link_speed_gbps=400, ocs_queue_pkts=8, ocs_link_latency_ns=50, ocs_switch_latency_ns=0)
        spec['topology'] = dict(type='mixnet', mixnet=mix)
        options.update(topology='mixnet', **{'mixnet_' + k: v for k, v in mix.items()})
        pairs = '0-8 1-9 2-10 3-12 4-11 5-13 6-14 7-15'
        schedule.write_text(f'slot 0\nplane 0 {pairs}\nplane 1 {pairs}\n')
        error = 'whitespace' if case == 'mixnet-space' else 'not valid UTF-8'
    else:
        spec['collective']['participant_ranks'] = [3, 11]
        target = b'out/tm.cm' if case == 'missing-schedule' else b'out/run.err\x00ignored'
        fabric.write_bytes(config + b'ScheduleFile ' + target + b'\n')
        (out / 'run.err').write_bytes((tmp_path / 'rail.schedule').read_bytes())
        error = 'would overwrite' if case == 'missing-schedule' else 'NUL'
    path.write_text(json.dumps(spec))

    def direct():
        coll = runner.CollectiveSpec('p2p', ('EP',), ('EP',), False,
                                     participant_ranks=tuple(spec['collective']['participant_ranks']))
        return runner.run_htsim(out, collective_spec=coll, nodes=16, servers=2, gpus_per_server=8,
                                tp=1, cp=1, dp=1, ep=16, tensor_bytes=1024, **options)

    args = ['--spec', str(path), '--out-dir', str(out), '--no-build']
    def snapshot():
        return {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    before = snapshot()
    with monkeypatch.context() as m:
        m.setattr(runner, '_run_with_heartbeat', lambda *a, **kw: pytest.fail('must not launch'))
        assert runner.main(args) == 2
        stderr = capsys.readouterr().err
        assert error in stderr and 'Error:' in stderr and 'Traceback' not in stderr
        assert snapshot() == before
        with pytest.raises(ValueError, match=error):
            direct()
        assert snapshot() == before

    if not runner.HTSIM_BIN.is_file():
        return
    if case.startswith('mixnet-'):
        out = tmp_path / 'out'
        for field, source, clean in [('eps_topo_file', eps_copy, 'eps'), ('ocs_schedule_file', schedule, 'schedule')]:
            (tmp_path / clean).write_bytes(source.read_bytes())
            mix[field] = options['mixnet_' + field] = clean
        args = ['--spec', str(path), '--out-dir', str(out), '--no-build']
        path.write_text(json.dumps(spec))
        finish = '2.66064'
    else:
        fabric.write_bytes(config)
        finish = '4.37376'
    assert runner.main(args) == 0
    assert json.loads(capsys.readouterr().out)['finished_flows'] == 1
    assert f'finished at {finish} ' in (out / 'run.out').read_text()
    assert direct().finished_flows == 1
    assert f'finished at {finish} ' in (out / 'run.out').read_text()


@pytest.mark.parametrize('schedule', ['external path', None])
def test_generated_rail_ocs_rejects_unrepresentable_schedule_path(tmp_path, capsys, schedule):
    spec = _hierarchical_spec('allgather', 'rail_ocs')
    cfg = {'pairs': [(0, 1), (2, 3), (4, 5), (6, 7)]}
    if schedule:
        cfg['file'] = str(tmp_path / schedule)
    spec['topology']['rail_ocs'] = {'generate': True, 'schedule': cfg}
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(spec))
    out = tmp_path / ('fresh' if schedule else 'space in output')
    assert runner.main(['--spec', str(path), '--out-dir', str(out)]) == 2
    assert 'ScheduleFile path contains whitespace' in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize('field', ['spec', 'out_dir', 'rail3_topo_file', 'ocs3_dump_reach_file'])
def test_nul_in_selected_paths_is_an_input_error_before_build(tmp_path, field, monkeypatch, capsys):
    from test_rail_selection import STATES_EIGHT, one_transfer_on_a_fabric_file
    path, _ = one_transfer_on_a_fabric_file(tmp_path, 'rail3' if field == 'rail3_topo_file' else 'rail_ocs3',
                                             STATES_EIGHT, 8, 'sender_gpu')
    out = tmp_path / 'fresh'
    argv = ['--spec', str(path), '--out-dir', str(out), '--build']
    argv += ['--' + field.replace('_', '-'), str(out) + '\0suffix']
    monkeypatch.setattr(runner, '_build_htsim_if_needed', lambda *_: pytest.fail('must not build'))
    assert runner.main(argv) == 2
    assert 'NUL' in capsys.readouterr().err and not out.exists()


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='requires htsim_ndp')
@pytest.mark.parametrize('kind', ['allgather', 'reducescatter'])
def test_custom_profile_expanded_placement_replay(custom_binding_profile, kind, tmp_path, capsys):
    spec = Scenario.from_dict(dict(scenario_profile=custom_binding_profile, cluster=dict(servers=4, gpus_per_server=8),
        parallelism=dict(ep=16, dp=2), collective=dict(kind=kind, domain_dims=['EP'], placement_order=['EP', 'DP'],
        allgather_model='nccl_ring', reducescatter_model='nccl_ring', nchannels=16, tensor_bytes=8192))).to_runner_spec()
    results = []
    for label, flags in [('saved', []), ('expanded', ['--placement-order', 'EP,DP,TP,CP'])]:
        rc, out, stdout, stderr = _run_cli(spec, flags, tmp_path, label, capsys)
        assert rc == 0, stderr
        result = json.loads(stdout)
        assert (result['finished_flows'], result['expected_flows'], result['tm_total_bytes'],
                result['makespan_us']) == (7680, 7680, 491520, 12.3147)
        # Only the echoed CLI spelling and per-run file locations may differ.
        result['placement_order'] = runner.normalize_placement_order(result['placement_order'])
        results.append(((out / 'tm.cm').read_bytes(), {k: v for k, v in result.items()
                                                       if k not in ('out_dir', 'out_log', 'err_log')}))
    assert results[0] == results[1]
    rc, out, _, err = _run_cli(spec, ['--placement-order', 'DP,EP'], tmp_path, 'different', capsys)
    assert rc == 2 and 'placement_order' in err and not out.exists()


def _direct_p2p(out, **options):
    from test_all_to_allv import RAIL_RUN
    coll = runner.CollectiveSpec('p2p', ('EP',), ('EP',), False, participant_ranks=(3, 11))
    return runner.run_htsim(out, collective_spec=coll, nodes=16, servers=2, gpus_per_server=8, tp=1, cp=1, dp=1,
                            ep=16, tensor_bytes=1024, seed=1, **(RAIL_RUN | {'servers_per_tor': 2} | options))


def _generate_test_rail_topology(topo_path, schedule, queue_type='fifo'):
    return runner.generate_rail_ocs_topo(topo_path, servers=2, gpus_per_server=8, servers_per_tor=2,
        planes=2, link_speed_gbps=400, link_latency_ns=800, switch_latency_ns=800, ocs_queue_pkts=1,
        ocs_no_drop=True, ocs_queue_type=queue_type, ocs_cut_through=False, ocs_link_latency_ns=50,
        ocs_switch_latency_ns=0, slot_us=5, reconfig_us=0, schedule_file=schedule)


@pytest.mark.parametrize('kind', ['same-name', 'symlink', 'hard-link', 'missing-parent', 'distinct'])
def test_standalone_rail_topology_preserves_schedule(tmp_path, kind):
    schedule = tmp_path / 'schedule'
    original = b'slot 0\nplane 0 0-1 2-3 4-5 6-7\n'
    schedule.write_bytes(original)
    topo = tmp_path / 'output.topo'
    if kind == 'same-name':
        topo = schedule
    elif kind == 'symlink':
        topo.symlink_to(schedule)
    elif kind == 'hard-link':
        os.link(schedule, topo)
    elif kind == 'missing-parent':
        topo = tmp_path / 'missing' / '..' / schedule.name
    if kind == 'distinct':
        assert _generate_test_rail_topology(topo, schedule) == topo
        assert f'ScheduleFile {schedule}'.encode() in topo.read_bytes().splitlines()
    else:
        with pytest.raises(ValueError, match='would overwrite active ScheduleFile input'):
            _generate_test_rail_topology(topo, schedule)
    assert schedule.read_bytes() == original and not (tmp_path / 'missing').exists()


@pytest.mark.parametrize('path_kind', ['external', 'external-decoy', 'resolved', 'generated'])
def test_rail_ocs_generated_schedule_utf8_before_writes(tmp_path, path_kind, capsys, monkeypatch):
    from test_rail_selection import RAIL_SCHEDULE, STATES_EIGHT, one_transfer_on_a_fabric_file
    path, _ = one_transfer_on_a_fabric_file(tmp_path, 'rail_ocs', STATES_EIGHT, 8, 'sender_gpu')
    spec = json.loads(path.read_text())
    external = tmp_path / os.fsdecode(b'caf\xe9.schedule')
    external.write_text(RAIL_SCHEDULE)
    decoy = tmp_path / os.fsdecode('caf\u00e9.schedule'.encode('utf-8'))
    if path_kind == 'external-decoy':
        decoy.write_bytes(b'slot 0\nplane 512 0-1\n')
    else:
        assert not decoy.exists()
    out = tmp_path / (os.fsdecode(b'out-\xff') if path_kind == 'generated' else 'out')
    out.mkdir()
    generated = out / 'rail_ocs.schedule'
    schedule = generated if path_kind == 'generated' else external
    if path_kind == 'resolved':
        schedule = tmp_path / 'ascii-alias'
        schedule.symlink_to(external)
    spec['collective']['participant_ranks'] = [3, 11]
    cfg = {} if path_kind == 'generated' else {'file': str(schedule)}
    spec['topology'].update(rail_ocs={'generate': True, 'schedule': cfg}, servers_per_tor=2)
    path.write_text(json.dumps(spec))
    originals = {name: f'previous {name}'.encode() for name in
                 ('tm.cm', 'run.out', 'run.err', 'idmap.txt', 'run', 'rail_ocs.topo', generated.name)}
    for name, content in originals.items():
        (out / name).write_bytes(content)
    args = ['--spec', str(path), '--out-dir', str(out), '--no-build', '--no-print-args']
    # run_htsim accepts a generated RailOCS topology through its preparation callback.
    def generate():
        return str(_generate_test_rail_topology(out / 'rail_ocs.topo', schedule.resolve()))

    with monkeypatch.context() as m:
        m.setattr(runner, '_run_with_heartbeat', lambda *a, **kw: pytest.fail('must not launch'))
        assert runner.main(args) == 2
        error = capsys.readouterr().err
        assert 'ScheduleFile path is not valid UTF-8' in error and 'Traceback' not in error
        assert {p.name: p.read_bytes() for p in out.iterdir()} == originals
        with pytest.raises(ValueError, match='ScheduleFile path is not valid UTF-8'):
            _direct_p2p(out, topology='rail_ocs', _prepare_launch=generate)
        assert {p.name: p.read_bytes() for p in out.iterdir()} == originals
    if runner.HTSIM_BIN.is_file():
        out = tmp_path / 'ascii-out'
        schedule = tmp_path / 'rail.schedule'
        spec['topology']['rail_ocs']['schedule'] = {'file': str(schedule)}
        path.write_text(json.dumps(spec))
        assert runner.main(['--spec', str(path), '--out-dir', str(out), '--no-build', '--no-print-args']) == 0
        assert json.loads(capsys.readouterr().out)['finished_flows'] == 1
        assert _direct_p2p(out, topology='rail_ocs', _prepare_launch=generate).finished_flows == 1


@pytest.mark.parametrize('mtu', [4096.5, True, 4096.0])
def test_direct_mtu_rejects_before_launch(tmp_path, monkeypatch, mtu):
    originals = {name: f'previous {name}'.encode() for name in ('tm.cm', 'run', 'run.err', 'run.out', 'idmap.txt')}
    for name, content in originals.items():
        (tmp_path / name).write_bytes(content)
    monkeypatch.setattr(runner, '_run_with_heartbeat', lambda *a, **kw: pytest.fail('NDP launched'))
    with pytest.raises(ValueError, match='network.mtu must be a positive integer'):
        _direct_p2p(tmp_path, mtu=mtu)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == originals


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='requires htsim_ndp')
def test_direct_mtu_passes_canonical_integer_to_ndp(tmp_path, monkeypatch):
    np = pytest.importorskip('numpy')
    launch = runner._run_with_heartbeat
    def check(cmd, **kwargs):
        assert cmd[cmd.index('-mtu') + 1] == '4096'
        return launch(cmd, **kwargs)
    monkeypatch.setattr(runner, '_run_with_heartbeat', check)
    for mtu in (4096, np.int32(4096)):
        result = _direct_p2p(tmp_path, mtu=mtu)
        assert result.finished_flows == result.expected_flows == 1


@pytest.mark.parametrize('hard_link', [False, True], ids=['same-name', 'hard-link'])
def test_missing_intermediate_output_dir_preserves_spec(tmp_path, one_flow_network_spec, monkeypatch, capsys, hard_link):
    out = tmp_path / 'out'
    out.mkdir()
    matrix = out / 'tm.cm'
    path = tmp_path / 'spec.json' if hard_link else matrix
    original = json.dumps(one_flow_network_spec).encode()
    path.write_bytes(original)
    if hard_link:
        os.link(path, matrix)
    missing = out / 'missing'
    monkeypatch.setattr(runner, '_build_htsim_if_needed', lambda *_: pytest.fail('must not build'))
    monkeypatch.setattr(runner, '_run_with_heartbeat', lambda *a, **kw: pytest.fail('must not launch'))
    assert runner.main(['--spec', str(path), '--out-dir', str(missing / '..'), '--build']) == 2
    assert f'would overwrite active spec input {path}' in capsys.readouterr().err
    assert not missing.exists() and list(out.iterdir()) == [matrix]
    assert matrix.read_bytes() == path.read_bytes() == original


def test_missing_intermediate_output_dir_preserves_rail_ocs_input(tmp_path, monkeypatch):
    from test_rail_selection import STATES_EIGHT, one_transfer_on_a_fabric_file

    _, fabric = one_transfer_on_a_fabric_file(tmp_path, 'rail_ocs', STATES_EIGHT, 8, 'sender_gpu')
    out = tmp_path / 'out'
    out.mkdir()
    matrix = out / 'tm.cm'
    os.link(fabric, matrix)
    original = fabric.read_bytes()
    missing = out / 'missing'
    monkeypatch.setattr(runner, '_run_with_heartbeat', lambda *a, **kw: pytest.fail('must not launch'))
    with pytest.raises(ValueError, match='would overwrite active ocs_topo_file input'):
        _direct_p2p(missing / '..', topology='rail_ocs', ocs_topo_file=str(matrix))
    assert not missing.exists() and list(out.iterdir()) == [matrix]
    assert matrix.read_bytes() == fabric.read_bytes() == original


def test_missing_intermediate_output_dir_accepts_distinct_spec(tmp_path, one_flow_network_spec, capsys):
    out = tmp_path / 'out'
    out.mkdir()
    path = tmp_path / 'spec.json'
    original = json.dumps(one_flow_network_spec).encode()
    path.write_bytes(original)
    spelling = out / 'missing' / '..'
    runner._reject_output_collisions(spelling, [('spec', str(path))])
    assert not (out / 'missing').exists()
    if runner.HTSIM_BIN.is_file():
        assert runner.main(['--spec', str(path), '--out-dir', str(spelling), '--no-build', '--stop-on-finished']) == 0
        result = json.loads(capsys.readouterr().out)
        assert result['expected_flows'] == result['finished_flows'] == 1
        assert (out / 'tm.cm').read_bytes().startswith(b'Nodes 16\n')
        assert path.read_bytes() == original


@pytest.mark.parametrize('finite_chain', [False, True], ids=['self-loop', '41-links'])
def test_cli_and_direct_output_symlink_loop(tmp_path, one_flow_network_spec, capsys, monkeypatch, finite_chain):
    out = tmp_path / 'out'
    out.mkdir()
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(one_flow_network_spec))
    originals = {name: f'previous {name}'.encode() for name in ('tm.cm', 'run', 'run.err', 'run.out')}
    for name, content in originals.items():
        (out / name).write_bytes(content)
    loop = out / 'idmap.txt'
    target = tmp_path / 'target'
    if finite_chain:
        target.write_bytes(b'previous map')
        next_link = target
        for i in range(40):
            link = tmp_path / f'link-{i}'
            link.symlink_to(next_link)
            next_link = link
        loop.symlink_to(next_link)
    else:
        loop.symlink_to(loop.name)
    original_link = os.readlink(loop)

    def assert_preserved():
        assert os.readlink(loop) == original_link
        if finite_chain:
            assert target.read_bytes() == b'previous map'
        assert {p.name: p.read_bytes() for p in out.iterdir() if p != loop} == originals

    args = ['--spec', str(path), '--out-dir', str(out), '--no-build', '--stop-on-finished']
    with monkeypatch.context() as m:
        m.setattr(runner, '_run_with_heartbeat', lambda *a, **kw: pytest.fail('must not launch'))
        assert runner.main(args) == 2
        error = capsys.readouterr().err
        assert f'cannot resolve symlink loop for path {loop}' in error and 'Traceback' not in error
        assert_preserved()
        with pytest.raises(ValueError, match='cannot resolve symlink loop') as exc:
            _direct_p2p(out)
        assert str(loop) in str(exc.value)
        assert_preserved()
        with pytest.raises(ValueError, match='cannot resolve symlink loop'):
            runner._resolved_path(loop)

    loop.unlink()
    if finite_chain:
        loop.symlink_to(tmp_path / 'link-38')  # idmap plus 39 more links.
    else:
        target = out / 'fresh-map'
        loop.symlink_to(target.name)
    runner._reject_output_collisions(out, [])
    assert runner._resolved_path(loop) == target
    if runner.HTSIM_BIN.is_file():
        assert runner.main(args) == 0
        assert json.loads(capsys.readouterr().out)['finished_flows'] == 1
        assert target.read_bytes() == loop.read_bytes() not in (b'', b'previous map')
        assert _direct_p2p(out).finished_flows == 1


@pytest.fixture(scope='module')
def latin1_env(tmp_path_factory):
    if not shutil.which('localedef'):
        pytest.skip('requires localedef')
    locale_root = tmp_path_factory.mktemp('locales')
    locale_name = 'en_US.ISO-8859-1'
    subprocess.run(['localedef', '--no-archive', '-i', 'en_US', '-f', 'ISO-8859-1',
                    str(locale_root / locale_name)], check=True)
    return dict(os.environ, LOCPATH=str(locale_root), LC_ALL=locale_name, PYTHONUTF8='0', PYTHONCOERCECLOCALE='0',
                PYTHONDONTWRITEBYTECODE='1', PYTEST_DISABLE_PLUGIN_AUTOLOAD='1',
                PYTHONPATH=os.pathsep.join(map(str, (REPO, REPO / 'python', REPO / 'tests'))))


def test_generated_config_paths_in_latin1_locale(tmp_path, latin1_env):
    # The filesystem codec is fixed at interpreter startup.
    tests = [f'{__file__}::test_rail_ocs_generated_schedule_utf8_before_writes[{case}]'
             for case in ('external', 'external-decoy', 'resolved', 'generated')]
    tests += [f'{__file__}::test_cli_and_direct_optical_path_preflight_preserves_inputs_and_outputs[{case}]'
              for case in ('mixnet-eps-utf8', 'mixnet-ocs-utf8', 'mixnet-map-utf8')]
    probe = (r"import os, pytest; assert os.fsencode('caf\u00e9.schedule') == b'caf\xe9.schedule'; "
             "raise SystemExit(pytest.main())")
    result = subprocess.run([sys.executable, '-B', '-c', probe, '-q', '-p', 'no:cacheprovider', '--import-mode=importlib',
                             f'--basetemp={tmp_path / "cases"}', *tests], cwd=tmp_path, env=latin1_env,
                            capture_output=True)
    assert result.returncode == 0, (result.stdout + result.stderr).decode('latin1')


def _rail_generation_case(tmp_path, **config):
    spec = _hierarchical_spec('allgather', 'rail_ocs')
    spec['topology']['rail_ocs'] = {'generate': True, 'schedule': {'pairs': [(0, 1), (2, 3), (4, 5), (6, 7)]},
                                   **config}
    path, out = tmp_path / 'spec.json', tmp_path / 'out'
    path.write_text(json.dumps(spec))
    out.mkdir()
    previous = {name: f'previous {name}'.encode() for name in
                ('rail_ocs.schedule', 'rail_ocs.topo', 'tm.cm', 'run.out', 'run.err', 'idmap.txt', 'run')}
    for name, content in previous.items():
        (out / name).write_bytes(content)
    args = ['--spec', str(path), '--out-dir', str(out), '--no-build', '--stop-on-finished']
    return args, out, previous


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='requires htsim_ndp')
@pytest.mark.parametrize('external', [False, True])
def test_generated_config_header_via_non_utf8_script(tmp_path, external):
    config = {}
    if external:
        schedule = tmp_path / 'external.schedule'
        content = b'slot 0\n' + b''.join(f'plane {p} 0-1 2-3 4-5 6-7\n'.encode() for p in range(8))
        schedule.write_bytes(content)
        config['schedule'] = {'file': str(schedule)}
    args, out, previous = _rail_generation_case(tmp_path, **config)
    script = tmp_path / os.fsdecode(b'runner-\xff.py')
    script.symlink_to(REPO / 'htsim_runner.py')
    run = subprocess.run([sys.executable, str(script), *args], cwd=tmp_path, capture_output=True)
    assert run.returncode == 0, run.stderr
    counts = json.loads(run.stdout)
    assert counts['finished_flows'] == counts['expected_flows'] == 16
    header = b'# Auto-generated by htsim_runner.py'
    assert header in (out / 'rail_ocs.topo').read_bytes().splitlines()
    if external:
        assert schedule.read_bytes() == content
        assert (out / 'rail_ocs.schedule').read_bytes() == previous['rail_ocs.schedule']
    else:
        assert header in (out / 'rail_ocs.schedule').read_bytes().splitlines()


def _preflight_subprocess(args, cwd, locale):
    # Run with the startup filesystem codec. A source-only tree can reach schedule
    # validation with an existing binary path; any attempt to start make or NDP fails.
    probe = ("import subprocess, sys; from pathlib import Path; from unittest.mock import patch; "
             "import htsim_runner as runner; runner.HTSIM_BIN = Path(sys.executable); "
             "guard = patch.object(subprocess, 'Popen', side_effect=AssertionError('unexpected subprocess')); "
             "guard.start(); sys.exit(runner.main(sys.argv[1:]))")
    env = dict(os.environ, LC_ALL=locale, PYTHONUTF8='0', PYTHONCOERCECLOCALE='0',
               PYTHONPATH=os.pathsep.join(map(str, (REPO, REPO / 'python'))))
    return subprocess.run([sys.executable, '-B', '-c', probe, *args], cwd=cwd, env=env, capture_output=True)


@pytest.mark.parametrize('locale', ['C', 'C.UTF-8'])
@pytest.mark.parametrize('escape', [False, True], ids=['literal', 'escaped'])
def test_utf8_json_preserves_schedule_identity(tmp_path, locale, escape):
    actual, decoy = tmp_path / 'café.schedule', tmp_path / 'caf.schedule'
    actual.write_bytes(b'slot 0\nplane 666 0-1\n')
    runner.generate_rail_ocs_schedule(decoy, tors=8, planes=8, pairs=[(0, 1), (2, 3), (4, 5), (6, 7)])
    args, out, previous = _rail_generation_case(tmp_path, schedule={'file': str(actual)})
    path = tmp_path / 'spec.json'
    spec = json.dumps(json.loads(path.read_bytes()), ensure_ascii=escape).encode('utf-8')
    path.write_bytes(spec)
    result = _preflight_subprocess(args, tmp_path, locale)
    assert result.returncode == 2, result.stderr
    error = (b'ScheduleFile path is not valid UTF-8' if locale == 'C'
             else b'rail_ocs schedule: plane out of range (planes=8): 666')
    assert error in result.stderr and b'Traceback' not in result.stderr
    assert {p.name: p.read_bytes() for p in out.iterdir()} == previous
    assert path.read_bytes() == spec


@pytest.mark.parametrize('suffix,content,error', [
    ('.json', b'{"value":"\xff"}', b'not valid JSON'), ('.spec', b'{', b'not valid JSON'),
    ('.yaml', b'value: \xff', b'not valid UTF-8 YAML'), ('.yml', b'value: [', b'not valid UTF-8 YAML'),
])
def test_invalid_spec_bytes_or_syntax_precede_build_and_writes(tmp_path, suffix, content, error):
    _, out, previous = _rail_generation_case(tmp_path)
    path = tmp_path / ('invalid' + suffix)
    path.write_bytes(content)
    result = _preflight_subprocess(['--spec', str(path), '--out-dir', str(out), '--build'], tmp_path, 'C')
    assert result.returncode == 2, result.stderr
    assert b'Error: spec file' in result.stderr and error in result.stderr and b'Traceback' not in result.stderr
    assert {p.name: p.read_bytes() for p in out.iterdir()} == previous


def test_unrepresentable_output_path_rejected_in_c_locale(tmp_path, one_flow_network_spec):
    one_flow_network_spec['runner']['out_dir'] = str(tmp_path / 'café')
    path = tmp_path / 'spec.json'
    path.write_bytes(json.dumps(one_flow_network_spec).encode('ascii'))
    result = _preflight_subprocess(['--spec', str(path), '--build'], tmp_path, 'C')
    assert result.returncode == 2, result.stderr
    assert b'output path is not representable in the filesystem encoding' in result.stderr
    assert b'Traceback' not in result.stderr and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('token', ['\udcff', 'fifo drop', 'fifo\nBad 1', 'fifo\x00', 'fifo\x7f',
                                   'fif0', False, True, 123])
def test_invalid_generated_queue_token_precedes_build_or_write(tmp_path, monkeypatch, capsys, token):
    args, out, previous = _rail_generation_case(tmp_path, ocs_queue_type=token)
    monkeypatch.setattr(runner, '_build_htsim_if_needed', lambda *_: pytest.fail('must not build'))
    monkeypatch.setattr(runner, 'run_htsim', lambda *a, **kw: pytest.fail('must reject before run_htsim'))
    assert runner.main(args) == 2
    err = capsys.readouterr().err
    assert f'OcsQueueType must be one of fifo|composite|random, got {token!r}' in err and 'Traceback' not in err
    for topo in (out / 'rail_ocs.topo', tmp_path / 'fresh' / 'rail_ocs.topo'):
        with pytest.raises(ValueError, match='OcsQueueType'):
            _generate_test_rail_topology(topo, out / 'rail_ocs.schedule', token)
    assert not (tmp_path / 'fresh').exists()
    assert {p.name: p.read_bytes() for p in out.iterdir()} == previous


@pytest.mark.parametrize('token', ['FiFo', 'COMPOSITE', 'Random', None, ''])
def test_valid_generated_queue_types(tmp_path, capsys, token):
    args, out, _ = _rail_generation_case(tmp_path, ocs_queue_type=token)
    declaration = f"OcsQueueType {token or 'fifo'}".encode()
    topo = _generate_test_rail_topology(tmp_path / 'standalone.topo', out / 'rail_ocs.schedule', token)
    assert declaration in topo.read_bytes().splitlines()
    if runner.HTSIM_BIN.is_file():
        assert runner.main(args) == 0
        result = json.loads(capsys.readouterr().out)
        assert result['expected_flows'] == result['finished_flows'] == 16
        assert declaration in (out / 'rail_ocs.topo').read_bytes().splitlines()


def test_topology_render_failure_preserves_generated_schedule(tmp_path, monkeypatch, capsys):
    args, out, previous = _rail_generation_case(tmp_path, slot_us=0)
    monkeypatch.setattr(runner, 'HTSIM_BIN', Path(sys.executable))  # Exists even in a source-only tree.
    monkeypatch.setattr(runner, '_run_with_heartbeat', lambda *a, **kw: pytest.fail('must not launch'))
    assert runner.main(args) == 2
    assert 'rail_ocs topo: slot_us must be > 0' in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in out.iterdir()} == previous


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='requires htsim_ndp')
@pytest.mark.parametrize('directory', ['ascii', 'café'])
def test_latin1_predictor_writes_portable_spec(tmp_path, latin1_env, directory):
    spec = data(8192, profile=None, kind='p2p', p2p_dst_index=8)
    spec.update(topology={'kind': 'rail', 'servers_per_tor': 2}, runner={'out_dir': str(tmp_path / directory)})
    probe = (r"import json, os, sys; assert os.fsencode('caf\u00e9') == b'caf\xe9'; "
             "from collective_sim_core import predict_collective_time; "
             "print(json.dumps(predict_collective_time(json.loads(sys.argv[1]))['raw_runner_payload']))")
    proc = subprocess.run([sys.executable, '-B', '-c', probe, json.dumps(spec)], cwd=tmp_path, env=latin1_env,
                          capture_output=True)
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)
    assert (result['finished_flows'], result['expected_flows'], result['makespan_us']) == (1, 1, 2.7712)
    assert (tmp_path / os.fsdecode(directory.encode('latin1')) / 'tm.cm').is_file()


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='requires htsim_ndp')
@pytest.mark.parametrize('directory', ['-results', 'plain'])
def test_predictor_relative_output_directory(tmp_path, monkeypatch, directory):
    monkeypatch.chdir(tmp_path)
    spec = data(8192, profile=None, kind='p2p', p2p_dst_index=8)
    spec.update(topology={'kind': 'rail', 'servers_per_tor': 2}, runner={'out_dir': directory})
    payload = predict_collective_time(spec)['raw_runner_payload']
    assert payload['out_dir'] == directory
    assert (payload['expected_flows'], payload['finished_flows'], payload['makespan_us']) == (1, 1, 2.7712)
    assert (tmp_path / directory / 'tm.cm').is_file()


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='requires htsim_ndp')
@pytest.mark.parametrize('directory,child_io', [
    pytest.param(os.fsdecode(b'cafe-\xff'), 'utf-8', id='surrogateescape'),
    pytest.param('ascii', 'utf-8', id='ascii-control'),
    pytest.param('café', 'latin-1', id='latin1-child'),
    pytest.param('café', 'utf-8', id='matching-utf8'),
    pytest.param('diagnostic-ÿþ\x80', 'latin-1', id='non-utf8-stderr'),
    pytest.param(os.fsdecode(b'cafe-\xff'), 'latin-1', id='surrogateescape-latin1-child'),
    pytest.param('line\u2028separator', 'utf-8', id='line-separator'),
    pytest.param('paragraph\u2029separator', 'utf-8', id='paragraph-separator'),
    pytest.param('普通', 'utf-8', id='ordinary-unicode'),
    pytest.param('café', 'utf-16', id='wide-stdio'),
])
def test_predictor_result_channel(tmp_path, directory, child_io):
    out = str(tmp_path / directory)
    spec = data(8192, profile=None, kind='p2p', p2p_dst_index=8)
    spec.update(topology={'kind': 'rail', 'servers_per_tor': 2}, runner={'out_dir': out, 'progress': True})
    # Start the predictor in a UTF-8 locale; only its runner inherits child_io.
    env = dict(os.environ, LC_ALL='C.UTF-8', PYTHONIOENCODING='utf-8', PYTHONPATH=str(REPO / 'python'))
    probe = ("import json, os, sys; from collective_sim_core import predict_collective_time; "
             "os.environ['PYTHONIOENCODING'] = sys.argv[2]; "
             "print(json.dumps(predict_collective_time(json.loads(sys.argv[1]))))")
    proc = subprocess.run([sys.executable, '-B', '-c', probe, json.dumps(spec), child_io], cwd=tmp_path,
                          env=env, capture_output=True, check=True)
    result = json.loads(proc.stdout)
    payload = result['raw_runner_payload']
    assert result['predicted_time_ms'] == 2.7712 / 1000
    assert (payload['expected_flows'], payload['finished_flows'], payload['makespan_us']) == (1, 1, 2.7712)
    assert payload['out_dir'] == out
    stdout = payload['_stdout']
    assert stdout.isascii() and stdout.count('\n') == 1 and stdout.endswith('}\n')
    if directory.startswith('diagnostic-'):
        # Progress includes the original path as raw ff fe 80 on the child's stderr.
        assert 'diagnostic-\ufffd\ufffd\ufffd' in payload['_stderr']


def test_runner_json_reader_uses_only_lf_as_delimiter():
    from collective_sim_core.runner import _extract_json_from_stdout
    # Tolerate non-JSON output, even following a UTF-8 result with literal U+2028.
    assert _extract_json_from_stdout('{"path":"a\u2028b"}\n'.encode() + b'{\xff}\n') == {'path': 'a\u2028b'}


@pytest.mark.parametrize('encoding', ['surrogate-path', 'surrogate-note', 'utf-8-sig', 'utf-16-le', 'utf-16-be',
                                      'utf-32-le', 'utf-32-be', 'utf-16', 'utf-32', 'utf-8'])
def test_json_wire_encoding_before_writes(tmp_path, one_flow_network_spec, encoding):
    spec = one_flow_network_spec
    if encoding == 'surrogate-path':
        out = tmp_path / os.fsdecode(b'out-\xff')
        spec['runner']['out_dir'] = str(tmp_path / 'out-MARKER')
    else:
        out = tmp_path / 'out-good'
        spec['runner']['out_dir'] = str(out)
    spec['note'] = 'MARKER' if encoding == 'surrogate-note' else 'café'
    text = json.dumps(spec, ensure_ascii=False)
    if encoding.startswith('surrogate-'):
        raw = text.encode('utf-8').replace(b'MARKER', b'\xed\xb3\xbf' if encoding == 'surrogate-path' else b'\xed\xa0\x80')
    else:
        raw = text.encode(encoding)
    path = tmp_path / 'spec.json'
    path.write_bytes(raw)
    out.mkdir()
    matrix = out / 'tm.cm'
    matrix.write_bytes(b'previous matrix')
    if encoding == 'utf-8':
        assert runner._load_spec_file(path) == spec
        if runner.HTSIM_BIN.is_file():
            proc = _run_saved_spec(path, out)
            assert proc.returncode == 0 and json.loads(proc.stdout)['finished_flows'] == 1, proc.stderr
    else:
        proc = _preflight_subprocess(['--spec', str(path), '--build'], tmp_path, 'C.UTF-8')
        assert proc.returncode == 2 and b'is not valid JSON' in proc.stderr and b'Traceback' not in proc.stderr
        assert list(out.iterdir()) == [matrix] and matrix.read_bytes() == b'previous matrix'


@pytest.mark.parametrize('before,after,leaf,target_exists', [
    (0, 0, 41, True), (0, 41, 0, True), (20, 0, 21, True),
    (0, 0, 40, True), (0, 40, 0, True), (20, 0, 20, True),
    (0, 0, 41, False), (0, 0, 1, False), (0, 0, 'loop', False),
])
def test_missing_parent_symlink_budget(tmp_path, one_flow_network_spec, monkeypatch, capsys,
                                       before, after, leaf, target_exists):
    def chain(first, links, target):
        for i in reversed(range(1, links)):
            next_link = first.with_name(f'{first.name}-{i}')
            next_link.symlink_to(os.path.relpath(target, next_link.parent))
            target = next_link
        first.symlink_to(target)  # Absolute targets also count toward the same lookup.
        return first

    out = tmp_path / 'out'
    out.mkdir()
    anchor = chain(tmp_path / 'prefix', before, out) if before else out
    spelling = anchor / 'missing' / '..'
    if after:
        chain(out / 'dir', after, tmp_path / 'storage')
        spelling = spelling / 'dir'
        out = tmp_path / 'storage'
        out.mkdir()
    target = tmp_path / 'map' if leaf else out / 'idmap.txt'
    if target_exists:
        target.write_bytes(b'previous map')
    if leaf == 'loop':
        (out / 'idmap.txt').symlink_to('idmap.txt')
    elif leaf:
        chain(out / 'idmap.txt', leaf, target)
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(one_flow_network_spec))
    old = {name: name.encode() for name in ('tm.cm', 'run', 'run.out', 'run.err')}
    for name, content in old.items():
        (out / name).write_bytes(content)
    args = ['--spec', str(path), '--out-dir', str(spelling), '--no-build', '--stop-on-finished']
    if leaf == 'loop' or before + after + leaf > 40:
        monkeypatch.setattr(runner, '_build_htsim_if_needed', lambda *_: pytest.fail('must not build'))
        monkeypatch.setattr(runner, '_run_with_heartbeat', lambda *a, **kw: pytest.fail('must not launch'))
        assert runner.main(args) == 2
        assert 'cannot resolve symlink loop' in capsys.readouterr().err
        assert not (anchor / 'missing').exists() and {name: (out / name).read_bytes() for name in old} == old
        assert target.read_bytes() == b'previous map' if target_exists else not target.exists()
    else:
        assert runner._resolved_path(spelling / 'idmap.txt') == target
        if runner.HTSIM_BIN.is_file():
            assert runner.main(args) == 0
            assert json.loads(capsys.readouterr().out)['finished_flows'] == 1
            assert target.read_bytes() not in (b'', b'previous map')


@pytest.mark.parametrize('row', [b'plane 0', b'plane 0 \xff0-1', b'plane 0 0-1\xc2\xa02-3',
                                 b'plane 0 +0-1', b'plane 0 0-1x', b'plane 0 0-0_1', b'plane +0 0-1',
                                 b'plane 0_0 0-1', b'slot'])
def test_external_schedule_byte_grammar_precedes_writes(tmp_path, monkeypatch, capsys, row):
    path = tmp_path / 'external.schedule'
    other_planes = b''.join(b'plane %d 0-1 2-3 4-5 6-7\n' % p for p in range(1, 8))
    path.write_bytes(b'slot 0\n' + row + b'\n' + other_planes)
    args, out, previous = _rail_generation_case(tmp_path, schedule={'file': str(path)})
    monkeypatch.setattr(runner, 'HTSIM_BIN', Path(sys.executable))
    monkeypatch.setattr(runner, '_run_with_heartbeat', lambda *a, **kw: pytest.fail('must not launch'))
    assert runner.main(args) == 2 and 'rail_ocs schedule: bad ' in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in out.iterdir()} == previous


def test_external_schedule_matches_native_peer_arrays(tmp_path):
    if not shutil.which('g++'):
        pytest.skip('requires native toolchain')
    dc = REPO / 'sim/datacenter'
    oracle = tmp_path / 'read-schedule'
    source = r'''
#include "rail_ocs_schedule.h"
#include <iostream>
int main(int argc, char** argv) {
    RailOcsStaticSchedule s;
    if (!load_rail_ocs_static_schedule_slot0(argv[1], 8, 8, s)) return 1;
    for (const auto& plane : s.peer) {
        for (auto peer : plane) std::cout << peer << ' ';
        std::cout << '\n';
    }
}
'''
    subprocess.run(['g++', '-std=c++11', '-I', dc, dc / 'rail_ocs_schedule.cpp', '-x', 'c++', '-', '-o', oracle],
                   input=source, text=True, capture_output=True, check=True)
    schedule = tmp_path / 'external.schedule'
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    runner.generate_rail_ocs_schedule(schedule, tors=8, planes=8, pairs=pairs)
    generated = schedule.read_bytes()
    # Include comments with opaque bytes, all C whitespace, ignored slots and plane redefinition.
    for raw, all_planes in [(generated, True), (generated + b'slot 1\nplane 0\nslot 0\nplane\t03\v1-7\f2-4\r\n', True),
                            (b' \t#\xff\nslot 00\nplane 1 junk\nslot 0\nplane 6 1-3\n', False)]:
        schedule.write_bytes(raw)
        runner.validate_rail_ocs_schedule_file(schedule, tors=8, planes=8, require_all_planes=all_planes)
        peers = [[-1] * 8 for _ in range(8)]
        for p, mapping in runner._rail_ocs_slot0_planes(schedule, 8, 8):
            peers[p] = [-1] * 8
            for a, b in mapping:
                peers[p][a], peers[p][b] = b, a
        rows = subprocess.check_output([oracle, schedule], text=True).splitlines()
        assert peers == [list(map(int, row.split())) for row in rows]


@pytest.mark.parametrize('value', ['', ['']])
def test_array_queue_type_cannot_replace_topology(tmp_path, monkeypatch, capsys, value):
    np = pytest.importorskip('numpy')
    token = np.array(value)
    args, out, previous = _rail_generation_case(tmp_path)
    with pytest.raises(ValueError, match='OcsQueueType'):
        _generate_test_rail_topology(out / 'rail_ocs.topo', out / 'rail_ocs.schedule', token)
    # These values can reach the generator from Python, but JSON has no array scalar type.
    spec = runner._load_spec_file(tmp_path / 'spec.json')
    spec['topology']['rail_ocs']['ocs_queue_type'] = token
    monkeypatch.setattr(runner, '_load_spec_file', lambda _: spec)
    assert runner.main(args) == 2 and 'OcsQueueType' in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in out.iterdir()} == previous


def test_generated_schedule_path_error_in_c_locale(tmp_path):
    _, out, previous = _rail_generation_case(tmp_path)
    path = tmp_path / 'spec.json'
    spec = json.loads(path.read_bytes())
    spec['runner'] = {'out_dir': str(out / 'café')}
    path.write_text(json.dumps(spec), encoding='utf-8')
    proc = _preflight_subprocess(['--spec', str(path), '--build'], tmp_path, 'C')
    assert proc.returncode == 2 and b'ScheduleFile path is not valid UTF-8' in proc.stderr, proc.stderr
    assert b'Traceback' not in proc.stderr and {p.name: p.read_bytes() for p in out.iterdir()} == previous


@pytest.mark.parametrize('section,field,value,label,kind', [
    ('topology', 'podsize', 8.0, 'topology.podsize', 'non-negative'),
    ('topology', 'tor_down', True, 'topology.tor_down', 'non-negative'),
    ('topology', 'tor_up', False, 'topology.tor_up', 'non-negative'),
    ('topology', 'tor_up', -1, 'topology.tor_up', 'non-negative'),
    ('topology', 'oversub', '1', 'topology.oversub', 'non-negative'),
    ('topology', 'oversub', '', 'topology.oversub', 'non-negative'),
    ('job', 'nodes', 16.0, 'nodes', 'non-negative'),
    ('network', 'linkspeed_mbps', 0.0, 'network.linkspeed_mbps', 'positive'),
])
def test_fattree_filename_requires_exact_ints(tmp_path, one_flow_network_spec, section, field, value, label, kind):
    spec = one_flow_network_spec
    spec['topology'] = dict(type='fattree3', podsize=8, tor_down=4, tor_up=0, oversub=1)
    spec[section][field] = value
    path, out = tmp_path / 'spec.json', tmp_path / 'out'
    original = json.dumps(spec).encode()
    path.write_bytes(original)
    out.mkdir()
    topo = out / 'fattree3_16n_pod8_td4_tu4_nb_400000mbps.topo'
    os.link(path, topo)

    proc = _run_saved_spec(path, out)
    assert proc.returncode == 2 and proc.stdout == '', proc.stderr
    assert f'Error: {label} must be a {kind} integer, got {value!r}' in proc.stderr and 'Traceback' not in proc.stderr
    assert list(out.iterdir()) == [topo] and topo.samefile(path) and path.read_bytes() == original


@pytest.mark.parametrize('podsize,error', [(8.0, 'topology.podsize must be a non-negative integer'),
                                           (8, 'would overwrite active spec input')])
def test_direct_fattree_protects_spec(tmp_path, podsize, error):
    path, out = tmp_path / 'spec.json', tmp_path / 'out'
    path.write_bytes(b'{"keep": true}')
    out.mkdir()
    topo = out / 'fattree3_16n_pod8_td4_tu4_nb_400000mbps.topo'
    os.link(path, topo)
    with pytest.raises(ValueError, match=error):
        _direct_p2p(out, topology='fattree3', tor_down=4, podsize=podsize, _protected_inputs=[('spec', path)])
    assert list(out.iterdir()) == [topo] and topo.samefile(path) and path.read_bytes() == b'{"keep": true}'


def test_run_htsim_runner_from_leading_dash_checkout(tmp_path, monkeypatch):
    from collective_sim_core.runner import run_htsim_runner

    monkeypatch.chdir(tmp_path)
    checkout = Path('-checkout')
    checkout.mkdir()
    (checkout / 'htsim_runner.py').write_text(
        'import argparse, json\nfrom pathlib import Path\n'
        'parser = argparse.ArgumentParser()\nparser.add_argument("--spec", type=Path, required=True)\n'
        'print(json.dumps({"seen": json.loads(parser.parse_args().spec.read_text())["marker"]}))\n'
    )
    result = run_htsim_runner(repo_root=checkout, spec={'marker': 'dash-root'})
    assert result['seen'] == 'dash-root'

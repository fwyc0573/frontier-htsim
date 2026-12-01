"""Host schedule, trigger graph, and CPU prices of grouped NCCL ring all-gathers."""
import csv
import json
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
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
    ring_allgather_record,
    scenario_template,
    topology_rail_optimized,
)
from collective_sim_core.schema import ClusterConfig, CollectiveConfig, NetworkConfig, ParallelismConfig, RunnerConfig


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
            assert {f.size for f in current} == {items[step//(n-1)]}
            if step == 0:
                assert all(f.start == 0 and f.trigger is None for f in current)
                continue
            previous = channel[(step-1)*n:step*n]
            for i, f in enumerate(current):
                own, incoming = previous[i], previous[i-1]
                assert f.start is None and f.trigger == incoming.recv_done_trigger
                assert f.trigger == (own.send_start_trigger if own.intra_server_ps is None else own.send_done_trigger)
    assert offset == len(emitted)


def test_local_egress_sums_only_local_outgoing_channels():
    emitted, _ = flows([4096,4096],8,2,2)
    for f in emitted:
        if f.src//4 != f.dst//4:
            assert f.intra_server_ps is None
        else:
            assert f.intra_server_ps == (4096 if f.src % 4 in (0,3) else 8192)*1000


def test_local_egress_uses_current_stripe_on_this_channel_and_maximum_on_the_other():
    # Rank 1 has local outgoing edges on both rings. Channel 0 carries two
    # different sizes; channel 1 charges only the larger of them.
    emitted, _ = flows([3072, 7184, 3073], 8, 2, 2)
    charges = {(f.size, f.intra_server_ps) for f in emitted if f.src == 1}
    assert charges == {(3072, (3072 + 7184) * 1000), (3073, (3073 + 7184) * 1000),
                       (7184, (7184 + 3073) * 1000)}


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
def test_named_profile_builders_match_from_dict_on_h200_and_keep_h800_ll_only(tmp_path, n, servers):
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
    assert h800_sc.allgather_group_diagnostics() == {'protocol_source': 'll_only', 'overridden_hardware_fields': []}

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


def test_runner_nchannels_help_distinguishes_scalar_and_grouped_payloads(capsys):
    with pytest.raises(SystemExit) as exc:
        runner.main(['--help'])
    assert exc.value.code == 0
    help_text = ' '.join(capsys.readouterr().out.split()).replace('one- element', 'one-element')
    assert 'For scalar or one-element vector payloads, each channel independently carries 1/nchannels of the data.' in help_text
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
        rc_hw, _, stdout_hw, _ = _run_cli(custom_spec, ['--linkspeed-mbps', '200000'], tmp_path, 'custom_hw', capsys)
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

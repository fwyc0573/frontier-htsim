"""Host schedule, trigger graph, and CPU prices of grouped NCCL ring all-gathers."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import htsim_runner as runner
from collective_sim_core import (
    Scenario,
    get_scenario_profile_builder,
    predict_collective_time,
    scenario_profile_h200_rail,
    scenario_profile_h800_rail,
)
from collective_sim_core.allgather_plan import channel_work, plan_allgather
from collective_sim_core.scenario_profiles import _RING_ALLGATHER_RECORDS, ring_allgather_record
from collective_sim_core.schema import CollectiveConfig, NetworkConfig, ParallelismConfig, RunnerConfig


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

    # Spec carrying a tuning record without scenario_profile rejects binding/hardware overrides before output.
    profileless = dict(stock_c16)
    profileless.pop('scenario_profile')
    for idx, bad_args in enumerate((['--nchannels', '8'], ['--participant-ranks', '0,1,2,3,4,5,6,7'],
                                    ['--linkspeed-mbps', '200000'])):
        rc, out_bad, _, err = _run_cli(profileless, bad_args, tmp_path, f'profileless_{idx}', capsys)
        assert rc == 2 and not out_bad.exists() and 'scenario_profile' in err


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
    help_text = ' '.join(capsys.readouterr().out.split()).replace('byte- vector', 'byte-vector')
    assert 'For scalar payloads, each channel independently carries 1/nchannels of the data.' in help_text
    assert 'For grouped allgather byte-vector payloads, nchannels is the pool of available channels' in help_text
    assert 'unused channels carry no traffic' in help_text

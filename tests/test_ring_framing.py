"""NCCL v2.30.7-1 wire sizes and the H200 EP16/EP32 T33 rank-zero ring records."""
import io
import json
import os
from dataclasses import replace
from pathlib import Path
import subprocess
import sys

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import htsim_runner as runner
from collective_sim_core import Scenario, predict_collective_time
from collective_sim_core.allgather_plan import channel_work, wire_bytes


@pytest.mark.parametrize('b,expected', [(0, 0), (1, 16), (7, 16), (8, 16), (9, 32), (15, 32), (24, 48), (48, 96)])
def test_ll_lines_and_simple_identity(b, expected):
    assert wire_bytes(b, 'LL') == expected
    assert wire_bytes(b, 'Simple') == wire_bytes(b, None) == b


@pytest.mark.parametrize('b,expected', [(0, 0), (1, 2048), (120, 2048), (121, 2048), (1919, 2048),
                                        (1920, 2048), (1921, 4096), (3840, 4096), (3841, 6144)])
def test_ll128_posts_whole_warp_slices_to_the_network(b, expected):
    # prims_ll128.h:292-306,70-79 posts the full slice to the FIFO. net.cc:1364,1414
    # uses that exact byte count for isend; it does not trim the last slice to 128-B lines.
    assert wire_bytes(b, 'LL128') == expected


def scenario(n, kind, payload, profile='h200_rail', *, nchannels=16):
    return Scenario.from_dict(dict(scenario_profile=profile, cluster=dict(servers=n//8, gpus_per_server=8),
        parallelism=dict(ep=n), collective=dict(kind=kind, tensor_bytes=payload, domain_dims=['EP'],
        placement_order=['EP'], nchannels=nchannels, allgather_model='nccl_ring', reducescatter_model='nccl_ring')))


def check_plan_and_emission(monkeypatch, sc, expected):
    n, payload = sc.parallelism.ep, sc.collective.tensor_bytes
    logical = list(payload) if isinstance(payload, tuple) else [payload]
    exported = sc.to_runner_spec()['collective']
    record = exported['ring_tuning_record']
    assert record == {k: list(v) for k, v in sc.ring_tuning_record.items()}
    spec = runner.CollectiveSpec(sc.collective.kind, ('EP',), ('EP',), True, nchannels=16,
        allgather_model='nccl_ring', reducescatter_model='nccl_ring', ring_tuning_record=record, nvlink_hop=(.5, 360))
    plans, framed = [], []
    plan = runner.plan_allgather

    def observe(sizes, *args, **kwargs):
        assert list(sizes) == logical
        tasks = plan(sizes, *args, **kwargs)
        plans.append(tasks)
        return tasks

    def frame(b, p):
        framed.append((b, p))
        return wire_bytes(b, p)

    monkeypatch.setattr(runner, 'plan_allgather', observe)
    monkeypatch.setattr(runner, 'wire_bytes', frame)
    flows, _ = runner._collective_flows(spec=spec, nodes=n, servers=n//8, gpus_per_server=8, tp=1,
                                        cp=1, dp=1, ep=n, tensor_bytes=exported['tensor_bytes'], seed=0)
    [tasks] = plans
    assert [(t.protocol, t.first_channel, t.first_channel + len(t.stripes) - 1) for t in tasks] == expected
    assert [sum(t.stripes) for t in sorted(tasks, key=lambda t: t.issue_index)] == logical
    assert sum(map(sum, channel_work(tasks, 16))) == sum(logical)
    stripes = [(b, t.protocol) for ch in range(16) for t in tasks for j, b in enumerate(t.stripes, t.first_channel)
               if j == ch]
    assert framed == stripes  # framing occurs exactly once per stripe, after the planner returns
    assert len(flows) == len(stripes) * n * (n-1)
    for j, (b, proto) in enumerate(stripes):
        size = wire_bytes(b, proto)
        for f in flows[j*n*(n-1):(j+1)*n*(n-1)]:
            assert f.size == size
            assert (f.intra_server_lat_ps, f.intra_server_tx_ps) == (
                (500_000, round(size * 1000 / 360)) if f.src//8 == f.dst//8 else (None, None))
    assert sc.to_runner_spec()['collective'] == exported
    assert exported['tensor_bytes'] == (logical if isinstance(payload, tuple) else payload)


@pytest.mark.parametrize('n', [16, 32])
@pytest.mark.parametrize('kind', ['allgather', 'reducescatter'])
@pytest.mark.parametrize('size,proto,last', [(8192, 'LL', 1), (8264, 'LL', 1),
                                            (6291456, 'Simple', 15), (6346752, 'Simple', 15)])
def test_scalar_ring_uses_t33_channel_thresholds(monkeypatch, n, kind, size, proto, last):
    # T33 observes hidden AG and RS at the hidden sizes; packed AG supplies the
    # other two observations. The same NCCL Ring rule also applies to packed-size RS.
    sc = scenario(n, kind, size)
    assert 'protocol_source' not in sc.to_runner_spec()['collective']
    check_plan_and_emission(monkeypatch, sc, [(proto, 0, last)])


@pytest.mark.parametrize('n', [16, 32])
def test_t6144_group_keeps_logical_plan_across_framing(monkeypatch, n):
    sc = scenario(n, 'allgather', [6291456, 18432, 36864])
    check_plan_and_emission(monkeypatch, sc, [('LL', 0, 0), ('LL', 0, 0), ('Simple', 0, 15)])


def test_implicit_ep_groups_reuse_one_logical_plan(monkeypatch):
    # DP2 repeats the same EP16 communicator on two more servers.
    record = scenario(16, 'allgather', 8264).ring_tuning_record
    spec = runner.CollectiveSpec('allgather', ('EP',), ('EP', 'DP'), True,
                                allgather_model='nccl_ring', nchannels=16, ring_tuning_record=record)
    calls = []
    plan = runner.plan_allgather

    def observe(*args):
        calls.append(args)
        return plan(*args)

    monkeypatch.setattr(runner, 'plan_allgather', observe)
    flows, _ = runner._collective_flows(spec=spec, nodes=32, servers=4, gpus_per_server=8, tp=1,
                                        cp=1, dp=2, ep=16, tensor_bytes=8264, seed=0)
    assert calls == [([8264], 16, 16, record)]
    for group in (0, 1):
        nic = [f.size for f in flows if f.src//16 == group and f.src//8 != f.dst//8]
        assert sum(nic) == 2 * 15 * 2 * 8264


@pytest.mark.parametrize('profile', [None, 'h800_rail'])
def test_ll_only_fallback_never_invents_a_record(profile):
    sc = scenario(16, 'allgather', [24, 48], profile)
    assert sc.ring_tuning_record is None and sc.allgather_group_diagnostics()['protocol_source'] == 'll_only'
    for kind in ('allgather', 'reducescatter'):
        for payload in (8264, [8264]):
            coll = scenario(16, kind, payload, profile).to_runner_spec()['collective']
            assert 'ring_tuning_record' not in coll and 'protocol_source' not in coll


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='requires htsim_ndp')
@pytest.mark.parametrize('kind', ['allgather', 'reducescatter'])
@pytest.mark.parametrize('profile', [None, 'h200_rail', 'explicit LL128'])
def test_scalar_singleton_matrix_and_cpu_price_match(tmp_path, kind, profile):
    results = []
    for i, payload in enumerate((8264, [8264])):
        out = tmp_path / str(i)
        sc = scenario(16, kind, payload, None if profile == 'explicit LL128' else profile)
        if profile == 'explicit LL128':
            sc = replace(sc, ring_tuning_record={'LL': (0, 0), 'LL128': (1, 1), 'Simple': (0, 0)})
        sc = replace(sc, runner=replace(sc.runner, out_dir=str(out), stop_on_finished=True),
                     intra_server=replace(sc.intra_server, model='nvlink_analytic'))
        result = predict_collective_time(sc, repo_root=REPO)
        raw = result['raw_runner_payload']
        assert 'protocol_source' not in raw
        assert result['predicted_time_ms'] > 0
        # LL128 plans four 2048-byte stripes and a 72-byte tail: 2+2+2+2+1 wire slices.
        expected = {'h200_rail': 2 * 8264, None: 8264, 'explicit LL128': 9 * 2048}[profile]
        assert raw['tm_total_bytes'] == 2 * 15 * expected
        results.append(((out/'tm.cm').read_bytes(), result['predicted_time_ms']))
    assert results[0] == results[1]


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='requires htsim_ndp')
@pytest.mark.parametrize('kind', ['allgather', 'reducescatter'])
@pytest.mark.parametrize('size,wire', [(8192, 491520), (8192.0, 491520), (8192.5, None), (8193, 492000)])
def test_recorded_scalar_ring_byte_count(tmp_path, kind, size, wire):
    if wire is None:
        with pytest.raises(ValueError, match='nccl_ring must be an integer byte count'):
            scenario(16, kind, size)
        spec = scenario(16, kind, 8192).to_runner_spec()
        spec['collective']['tensor_bytes'] = size
    else:
        spec = scenario(16, kind, size).to_runner_spec()
        assert type(spec['collective']['tensor_bytes']) is int
        assert spec['collective']['ring_tuning_record']['LL'] == [23.3, 41.6]
    path, out = tmp_path / 'spec.json', tmp_path / 'out'
    path.write_text(json.dumps(spec))
    run = subprocess.run([sys.executable, str(REPO / 'htsim_runner.py'), '--spec', str(path), '--out-dir', str(out),
                          '--no-build', '--stop-on-finished'], capture_output=True, text=True)
    if wire is None:
        assert run.returncode == 2 and 'nccl_ring must be an integer byte count' in run.stderr and not out.exists()
    else:
        assert run.returncode == 0, run.stderr
        result = json.loads(run.stdout)
        assert result['finished_flows'] == result['expected_flows'] == 480
        assert result['tm_total_bytes'] == wire


@pytest.mark.parametrize('kind', ['allgather', 'reducescatter'])
def test_numpy_integer_channels_export_as_python_integers(kind):
    np = pytest.importorskip('numpy')
    from collective_sim_core.allgather_plan import validate_group_limits
    from collective_sim_core.scenario_profiles import ring_allgather_record

    expected = scenario(16, kind, 8192, nchannels=16)
    assert expected.ring_tuning_record['LL'] == (23.3, 41.6)
    for channels in (np.int64(16), np.array(16, dtype=np.int64)):
        sc = scenario(16, kind, 8192, nchannels=channels)
        assert type(sc.collective.nchannels) is int
        assert sc.ring_tuning_record == ring_allgather_record('h200_rail', 16, 2, channels) == expected.ring_tuning_record
        assert json.dumps(sc.to_runner_spec()) == json.dumps(expected.to_runner_spec())
        validate_group_limits(2, channels)


def test_ll_native_size_boundary_before_flow_emission_and_serialization(tmp_path):
    limit = (1 << 63) - 8
    flows, triggers = [], []
    kwargs = dict(node_to_server={0: 0, 8: 1}, exclude_intra_server=True, nvlink_hop=None,
                  flows=flows, triggers=triggers)
    dest = tmp_path / 'tm.cm'
    runner._emit_ring_chain([[0, 8]], [[(limit, 'LL')]], **kwargs)
    assert [f.size for f in flows] == [2**64 - 16] * 2
    runner._write_tm(dest, nodes=16, flows=flows, triggers=triggers)
    before = dest.read_bytes()
    assert before.count(f'size {2**64-16}\n'.encode()) == 2
    valid = flows[0]
    flows.clear()
    with pytest.raises(ValueError) as err:
        runner._emit_ring_chain([[0, 8], [8, 0]], [[(1, 'Simple')], [(limit + 1, 'LL')]], **kwargs)
    assert all(word in str(err.value) for word in [str(limit + 1), 'LL', str(2**64), str(2**64 - 1)])
    assert not flows and not triggers
    for bad in (-1, 2**64):
        with pytest.raises(ValueError, match=str(bad)):
            runner._write_tm(dest, nodes=16, flows=[valid, replace(valid, size=bad)], triggers=[])
        assert dest.read_bytes() == before


@pytest.mark.parametrize('stripe', [(1 << 63) - 7, 1 << 63])
def test_group_overflow_returns_cli_error_without_writing_or_spawning(tmp_path, monkeypatch, capsys, stripe):
    spec = scenario(16, 'allgather', [stripe, 1], None, nchannels=1).to_runner_spec()
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(spec))
    dest = tmp_path / 'tm.cm'
    dest.write_bytes(b'last successful matrix')
    monkeypatch.setattr(runner, '_run_with_heartbeat', lambda *a, **kw: pytest.fail('must not start NDP'))
    assert runner.main(['--spec', str(path), '--out-dir', str(tmp_path), '--no-build']) == 2
    error = capsys.readouterr().err
    assert 'Traceback' not in error and all(word in error for word in ['Error:', 'LL', str(stripe), str(2**64)])
    assert dest.read_bytes() == b'last successful matrix' and not (tmp_path / 'run.out').exists()


def test_explicit_build_upgrades_existing_pre_gps_binary(tmp_path):
    import os
    import tarfile
    import shlex
    import shutil
    from test_intra_server_egress import scratch_native_tree

    # Start with a matching pre-GPS archive and NDP binary.
    base = 'daf6f0c23539c976971544158722300037bd4bc1'
    make = shutil.which('make')
    if not make or not shutil.which('g++') or not shutil.which('git'):
        pytest.skip('requires native toolchain and git')
    if subprocess.run(['git', '-C', REPO, 'cat-file', '-e', base], capture_output=True).returncode:
        pytest.skip('pre-GPS source revision unavailable')
    dc = tmp_path / 'sim/datacenter'
    dc.mkdir(parents=True)
    archive = subprocess.check_output(['git', '-C', REPO, 'archive', base, 'sim'])
    with tarfile.open(fileobj=io.BytesIO(archive)) as sources:
        for member in sources:
            path = Path(member.name)
            if (member.isfile() and path.parent in (Path('sim'), Path('sim/datacenter'))
                    and (path.suffix in {'.cpp', '.h'} or path.name == 'Makefile')):
                (tmp_path / path).write_bytes(sources.extractfile(member).read())
    subprocess.run([make, '-C', dc.parent, '-j8', 'libhtsim.a'], capture_output=True, check=True)
    subprocess.run([make, '-C', dc, '-j8', 'htsim_ndp'], capture_output=True, check=True)
    scratch_native_tree(tmp_path)
    shutil.copyfile(REPO / 'htsim_runner.py', tmp_path / 'htsim_runner.py')
    shutil.copytree(REPO / 'python/collective_sim_core', tmp_path / 'python/collective_sim_core',
                    ignore=shutil.ignore_patterns('__pycache__'))
    config = scenario(16, 'allgather', 8192).to_runner_spec()
    (tmp_path / 'spec.json').write_text(json.dumps(config))
    record = tmp_path / 'build-targets'
    wrapper = tmp_path / 'make'
    wrapper.write_text('#!/bin/sh\nfor target do :; done\necho "$target" >> ' + shlex.quote(str(record))
                       + '\nexec ' + shlex.quote(make) + ' "$@"\n')
    wrapper.chmod(0o755)
    env = dict(os.environ, PATH=os.pathsep.join((str(tmp_path), os.environ['PATH'])))
    cmd = [sys.executable, 'htsim_runner.py', '--spec', 'spec.json', '--out-dir', 'out',
           '--no-print-args', '--stop-on-finished']
    stale = subprocess.run([*cmd, '--no-build'], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert stale.returncode != 0 and 'unknown token: intra_server_lat_ps' in stale.stderr
    assert not record.exists()
    built = subprocess.run([*cmd, '--build'], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    assert record.read_text().splitlines() == ['libhtsim.a', 'htsim_ndp']
    result = json.loads(built.stdout)
    assert (result['finished_flows'], result['expected_flows'], result['makespan_us']) == (480, 480, 12.6113)


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='requires htsim_ndp')
@pytest.mark.parametrize('kind', ['allgather', 'reducescatter'])
def test_shorthand_placement_preserves_recorded_matrix_and_price(tmp_path, capsys, kind):
    sc = Scenario.from_dict(dict(scenario_profile='h200_rail', cluster=dict(servers=4, gpus_per_server=8),
        parallelism=dict(ep=16, dp=2), collective=dict(kind=kind, domain_dims=['EP'], placement_order=['EP', 'DP'],
        allgather_model='nccl_ring', reducescatter_model='nccl_ring', nchannels=16, tensor_bytes=8192)))
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(sc.to_runner_spec()))
    matrices = []
    for order in ('EP,DP', 'EP'):
        out = tmp_path / order
        assert runner.main(['--spec', str(path), '--out-dir', str(out), '--placement-order', order,
                            '--stop-on-finished', '--no-build']) == 0
        result = json.loads(capsys.readouterr().out)
        assert (result['finished_flows'], result['expected_flows'], result['tm_total_bytes'],
                result['makespan_us']) == (960, 960, 983040, 12.6113)
        matrices.append((out / 'tm.cm').read_bytes())
    assert matrices[0] == matrices[1]
    for order in ('EP,EP', 'EP,X'):
        assert runner.main(['--spec', str(path), '--out-dir', str(tmp_path / 'bad'), '--placement-order', order]) == 2
        assert not (tmp_path / 'bad').exists()


def recorded_matrix(out, size, nchannels):
    spec = runner.CollectiveSpec('allgather', ('EP',), ('EP',), True, allgather_model='nccl_ring', nchannels=nchannels,
                                 ring_tuning_record=scenario(16, 'allgather', 8192).ring_tuning_record)
    assert type(spec.nchannels) is int
    return runner.generate_tm_from_spec(out, spec=spec, nodes=16, servers=2, gpus_per_server=8,
                                        tp=1, dp=1, cp=1, ep=16, tensor_bytes=size, seed=1)


@pytest.mark.parametrize('size', [6291456, 128 << 20])
def test_numpy_channel_width_does_not_change_generated_matrix(tmp_path, size):
    np = pytest.importorskip('numpy')
    reference, count = recorded_matrix(tmp_path / 'python', size, 16)
    for dtype in (np.int8, np.int32):
        matrix, actual = recorded_matrix(tmp_path / dtype.__name__, np.int64(size), dtype(16))
        assert actual == count == 3840 and matrix.read_bytes() == reference.read_bytes()


def test_recorded_size_capacity_is_checked_before_timing_or_output(tmp_path, monkeypatch, capsys):
    dest = tmp_path / 'tm.cm'
    dest.write_bytes(b'last successful matrix')
    impossible = 10**400
    with pytest.raises(ValueError, match='16-channel capacity'):
        recorded_matrix(tmp_path, impossible, 16)
    spec = scenario(16, 'allgather', 8192).to_runner_spec()
    spec['collective']['tensor_bytes'] = impossible
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(spec))
    monkeypatch.setattr(runner, '_run_with_heartbeat', lambda *a, **kw: pytest.fail('must not launch'))
    assert runner.main(['--spec', str(path), '--out-dir', str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert 'Error:' in err and '16-channel capacity' in err and 'Traceback' not in err
    assert dest.read_bytes() == b'last successful matrix'
    size = 16 * ((1 << 63) - 8)
    matrix, count = recorded_matrix(tmp_path, size, 16)
    assert count == 3840 and runner._sum_tm_bytes(matrix) == 2 * 15 * size


@pytest.mark.parametrize('valid', [False, True])
def test_packet_rounding_precedes_any_launch_artifacts(tmp_path, monkeypatch, valid):
    from test_all_to_allv import RAIL_RUN
    last = ((1 << 64) - 1) // 4096 * 4096
    size = last if valid else (1 << 64) - 16
    previous = {name: f'previous {name}'.encode() for name in ('tm.cm', 'run.out', 'run.err', 'idmap.txt')}
    for name, data in previous.items():
        (tmp_path / name).write_bytes(data)
    spec = runner.CollectiveSpec('allgather', ('EP',), ('EP',), True, allgather_model='nccl_ring',
                                 participant_ranks=(0, 8), nchannels=1)
    class AtLaunch(Exception):
        pass

    def launch(*args, **kw):
        assert valid
        assert f'size {last}\n' in (tmp_path / 'tm.cm').read_text()
        raise AtLaunch

    monkeypatch.setattr(runner, '_run_with_heartbeat', launch)
    with pytest.raises(AtLaunch if valid else ValueError) as err:
        runner.run_htsim(tmp_path, collective_spec=spec, nodes=16, servers=2, gpus_per_server=8,
                         tp=1, dp=1, cp=1, ep=16, tensor_bytes=[size // 2, 1], seed=0, **RAIL_RUN)
    if not valid:
        assert all(s in str(err.value) for s in ('packet-rounded', str(last), '4096', str(size)))
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == previous


@pytest.mark.parametrize('write_only,build_status', [(False, 0), (True, 0), (False, 7)],
                         ids=['StringIO', 'no-fileno', 'failed-build'])
def test_explicit_build_supports_redirected_stderr(tmp_path, monkeypatch, write_only, build_status):
    from contextlib import redirect_stderr, redirect_stdout
    sim = tmp_path / 'sim'
    dc = sim / 'datacenter'
    dc.mkdir(parents=True)
    monkeypatch.setattr(runner, 'MAKE_DIR', sim)
    monkeypatch.setattr(runner, 'DATACENTER_DIR', dc)
    monkeypatch.setattr(runner, 'HTSIM_BIN', dc / 'htsim_ndp')
    monkeypatch.setenv('PATH', str(tmp_path) + os.pathsep + os.environ['PATH'])
    record = tmp_path / 'targets'
    monkeypatch.setenv('TARGET_LOG', str(record))
    monkeypatch.setenv('BUILD_STATUS', str(build_status))
    wrapper = tmp_path / 'make'
    wrapper.write_text(r'''#!/bin/sh
set -eu
cd "$2"
for target do :; done
echo "$PWD/$target" >> "$TARGET_LOG"
printf 'scratch make stderr \377\n' >&2
[ "$BUILD_STATUS" = 0 ] || exit "$BUILD_STATUS"
case "$target" in
    libhtsim.a) touch "$target" ;;
    htsim_ndp) cp simulator "$target" ;;
    *) exit 1 ;;
esac
''')
    wrapper.chmod(0o755)
    stub = dc / 'simulator'
    stub.write_text('#!/bin/sh\necho "Flow test flow_id 1 received at 2"\n'
                    'echo "Flow test flow_id 1 finished at 3 total bytes 8192"\n')
    stub.chmod(0o755)
    path = tmp_path / 'spec.json'
    spec = scenario(16, 'p2p', 8192).to_runner_spec()
    spec['collective']['participant_ranks'] = [0, 8]
    path.write_text(json.dumps(spec))
    out, err = io.StringIO(), io.StringIO()
    class Sink:
        write = err.write
        flush = err.flush
    args = ['--spec', str(path), '--out-dir', str(tmp_path / 'out'), '--build', '--stop-on-finished']
    with redirect_stdout(out), redirect_stderr(Sink() if write_only else err):
        if build_status:
            with pytest.raises(subprocess.CalledProcessError) as exc:
                runner.main(args)
            assert exc.value.returncode == build_status
            assert record.read_text().splitlines() == [str(sim / 'libhtsim.a')]
            assert 'scratch make stderr \ufffd' in err.getvalue() and not out.getvalue()
            return
        assert runner.main(args) == 0
    assert record.read_text().splitlines() == [str(sim / 'libhtsim.a'), str(dc / 'htsim_ndp')]
    assert err.getvalue().count('scratch make stderr \ufffd') == 2
    result = json.loads(out.getvalue())
    assert (result['finished_flows'], result['expected_flows'], result['makespan_us']) == (1, 1, 2)


def test_packet_rounding_precedes_cli_build_and_generated_optical_inputs(tmp_path, monkeypatch, capsys):
    # This stripe fits the matrix's uint64, but not the last MSS-rounded packet.
    spec = scenario(16, 'allgather', [(1 << 63) - 8, 1], None, nchannels=1).to_runner_spec()
    spec['collective']['participant_ranks'] = [0, 8]
    spec['network']['mtu'] = 4096
    spec['topology'] = dict(type='rail_ocs', spines=1, servers_per_tor=2,
                            rail_ocs=dict(generate=True, schedule=dict(pairs=[[0, 1]])))
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(spec))
    out = tmp_path / 'out'
    out.mkdir()
    previous = {name: name.encode() for name in ('tm.cm', 'rail_ocs.schedule', 'rail_ocs.topo', 'run.err', 'run.out')}
    for name, data in previous.items():
        (out / name).write_bytes(data)
    monkeypatch.setattr(runner, '_build_htsim_if_needed', lambda *_: pytest.fail('must validate before make'))
    monkeypatch.setattr(runner, '_run_with_heartbeat', lambda *a, **kw: pytest.fail('must not launch'))
    assert runner.main(['--spec', str(path), '--out-dir', str(out), '--build']) == 2
    assert 'packet-rounded limit' in capsys.readouterr().err
    assert {p.name: p.read_bytes() for p in out.iterdir()} == previous


@pytest.mark.parametrize('ranks', [10**40, 10**400], ids=['float32-overflow', 'float64-overflow'])
def test_unrepresentable_protocol_timing_reports_a_value_error(ranks):
    record = scenario(16, 'allgather', 8192).ring_tuning_record
    with pytest.raises(ValueError, match='protocol timing') as err:
        runner.plan_allgather([1], ranks, 1, record)
    assert isinstance(err.value.__cause__, OverflowError)


@pytest.mark.parametrize('record', [
    {'LL': (0, 1), 'Simple': (0, 100)},
    {'LL': (0, -1), 'LL128': (0, 0), 'Simple': (0, 100)},
    {'LL': (-1, 1), 'LL128': (0, 0), 'Simple': (0, 100)},
])
def test_invalid_explicit_scalar_record(tmp_path, capsys, record):
    with pytest.raises(ValueError, match='ring_tuning_record'):
        runner.plan_allgather([8192], 16, 16, record)
    spec = scenario(16, 'allgather', 8192, None).to_runner_spec()
    spec['collective']['ring_tuning_record'] = record
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(spec))
    assert runner.main(['--spec', str(path), '--out-dir', str(tmp_path / 'out'), '--no-build']) == 2
    error = capsys.readouterr().err
    assert 'ring_tuning_record' in error and 'Traceback' not in error and not (tmp_path / 'out').exists()


@pytest.mark.parametrize('pair', ['12', (0,), (0, 1, 2), (0, True), (0, float('inf')), (float('nan'), 1),
                                  (10**400, 1), (0, 0)])
def test_ring_record_requires_numeric_pairs_and_enabled_bandwidth(pair):
    with pytest.raises(ValueError, match='ring_tuning_record'):
        runner.plan_allgather([8192], 16, 16, dict(LL=(0, 0), LL128=pair, Simple=(0, 0)))


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='requires htsim_ndp')
def test_valid_explicit_scalar_record(tmp_path, capsys):
    record = dict(LL=(0, 0), LL128=(0, 0), Simple=(0, 100))
    assert [t.protocol for t in runner.plan_allgather([8192], 16, 16, record)] == ['Simple']
    spec = scenario(16, 'allgather', 8192, None).to_runner_spec()
    spec['collective']['ring_tuning_record'] = record
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(spec))
    assert runner.main(['--spec', str(path), '--out-dir', str(tmp_path / 'out'), '--no-build',
                        '--stop-on-finished']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['finished_flows'] == result['expected_flows'] == 960
    assert result['tm_total_bytes'] == 245760


@pytest.mark.parametrize('args', [([8192.5], 16, 16), (['8192'], 16, 16), ([True], 16, 16), ([0], 16, 16),
                                  ([8192], '16', 16), ([8192], 0, 16), ([8192], True, 16),
                                  ([8192], 16, 16.0), ([8192], 16, True), ([8192], 16, 0)])
def test_direct_ring_planner_requires_positive_exact_integers(args):
    with pytest.raises(ValueError, match='positive integer'):
        runner.plan_allgather(*args, None)


def test_direct_ring_planner_accepts_numpy_integers_and_one_rank():
    np = pytest.importorskip('numpy')
    for n in (1, 16):
        reference = runner.plan_allgather([8192], n, 16, None)
        assert runner.plan_allgather([np.int64(8192)], np.int32(n), np.int8(16), None) == reference
        assert sum(reference[0].stripes) == 8192


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='requires htsim_ndp')
@pytest.mark.parametrize('kind', ['allgather', 'reducescatter'])
def test_numpy_scalar_tuning_record_round_trip_and_price(tmp_path, kind):
    np = pytest.importorskip('numpy')
    from collective_sim_core.schema import copy_ring_tuning_record

    base = scenario(16, kind, 8192, None)
    base = replace(base, runner=replace(base.runner, out_dir=str(tmp_path / 'out'), stop_on_finished=True))
    plain = dict(LL=(0.5, 10), LL128=(0, 0), Simple=(0, 0))
    numpy = dict(LL=(np.float32(0.5), np.int32(10)), LL128=(np.uint64(0), 0), Simple=(0, 0))
    arrays = {k: tuple(np.array(value) for value in pair) for k, pair in numpy.items()}
    results = []
    for record in (plain, numpy, arrays):
        for json_ready, container in [(False, tuple), (True, list)]:
            copy = copy_ring_tuning_record(record, json_ready=json_ready)
            for protocol, pair in copy.items():
                assert type(pair) is container
                assert tuple(map(type, pair)) == tuple(map(type, plain[protocol]))
        sc = replace(base, ring_tuning_record=record)
        sc.validate()
        exported = json.dumps(sc.to_runner_spec(), sort_keys=True)
        plan = runner.plan_allgather([8192], 16, 16, sc.ring_tuning_record)
        assert [task.protocol for task in plan] == ['LL']
        prediction = predict_collective_time(sc, repo_root=REPO)
        assert prediction['predicted_time_ms'] > 0
        results.append((exported, plan, prediction['predicted_time_ms']))
    assert results[0] == results[1] == results[2]


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='requires htsim_ndp')
@pytest.mark.parametrize('kind', ['allgather', 'reducescatter'])
def test_one_server_excluded_scalar_exceeds_network_limit(tmp_path, kind):
    with pytest.raises(ValueError, match='unsigned 64-bit flow size'):
        scenario(8, kind, [2**64], None, nchannels=1)
    results = []
    for size in (2**64 - 1, 2**64):
        sc = scenario(8, kind, size, None, nchannels=1)
        assert sc.collective.exclude_intra_server and sc.intra_server.model == 'legacy_fabric'
        sc = replace(sc, runner=replace(sc.runner, out_dir=str(tmp_path), stop_on_finished=True))
        prediction = predict_collective_time(sc, repo_root=REPO)
        raw = prediction['raw_runner_payload']
        assert raw['finished_flows'] == raw['expected_flows'] == 56
        assert prediction['predicted_time_ms'] > 0
        results.append(((tmp_path / 'tm.cm').read_bytes(), prediction['predicted_time_ms']))
    assert results[0] == results[1]


def test_float32_protocol_tie_and_neighbor(tmp_path, capsys):
    record = dict(LL=(21, 27), LL128=(0, 0), Simple=(53, 102))
    [tie] = runner.plan_allgather([73_440], 16, 16, record)
    assert tie.protocol == 'LL' and len(tie.stripes) == 16
    assert sum(wire_bytes(size, tie.protocol) for size in tie.stripes) == 146_880
    [neighbor] = runner.plan_allgather([73_441], 16, 16, record)
    assert neighbor.protocol == 'Simple'
    if runner.HTSIM_BIN.is_file():
        spec = scenario(16, 'allgather', 73_440, None).to_runner_spec()
        spec['collective']['ring_tuning_record'] = record
        path = tmp_path / 'spec.json'
        path.write_text(json.dumps(spec))
        assert runner.main(['--spec', str(path), '--out-dir', str(tmp_path / 'out'), '--no-build',
                            '--stop-on-finished']) == 0
        result = json.loads(capsys.readouterr().out)
        assert result['expected_flows'] == result['finished_flows'] == 16 * 16 * 15
        assert result['tm_total_bytes'] == 2 * 15 * 146_880


def _anonymous_scalar_ring(kind):
    return dict(cluster=dict(servers=2, gpus_per_server=8), parallelism=dict(ep=16),
                collective=dict(kind=kind, tensor_bytes=8192, domain_dims=['EP'], placement_order=['EP'],
                                nchannels=16, allgather_model='nccl_ring', reducescatter_model='nccl_ring'))


@pytest.mark.skipif(not runner.HTSIM_BIN.is_file(), reason='requires htsim_ndp')
@pytest.mark.parametrize('kind', ['allgather', 'reducescatter'])
def test_explicit_dict_record_matches_object_price(tmp_path, kind):
    record = dict(LL=(0.5, 10), LL128=(0, 0), Simple=(0, 0))
    base = _anonymous_scalar_ring(kind)

    def price(source):
        result = predict_collective_time(source, repo_root=REPO)
        raw = result['raw_runner_payload']
        return (raw['expected_flows'], raw['finished_flows'], raw['tm_total_bytes'], result['predicted_time_ms'])

    def config(name):
        return dict(base, runner=dict(out_dir=str(tmp_path / name), stop_on_finished=True))

    from_dict = price(dict(config('dict'), ring_tuning_record=record))
    from_object = price(replace(Scenario.from_dict(config('object')), ring_tuning_record=record))
    fallback = price(config('fallback'))
    assert from_dict == from_object
    assert from_dict[:3] == (480, 480, 491_520)
    assert fallback[:3] == (3840, 3840, 245_760)
    assert from_dict[3] > 0 and fallback[3] > 0 and fallback[3] != from_dict[3]


def test_dict_record_validation_and_profile_derivation():
    from collective_sim_core.scenario_profiles import ring_allgather_record

    data = _anonymous_scalar_ring('allgather')
    with pytest.raises(ValueError, match='ring_tuning_record requires exactly the protocols'):
        Scenario.from_dict(dict(data, ring_tuning_record={}))
    named = dict(data, scenario_profile='h200_rail')
    record = dict(LL=(0.5, 10), LL128=(0, 0), Simple=(0, 0))
    with pytest.raises(ValueError, match='ring_tuning_record cannot be combined with scenario_profile'):
        Scenario.from_dict(dict(named, ring_tuning_record=record))
    stock = ring_allgather_record('h200_rail', 16, 2, 16)
    assert stock is not None and Scenario.from_dict(named).ring_tuning_record == stock


def test_ring_record_checks_sign_before_float_narrowing():
    np = pytest.importorskip('numpy')
    from collective_sim_core.schema import copy_ring_tuning_record, validate_ring_tuning_record

    record = dict(LL128=(0, 0), Simple=(0, 0))
    for zero in (-0.0, np.float64(-0.0), np.longdouble('-0.0')):
        tuned = dict(record, LL=(zero, 10))
        validate_ring_tuning_record(tuned)
        assert copy_ring_tuning_record(tuned, json_ready=True)['LL'] == [0.0, 10]
    tiny = np.longdouble('-1e-400')
    if tiny < 0:
        for negative in (tiny, np.array(tiny)):
            tuned = dict(record, LL=(negative, 10))
            with pytest.raises(ValueError, match='LL latency must be a finite non-negative number'):
                validate_ring_tuning_record(tuned)
            with pytest.raises(ValueError, match='LL latency must be a finite non-negative number'):
                copy_ring_tuning_record(tuned, json_ready=True)


def test_direct_plan_group_limits_and_singleton_capacity():
    for sizes, channels, error in [([2**64, 1], 16, f'unsigned 64-bit flow size of {2**64 - 1}'),
                                   ([1] * 11, 16, 'one-plan bound'), ([1, 2], 65, r'1\.\.64 channels')]:
        with pytest.raises(ValueError, match=error):
            runner.plan_allgather(sizes, 16, channels, None)
    assert len(runner.plan_allgather([1] * 10, 16, 16, None)) == 10
    [task] = runner.plan_allgather([2**64], 16, 16, None)
    assert sum(task.stripes) == 2**64


@pytest.mark.parametrize('ll,error', [((0, 1e-50), 'positive bandwidth'), ((0, 1e-37), 'below FLT_MAX'),
                                      ((float.fromhex('0x1.fffffep+127'), 1), 'below FLT_MAX')],
                         ids=['disabled-after-rounding', 'infinite-cost', 'flt-max-cost'])
def test_ineligible_protocol_cannot_price_or_write_matrix(tmp_path, monkeypatch, capsys, ll, error):
    record = dict(LL=ll, LL128=(0, 0), Simple=(0, 0))
    with pytest.raises(ValueError, match=error):
        runner.plan_allgather([8192], 16, 16, record)
    path = tmp_path / 'spec.json'
    spec = scenario(16, 'allgather', 8192, None).to_runner_spec()
    spec['collective']['ring_tuning_record'] = record
    path.write_text(json.dumps(spec))
    out = tmp_path / 'out'
    out.mkdir()
    matrix = out / 'tm.cm'
    matrix.write_bytes(b'previous')
    monkeypatch.setattr(runner, '_build_htsim_if_needed', lambda *_: pytest.fail('must not build'))
    monkeypatch.setattr(runner, '_run_with_heartbeat', lambda *a, **kw: pytest.fail('must not launch'))
    assert runner.main(['--spec', str(path), '--out-dir', str(out), '--build']) == 2
    assert error in capsys.readouterr().err and list(out.iterdir()) == [matrix] and matrix.read_bytes() == b'previous'
    [eligible] = runner.plan_allgather([8192], 16, 16, dict(record, Simple=(0, 16)))
    assert eligible.protocol == 'Simple'


def test_large_integer_traffic_rounds_directly_to_binary32():
    # Compiled NCCL expression: 11085784547328 (LL), 11085783498752 (Simple).
    traffic = 144115196665790480
    record = dict(LL=(0, 13.000000953674316), LL128=(0, 0), Simple=(0, 13.000001907348633))
    [task] = runner.plan_allgather([traffic // 16], 16, 16, record)
    assert task.protocol == 'Simple' and sum(task.stripes) == traffic // 16


def test_integer_record_rounding_and_binary32_boundaries():
    np = pytest.importorskip('numpy')
    from collective_sim_core.schema import _to_f32, copy_ring_tuning_record
    low = 1 << 53
    for convert in (int, np.int64, np.uint64, lambda x: np.array(x, dtype=np.uint64)):
        # Midpoint above 2**53, including both nearest-even tie directions and their neighbors.
        for steps, delta, expected in [(0, -1, 0), (0, 0, 0), (0, 1, 1), (1, -1, 1), (1, 0, 2)]:
            high = low + (steps << 30) + (1 << 29) + delta
            assert _to_f32(convert(high)) == low + (expected << 30)
        high = convert(low + (1 << 29) + 1)
        record = dict(LL=(high, 10), LL128=(0, 0), Simple=(low, 10))
        assert type(copy_ring_tuning_record(record, json_ready=True)['LL'][0]) is int
        assert runner.plan_allgather([8192], 16, 16, record)[0].protocol == 'Simple'
    overflow_tie = 2**128 - 2**103
    assert _to_f32(overflow_tie - 1) == float.fromhex('0x1.fffffep+127')
    assert _to_f32(overflow_tie) == float('inf')


@pytest.mark.parametrize('as_array', [False, True], ids=['scalar', '0d'])
def test_extended_bandwidth_survives_export_and_selects_simple(tmp_path, as_array):
    np = pytest.importorskip('numpy')
    from collective_sim_core.schema import copy_ring_tuning_record
    if np.finfo(np.longdouble).nmant <= 52:
        pytest.skip('requires extended precision')
    bandwidth = np.longdouble('16.000000953674316408')
    record = dict(LL=(0, 16), LL128=(0, 0), Simple=(0, np.array(bandwidth) if as_array else bandwidth))
    data = dict(_anonymous_scalar_ring('allgather'), ring_tuning_record=record,
                runner=dict(out_dir=str(tmp_path), stop_on_finished=True))
    sc = Scenario.from_dict(data)
    exported = json.loads(json.dumps(sc.to_runner_spec()))['collective']['ring_tuning_record']
    assert exported['Simple'][1] == 16 + 2**-19
    for candidate in (record, copy_ring_tuning_record(record), exported):
        [task] = runner.plan_allgather([8192], 16, 16, candidate)
        assert task.protocol == 'Simple'
    for kind in (float, np.float16, np.float32, np.float64):
        value = kind(23.3)
        plain = copy_ring_tuning_record(dict(record, LL=(value, 16)))['LL']
        assert plain == (float(value), 16) and tuple(map(type, plain)) == (float, int)
    if runner.HTSIM_BIN.is_file():
        raw = predict_collective_time(sc, repo_root=REPO)['raw_runner_payload']
        assert (raw['finished_flows'], raw['expected_flows'], raw['tm_total_bytes']) == (960, 960, 245760)


@pytest.mark.parametrize('sizes', [b'12', {1, 3}, (i for i in (1, 3))], ids=['bytes', 'set', 'generator'])
def test_direct_plan_requires_ordered_size_container(sizes):
    with pytest.raises(ValueError, match='tensor sizes as a nonempty list or tuple'):
        runner.plan_allgather(sizes, 16, 16, None)


def test_direct_plan_preserves_tuple_size_order():
    np = pytest.importorskip('numpy')
    sizes = (np.uint64(49), np.int32(50))
    assert runner.plan_allgather(sizes, 16, 16, None) == runner.plan_allgather([49, 50], 16, 16, None)

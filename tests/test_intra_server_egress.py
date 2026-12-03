"""Native sender service times, measured in ps; the traffic matrix lists arrivals, not finish times."""
import json
import math
import os
import random
import shutil
import subprocess
import sys
from fractions import Fraction

import pytest

from test_ndp_receive_trigger import FINISHED, RECEIVED, REPO, SIMULATOR, needs_simulator, run

def hop(flow, tx, *, src=0, lat=0, start=0, after=None, done=None):
    activation = f"start {start}" if after is None else f"trigger {after}"
    trigger = "" if done is None else f" recv_done_trigger {done}"
    return (f"{src}->{src+1} id {flow} {activation} size {flow} intra_server_lat_ps {lat} "
            f"intra_server_tx_ps {tx}{trigger}")


def simulate(tmp_path, flows, triggers=()):
    finished, out = run(tmp_path, ["Nodes 16", f"Connections {len(flows)}", f"Triggers {len(triggers)}",
                                   *flows, *triggers])
    return {i: round(us * 1e6) for i, us in finished.items()}, out


@needs_simulator
def test_independent_senders_disjoint_transfers_and_propagation(tmp_path):
    flows = [hop(1, 10, lat=40), hop(2, 10, src=2, lat=40), hop(3, 7, start=12, lat=1),
             hop(4, 0, start=3, lat=5), "0->1 id 5 start 0 size 5 intra_server_ps 50"]
    end, out = simulate(tmp_path, flows)
    assert end == {1: 50, 2: 50, 3: 20, 4: 8, 5: 50}
    assert {int(m[1]): round(float(m[2]) * 1e6) for m in RECEIVED.finditer(out)} == end
    assert all(f"total bytes {i}\n" in out for i in end)


@pytest.mark.parametrize('tx', [0, 7])
@needs_simulator
def test_simultaneous_finishes_use_flow_id_order(tmp_path, tx):
    end, out = simulate(tmp_path, [hop(i, tx, lat=2) for i in [8, 1, 4]])
    assert end == {i: 2 + 3 * tx for i in (1, 4, 8)}
    assert [int(m[1]) for m in FINISHED.finditer(out)] == [1, 4, 8]


@needs_simulator
def test_zero_work_arriving_at_a_finish_joins_the_same_time_tie(tmp_path):
    end, out = simulate(tmp_path, [hop(8, 7), hop(1, 0, start=7)])
    assert end == {1: 7, 8: 7}
    assert [int(m[1]) for m in FINISHED.finditer(out)] == [1, 8]


@pytest.mark.parametrize('waves, expected', [(1, {1: 24, 2: 27}), (3, {1: 20, 2: 11, 3: 22, 4: 29})])
@needs_simulator
def test_dependency_spacing_changes_service_for_equal_total_bytes(tmp_path, waves, expected):
    # The main copy has 12 ps of work. Its competitor either submits all 12 at
    # once or waits for delivery (including 3 ps of propagation) between 4-ps copies.
    flows = [hop(1, 12)] + [hop(2+i, 12//waves, lat=3, after=i or None,
                                done=i+1 if i+1 < waves else None) for i in range(waves)]
    end, _ = simulate(tmp_path, flows, [f"trigger id {i} oneshot" for i in range(1, waves)])
    assert end == expected


@needs_simulator
def test_network_arrival_only_contends_after_last_byte_received(tmp_path):
    end, out = simulate(tmp_path, ["8->0 id 1 start 0 size 9216 recv_done_trigger 1",
                                   hop(2, 100_000_000), hop(3, 5_000_000, lat=2_000_000, after=1)],
                        ["trigger id 1 oneshot"])
    nic_us = float(next(m[2] for m in RECEIVED.finditer(out) if m[1] == '1'))
    assert 0 < nic_us < 95
    assert end[2] == 105_000_000
    assert end[3] / 1e6 == pytest.approx(nic_us + 2*5 + 2, abs=.0001)


def gps_oracle(arrivals):
    """Continuous-time reference: solve for the next arrival or first exhausted flow."""
    future = iter(sorted(arrivals))
    arrival = next(future, None)
    active, finishes, now = {}, {}, Fraction(0)
    while arrival or active:
        finish = now + len(active) * min(active.values()) if active else None
        t = finish if arrival is None else arrival[0] if finish is None else min(arrival[0], finish)
        count = len(active)
        for i in list(active):
            active[i] -= (t - now) / count
            if not active[i]:
                finishes[i] = math.ceil(t)
                del active[i]
        now = Fraction(t)
        while arrival and arrival[0] == t:
            _, i, tx = arrival
            active[i] = Fraction(tx)
            arrival = next(future, None)
    return finishes


@needs_simulator
def test_fractional_service_is_conserved_across_arrivals_and_departures(tmp_path):
    rng = random.Random(26)
    arrivals = [(0, 1, 600), (0, 2, 500)] + [(i * 3, i+2, rng.randrange(1, 20)) for i in range(1, 110)]
    end, _ = simulate(tmp_path, [hop(i, tx, start=t) for t, i, tx in reversed(arrivals)])
    assert end == gps_oracle(arrivals)
    assert max(end.values()) == sum(tx for _, _, tx in arrivals)


@needs_simulator
def test_uint64_horizon_does_not_wrap_or_hide_a_short_competitor(tmp_path):
    limit = 2**64 - 1
    end, _ = simulate(tmp_path, [hop(1, limit), hop(2, limit-1), hop(3, 1, start=1),
                                 hop(4, 1, src=2, start=4, lat=limit-1)])
    assert end == {3: 4}


@pytest.mark.parametrize('fields', [
    'intra_server_tx_ps 1', 'intra_server_lat_ps 0', 'intra_server_tx_ps',
    'intra_server_lat_ps -2 intra_server_tx_ps 1', 'intra_server_lat_ps 0 intra_server_tx_ps -1',
    'intra_server_lat_ps 2x intra_server_tx_ps 1', 'intra_server_lat_ps 0 intra_server_tx_ps 1x',
    f'intra_server_lat_ps 0 intra_server_tx_ps {2**64}', f'intra_server_lat_ps {2**64} intra_server_tx_ps 0',
    f'intra_server_lat_ps 1 intra_server_tx_ps {2**64-1}',
    'intra_server_ps 3 intra_server_lat_ps 1 intra_server_tx_ps 2',
    'intra_server_lat_ps 1 intra_server_tx_ps 2 intra_server_ps 3',
    'intra_server_lat_ps 1 intra_server_tx_ps 2 intra_server_tx_ps 0',
])
@needs_simulator
def test_native_parser_rejects_invalid_gps_before_simulation(tmp_path, fields):
    with pytest.raises(subprocess.CalledProcessError) as exc:
        simulate(tmp_path, [f"0->1 id 1 start 0 size 1 {fields}"])
    assert 'line 4' in exc.value.stderr and 'Starting simulation' not in exc.value.stdout


@needs_simulator
def test_native_idmap_follows_output_file(tmp_path):
    out = tmp_path / 'native logs'
    out.mkdir()
    finished, _ = run(tmp_path, ['Nodes 16', 'Connections 1', '0->8 id 1 start 0 size 1024'],
                      options=['-o', 'native logs/logout.dat'])
    assert set(finished) == {1}
    assert (out / 'logout.dat').is_file() and (out / 'idmap.txt').stat().st_size > 0
    assert not (tmp_path / 'idmap.txt').exists()


_ONE_FLOW = ['Nodes 16', 'Connections 1', '0->8 id 1 start 0 size 1024']


def _native_with_files(cwd, fabric_args, matrix, log, *, simulator=SIMULATOR, nodes=16, **streams):
    node_args = [] if nodes is None else ['-nodes', str(nodes)]
    return subprocess.run([simulator, *fabric_args, *node_args, '-tm', matrix, '-o', log,
                           '-strat', 'ecmp', '-paths', '1', '-end', '100'],
                          cwd=cwd, text=True, **({'stdout': subprocess.PIPE, 'stderr': subprocess.PIPE} | streams))


@pytest.mark.parametrize('alias', [False, True], ids=['direct', 'symlink'])
@needs_simulator
def test_native_idmap_collision_preserves_traffic_matrix(tmp_path, alias):
    out = tmp_path / 'out'
    out.mkdir()
    idmap = out / 'idmap.txt'
    original = ('\n'.join(_ONE_FLOW) + '\n').encode()
    idmap.write_bytes(original)
    matrix = idmap
    if alias:
        matrix = tmp_path / 'alias.cm'
        matrix.symlink_to(idmap)
    result = _native_with_files(tmp_path, ['-rail', '2', '1', '8', '2'], matrix, out / 'run')
    assert result.returncode == 1, result.stderr
    assert str(idmap) in result.stderr and '-tm' in result.stderr and str(matrix) in result.stderr
    assert idmap.read_bytes() == original
    assert not (out / 'run').exists() and not (out / 'run.out').exists()


@pytest.mark.parametrize('filename', ['idmap.txt', 'run'])
@needs_simulator
def test_native_output_collision_preserves_rail_ocs_schedule(tmp_path, filename):
    out = tmp_path / 'out'
    out.mkdir()
    schedule = out / filename
    original = b'slot 0\nplane 0 0-1 2-3 4-5 6-7\n'
    schedule.write_bytes(original)
    fabric = tmp_path / 'fabric.topo'
    fabric.write_text(f'Type RailOCS\nServers 2\nPlanes 1\nLinkSpeedGbps 400\nSlotUs 5\nScheduleFile {schedule}\n')
    matrix = tmp_path / 'tm.cm'
    matrix.write_text('\n'.join(_ONE_FLOW) + '\n')
    result = _native_with_files(tmp_path, ['-ocs_topo', fabric], matrix, out / 'run')
    assert result.returncode == 1, result.stderr
    assert str(schedule) in result.stderr and 'RailOCS ScheduleFile' in result.stderr
    assert schedule.read_bytes() == original


@pytest.mark.skipif(os.name != 'posix', reason='backslash is a literal POSIX filename character')
@pytest.mark.parametrize('nested', [True, False], ids=['directory', 'basename'])
@needs_simulator
def test_native_idmap_with_literal_backslash(tmp_path, nested):
    sentinel = tmp_path / 'idmap.txt'
    original = b'existing caller map\n'
    sentinel.write_bytes(original)
    directory = tmp_path / ('logs' if nested else 'subdir')
    directory.mkdir()
    name = r'exp\rank.dat'
    finished, _ = run(tmp_path if nested else directory, _ONE_FLOW,
                      options=['-o', 'logs/' + name if nested else name])
    assert set(finished) == {1}
    assert (directory / name).is_file() and (directory / 'idmap.txt').stat().st_size > 0
    assert not (directory / r'exp\idmap.txt').exists()
    assert sentinel.read_bytes() == original


@pytest.mark.parametrize('reverse_start', [False, True])
@needs_simulator
def test_delivery_split_preserves_trigger_order_and_network_makespan(tmp_path, reverse_start):
    # Sender 2 releases flow 1 precisely as flow 8 finishes on sender 0.
    # Their network dependents transcribe the tie order into a measurable price.
    start2, start8 = (1, 0) if reverse_start else (0, 1)
    for latency, work in [(7-start2, 0), (0, 7-start2)]:
        matrix = tmp_path / 'tm.cm'
        matrix.write_text('\n'.join([
            'Nodes 16', 'Connections 6', 'Triggers 4',
            f'2->3 id 2 start {start2} size 1 intra_server_lat_ps {latency} intra_server_tx_ps {work} recv_done_trigger 1',
            hop(8, 7-start8, start=start8, done=2), hop(1, 0, after=1, done=3),
            '0->8 id 9 trigger 2 size 1024 recv_done_trigger 4', '0->9 id 3 trigger 3 size 72000',
            '4->5 id 10 trigger 4 size 1 intra_server_lat_ps 20000000 intra_server_tx_ps 0',
            *(f'trigger id {i} oneshot' for i in [4, 1, 2, 3]), '']))
        result = _native_with_files(tmp_path, ['-rail', '2', '1', '8', '2'], matrix, 'run')
        assert result.returncode == 0, result.stderr
        finishes = FINISHED.findall(result.stdout)
        assert finishes[:3] == [(i, '7e-06') for i in ['2', '1', '8']]
        arrivals = dict(RECEIVED.findall(result.stdout))
        assert len(arrivals) == len(finishes) == 6 and max(map(float, arrivals.values())) == 24.9005


@needs_simulator
def test_same_time_delivery_keeps_causality_and_sorts_arrivals_with_new_finishes(tmp_path):
    # 20 releases 1, but cannot jump ahead of an already eligible arrival 8.
    for delay, tx in [(0, 7), (7, 0)]:
        end, out = simulate(tmp_path, [hop(20, tx, src=2, lat=delay, done=1), hop(8, 0, lat=7),
                                       hop(1, 0, after=1)], ['trigger id 1 oneshot'])
        assert end == {8: 7, 20: 7, 1: 7}
        assert [m[1] for m in FINISHED.finditer(out)] == ['8', '20', '1']
    end, out = simulate(tmp_path, [hop(8, 7, done=1), hop(1, 0, after=1)], ['trigger id 1 oneshot'])
    assert end == {8: 7, 1: 7} and [m[1] for m in FINISHED.finditer(out)] == ['8', '1']


@pytest.mark.skipif(os.name != 'posix', reason='requires POSIX stdin inode identity')
@needs_simulator
def test_native_redirected_matrix_preserved_and_piped_matrix_accepted(tmp_path):
    out = tmp_path / 'logs'
    out.mkdir()
    idmap = out / 'idmap.txt'
    matrix = '\n'.join(_ONE_FLOW) + '\n'
    idmap.write_text(matrix)
    alias = tmp_path / 'alias.cm'
    os.link(idmap, alias)
    cmd = [SIMULATOR, '-rail', '2', '1', '8', '2', '-nodes', '16', '-o', 'logs/run',
           '-strat', 'ecmp', '-paths', '1', '-end', '100']
    for path in (idmap, alias):
        with path.open() as stdin:
            proc = subprocess.run(cmd, stdin=stdin, cwd=tmp_path, capture_output=True, text=True)
        assert proc.returncode == 1 and 'stdin' in proc.stderr and 'logs/idmap.txt' in proc.stderr
        assert path.read_text() == matrix and list(out.iterdir()) == [idmap]
    pipe = subprocess.run(cmd, input=matrix, cwd=tmp_path, capture_output=True, text=True)
    assert pipe.returncode == 0 and len(FINISHED.findall(pipe.stdout)) == 1


@needs_simulator
def test_native_idmap_directory_and_unrelated_regular_file(tmp_path):
    matrix = tmp_path / 'one.cm'
    matrix.write_text('\n'.join(_ONE_FLOW) + '\n')
    out = tmp_path / 'logs'
    out.mkdir()
    idmap = out / 'idmap.txt'
    idmap.mkdir()
    proc = _native_with_files(tmp_path, ['-rail', '2', '1', '8', '2'], matrix, 'logs/run')
    assert proc.returncode == 1 and 'logs/idmap.txt' in proc.stderr and not (out / 'run').exists()
    idmap.rmdir()
    idmap.write_text('previous map\n')
    proc = _native_with_files(tmp_path, ['-rail', '2', '1', '8', '2'], matrix, 'logs/run')
    assert proc.returncode == 0 and len(FINISHED.findall(proc.stdout)) == 1
    assert 'previous map' not in idmap.read_text() and (out / 'run').stat().st_size > 0


@pytest.mark.skipif(not os.path.exists('/dev/full'), reason='requires a destination that fails on flush')
@needs_simulator
def test_native_idmap_write_failure_is_reported(tmp_path):
    (tmp_path / 'idmap.txt').symlink_to('/dev/full')
    matrix = tmp_path / 'one.cm'
    matrix.write_text('\n'.join(_ONE_FLOW) + '\n')
    result = _native_with_files(tmp_path, ['-rail', '2', '1', '8', '2'], matrix, 'run')
    assert result.returncode == 1 and 'failed to write idmap file idmap.txt' in result.stderr
    assert 'Starting simulation' not in result.stdout


@needs_simulator
def test_native_log_map_and_reachability_dump_have_distinct_destinations(tmp_path):
    from test_rail_selection import one_transfer_on_a_fabric_file, STATES_EIGHT

    _, fabric = one_transfer_on_a_fabric_file(tmp_path, 'rail_ocs3', STATES_EIGHT, 8, 'sender_gpu')
    out = tmp_path / 'out'
    out.mkdir()
    matrix = tmp_path / 'one.cm'
    matrix.write_text('\n'.join(_ONE_FLOW) + '\n')
    def launch(log, reach):
        return _native_with_files(tmp_path, ['-ocs3_topo', fabric, '-ocs3_dump_reach', reach], matrix, log)

    for log, reach, labels in [('out/run', 'out/./idmap.txt', ('idmap', '-ocs3_dump_reach')),
                               ('out/idmap.txt', 'out/reach.txt', ('idmap', '-o'))]:
        result = launch(log, reach)
        assert result.returncode == 1 and all(label in result.stderr for label in labels)
        assert not list(out.iterdir())
    idmap = out / 'idmap.txt'
    idmap.write_text('unrelated map')
    alias = tmp_path / 'reach.alias'
    os.link(idmap, alias)
    result = launch('out/run', alias)
    assert result.returncode == 1 and str(alias) in result.stderr and 'out/idmap.txt' in result.stderr
    assert alias.read_text() == 'unrelated map' and list(out.iterdir()) == [idmap]
    # A reachability output must also respect the matrix and parsed schedule inputs.
    for path, label in [(matrix, '-tm'), (tmp_path / 'core.schedule', 'CoreOcsScheduleFile')]:
        before = path.read_bytes()
        result = launch('out/run', path)
        assert result.returncode == 1 and label in result.stderr and '-ocs3_dump_reach' in result.stderr
        assert path.read_bytes() == before and list(out.iterdir()) == [idmap]
    result = launch('out/run', 'out/reach.txt')
    assert result.returncode == 0, result.stderr
    assert (out / 'reach.txt').read_text().startswith('RailOCS3 reachability dump')
    assert idmap.read_text().splitlines()[0].split()[0].isdigit() and (out / 'run').stat().st_size > 0


def scratch_native_tree(tmp_path):
    """Copy candidate sources; on upgrade, only changed sources need a new mtime."""
    import filecmp
    for src in (SIMULATOR.parent.parent, SIMULATOR.parent):
        dst = tmp_path / src.relative_to(SIMULATOR.parents[2])
        dst.mkdir(parents=True, exist_ok=True)
        for path in src.iterdir():
            if path.is_file() and (path.suffix in {'.h', '.cpp'} or path.name == 'Makefile'):
                target = dst / path.name
                if not target.exists() or not filecmp.cmp(path, target, shallow=False):
                    shutil.copyfile(path, target)
    return tmp_path / 'sim/datacenter'


@pytest.fixture(scope='module')
def paths_simulator(tmp_path_factory):
    if not shutil.which('g++') or not shutil.which('make'):
        pytest.skip('native toolchain required')
    dc = scratch_native_tree(tmp_path_factory.mktemp('paths-build'))
    subprocess.run(['make', '-C', dc.parent, '-j8', 'libhtsim.a'], check=True, capture_output=True)
    subprocess.run(['make', '-C', dc, '-j8', 'CC=g++ -DPRINT_PATHS=1', 'htsim_ndp'], check=True, capture_output=True)
    return dc / 'htsim_ndp'


def test_only_ndp_accepts_gps_matrix_and_transport_prices_stay_unchanged(tmp_path, paths_simulator):
    dc = paths_simulator.parent
    subprocess.run(['make', '-C', dc, '-j8', 'htsim_roce', 'htsim_eqds'], check=True, capture_output=True)
    matrix = tmp_path / 'one.cm'
    line = 'Nodes 16\nConnections 1\n0->1 id 1 start 0 size 1024'
    args = ['-nodes', '16', '-tm', matrix, '-o', 'run', '-strat', 'ecmp_host', '-paths', '1', '-end', '300']
    for kind, price in [('roce', '5.46048'), ('eqds', '4.18432')]:
        cmd = [dc / f'htsim_{kind}', *args]
        matrix.write_text(line + '\n')
        proc = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, check=True)
        assert f'finished at {price} ' in proc.stdout
        for first, second in [('lat', 'tx'), ('tx', 'lat')]:
            matrix.write_text(f'{line} intra_server_{first}_ps 100000000 intra_server_{second}_ps 100000000\n')
            proc = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
            assert proc.returncode == 1 and f'unsupported token intra_server_{first}_ps at line 3' in proc.stderr
            assert 'finished at' not in proc.stdout
    ndp = subprocess.run([dc / 'htsim_ndp', '-rail', '2', '1', '8', '2', *args], cwd=tmp_path, capture_output=True,
                         text=True, check=True)
    assert FINISHED.findall(ndp.stdout) == [('1', '200')]


@needs_simulator
@pytest.mark.parametrize('edge, expected', [('send_start_trigger', {2: 1, 1: 2}), ('send_done_trigger', {1: 2, 2: 3})])
def test_local_trigger_fires_at_the_declared_edge(tmp_path, edge, expected):
    end, out = simulate(tmp_path, [hop(1, 1_000_000, lat=1_000_000) + f' {edge} 1',
                                   hop(2, 1_000_000, src=2, after=1)], ['trigger id 1 oneshot'])
    assert end == {flow: us * 1_000_000 for flow, us in expected.items()}
    assert out.count('Trigger 1 fired') == 1


@needs_simulator
def test_start_trigger_releases_zero_work_before_next_eligible_delivery(tmp_path):
    _, out = simulate(tmp_path, [hop(1, 0, after=1), hop(3, 0), hop(9, 0) + ' send_start_trigger 1'],
                      ['trigger id 1 oneshot'])
    assert [m[1] for m in FINISHED.finditer(out)] == ['1', '3', '9']


@needs_simulator
def test_fixed_duration_flow_rejects_unsupported_start_trigger(tmp_path):
    with pytest.raises(subprocess.CalledProcessError) as err:
        simulate(tmp_path, ['0->1 id 1 start 0 size 1 intra_server_ps 500 send_start_trigger 1',
                            hop(2, 1, after=1)], ['trigger id 1 oneshot'])
    assert 'send_start_trigger' in err.value.stderr and 'intra_server_ps' in err.value.stderr


@needs_simulator
@pytest.mark.parametrize('later, earlier', [(16777217, 16777216), (17, 16), ('1.7e1', '16.5')])
def test_adjacent_starts_arrive_in_time_order(tmp_path, later, earlier):
    _, out = simulate(tmp_path, [hop(1, 0, start=later), hop(2, 0, src=2, start=earlier)])
    assert [m[1] for m in FINISHED.finditer(out)] == ['2', '1']


@needs_simulator
@pytest.mark.parametrize('start', [2**64-1, 2**64])
def test_reserved_and_overflowing_start_times_reject(tmp_path, start):
    with pytest.raises(subprocess.CalledProcessError) as err:
        simulate(tmp_path, [hop(1, 0, start=start)])
    assert 'Invalid integer start time' in err.value.stderr


@needs_simulator
def test_missing_native_schedule_cannot_be_created_by_opening_log(tmp_path):
    from test_rail_selection import STATES_EIGHT, one_transfer_on_a_fabric_file
    _, fabric = one_transfer_on_a_fabric_file(tmp_path, 'rail_ocs', STATES_EIGHT, 8, 'sender_gpu')
    out = tmp_path / 'out'
    out.mkdir()
    matrix = tmp_path / 'one.cm'
    matrix.write_text('Nodes 16\nConnections 1\n3->11 id 1 start 0 size 1024\n')
    config = fabric.read_bytes()
    fabric.write_bytes(config + b'ScheduleFile out/run\n')
    result = _native_with_files(tmp_path, ['-ocs_topo', fabric], matrix, 'out/run')
    assert result.returncode == 1 and 'RailOCS ScheduleFile' in result.stderr
    assert not list(out.iterdir())
    fabric.write_bytes(config)
    result = _native_with_files(tmp_path, ['-ocs_topo', fabric], matrix, 'out/run')
    assert result.returncode == 0 and FINISHED.findall(result.stdout) == [('1', '4.36512')]


@needs_simulator
@pytest.mark.parametrize('reach', [False, True], ids=['idmap-to-log', 'reach-to-idmap'])
def test_dangling_native_output_symlinks_reject_before_target_is_created(tmp_path, reach):
    from test_rail_selection import STATES_EIGHT, one_transfer_on_a_fabric_file
    out = tmp_path / 'logs'
    out.mkdir()
    matrix = tmp_path / 'one.cm'
    matrix.write_text('\n'.join(_ONE_FLOW) + '\n')
    link = out / ('reach' if reach else 'idmap.txt')
    link.symlink_to('idmap.txt' if reach else 'run')
    if reach:
        _, fabric = one_transfer_on_a_fabric_file(tmp_path, 'rail_ocs3', STATES_EIGHT, 8, 'sender_gpu')
        args = ['-ocs3_topo', fabric, '-ocs3_dump_reach', 'logs/reach']
    else:
        args = ['-rail', '2', '1', '8', '2']
    result = _native_with_files(tmp_path, args, matrix, 'logs/run')
    assert result.returncode == 1 and 'share a destination' in result.stderr
    assert list(out.iterdir()) == [link] and link.is_symlink() and not link.exists()


@needs_simulator
def test_plain_rail_ignores_inactive_reach_output(tmp_path):
    matrix = tmp_path / 'one.cm'
    matrix.write_text('\n'.join(_ONE_FLOW) + '\n')
    (tmp_path / 'logs').mkdir()
    args = ['-rail', '2', '1', '8', '2', '-ocs3_dump_reach', 'logs/idmap.txt']
    result = _native_with_files(tmp_path, args, matrix, 'logs/run')
    assert result.returncode == 0 and len(FINISHED.findall(result.stdout)) == 1
    assert (tmp_path / 'logs/idmap.txt').read_text().startswith('1 ')


@needs_simulator
@pytest.mark.parametrize('ending', ['\n', '\r\n'], ids=['lf', 'crlf'])
@pytest.mark.parametrize('starts, expected', [
    (('16777217', '16777216'), ['2', '1']), (('1e6', '100.5'), ['2', '1']),
    (('18446744073709551615',), []), (('17oops',), []), (('1.8446744073709552e19',), []),
    (('nan',), []), (('-0.5',), []), (('\t17',), []), (('1e999',), []),
])
def test_last_start_token(tmp_path, ending, starts, expected):
    lines = ['Nodes 16', f'Connections {len(starts)}']
    for i, start in enumerate(starts, 1):
        lines.append(f'0->1 id {i} size 1 intra_server_lat_ps 0 intra_server_tx_ps 0 start {start}')
    matrix = tmp_path / 'tm.cm'
    matrix.write_bytes((ending.join(lines) + ending).encode())
    proc = _native_with_files(tmp_path, ['-rail', '2', '1', '8', '2'], matrix, 'run')
    assert proc.returncode == (0 if expected else 1), proc.stderr
    assert [m[1] for m in FINISHED.finditer(proc.stdout)] == expected
    if not expected:
        assert 'start time at line 3' in proc.stderr


@needs_simulator
@pytest.mark.parametrize('triggered', [False, True], ids=['absolute', 'triggered'])
@pytest.mark.parametrize('finish', [2**64, 99_999_998], ids=['overflow', 'within-100us'])
def test_fixed_delay_horizon_preserves_dependencies(tmp_path, triggered, finish):
    start = 16_777_217
    activation = 'trigger 2' if triggered else f'start {start}'
    flows = [f'0->1 id 1 {activation} size 1 intra_server_ps {finish-start} recv_done_trigger 1',
             '0->1 id 2 trigger 1 size 1 intra_server_ps 1']
    triggers = ['trigger id 1 oneshot']
    if triggered:
        flows.append(f'0->1 id 3 start 0 size 1 intra_server_ps {start} recv_done_trigger 2')
        triggers.append('trigger id 2 oneshot')
    _, out = run(tmp_path, ['Nodes 16', f'Connections {len(flows)}', f'Triggers {len(triggers)}',
                            *flows, *triggers], end_us=100)
    expected = ['3'] if triggered else []
    if finish < 2**64:
        expected += ['1', '2']
    assert [m[1] for m in FINISHED.finditer(out)] == expected
    assert out.count('Trigger 1 fired') == int(finish < 2**64)


@needs_simulator
def test_rail3_ignores_shadowed_ocs3_paths(tmp_path):
    from test_rail_selection import STATES_EIGHT, one_transfer_on_a_fabric_file
    _, fabric = one_transfer_on_a_fabric_file(tmp_path, 'rail3', STATES_EIGHT, 8, 'sender_gpu')
    matrix = tmp_path / 'tm.cm'
    matrix.write_text('Nodes 16\nConnections 1\n3->12 id 1 start 0 size 1024\n')
    (tmp_path / 'out').mkdir()
    for extra in ([], ['-ocs3_topo', 'unused.topo', '-ocs3_dump_reach', 'out/idmap.txt'],
                  ['-ocs3_topo', 'out/run', '-topo', 'out/idmap.txt']):
        proc = _native_with_files(tmp_path, ['-rail3_topo', fabric, *extra], matrix, 'out/run')
        assert proc.returncode == 0, proc.stderr
        assert FINISHED.findall(proc.stdout) == [('1', '16.3814')]


@pytest.mark.parametrize('print_paths', [pytest.param(False, marks=needs_simulator, id='stock'),
                                        pytest.param(True, id='print-paths')])
def test_runner_reserves_paths_before_writes(tmp_path, request, print_paths):
    root = REPO
    if print_paths:
        root = request.getfixturevalue('paths_simulator').parents[2]
        shutil.copyfile(REPO / 'htsim_runner.py', root / 'htsim_runner.py')
        shutil.copytree(REPO / 'python', root / 'python', ignore=shutil.ignore_patterns('__pycache__'))
    spec = tmp_path / 'spec.json'
    original = json.dumps({
        'job': {'nodes': 16, 'servers': 2, 'gpus_per_server': 8},
        'parallel': {'ep': 16, 'dp': 1, 'tp': 1, 'cp': 1},
        'topology': {'type': 'rail', 'spines': 8, 'servers_per_tor': 2},
        'collective': {'type': 'p2p', 'tensor_bytes': 8192, 'domain_dims': ['EP'],
                       'placement_order': ['EP'], 'src_index': 0, 'dst_index': 8},
        'sim': {'end_us': 100},
    }).encode('ascii')
    spec.write_bytes(original)
    out = tmp_path / 'out'
    out.mkdir()
    sidecar = out / 'run.paths'
    os.link(spec, sidecar)
    before = {name: f'previous {name}'.encode() for name in ('idmap.txt', 'run', 'run.out', 'run.err', 'tm.cm')}
    for name, content in before.items():
        (out / name).write_bytes(content)
    cmd = [sys.executable, '-B', root / 'htsim_runner.py', '--spec', spec, '--out-dir', out, '--no-build']
    proc = subprocess.run(cmd, cwd=tmp_path, capture_output=True)
    assert proc.returncode == 2 and b'run.paths would overwrite active spec input' in proc.stderr, proc.stderr
    assert spec.read_bytes() == original and spec.samefile(sidecar)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before | {'run.paths': original}
    sidecar.unlink()
    proc = subprocess.run(cmd, cwd=tmp_path, capture_output=True, check=True)
    payload = json.loads(proc.stdout)
    assert payload['expected_flows'] == payload['finished_flows'] == 1 and spec.read_bytes() == original
    if print_paths:
        assert sidecar.is_file()


def test_print_paths_output_preserves_matrix(tmp_path, paths_simulator):
    original = ('\n'.join(_ONE_FLOW) + '\n').encode()
    sidecar = tmp_path / 'run.paths'
    sidecar.write_bytes(original)
    rail = ['-rail', '2', '1', '8', '2']
    proc = _native_with_files(tmp_path, rail, sidecar, 'run', simulator=paths_simulator)
    assert proc.returncode == 1 and 'paths' in proc.stderr and '-tm' in proc.stderr
    assert list(tmp_path.iterdir()) == [sidecar] and sidecar.read_bytes() == original
    matrix = sidecar.rename(tmp_path / 'tm.cm')
    proc = _native_with_files(tmp_path, rail, matrix, 'run', simulator=paths_simulator)
    assert proc.returncode == 0 and len(FINISHED.findall(proc.stdout)) == 1, proc.stderr
    assert sidecar.is_file() and matrix.read_bytes() == original


@needs_simulator
@pytest.mark.skipif(os.name != 'posix', reason='requires POSIX fd identities')
@pytest.mark.parametrize('stream,destination', [('stdout', 'idmap.txt'), ('stderr', 'run')])
def test_redirected_native_output_alias(tmp_path, stream, destination):
    matrix = tmp_path / 'tm.cm'
    matrix.write_text('\n'.join(_ONE_FLOW) + '\n')
    log = tmp_path / 'run'
    log.write_bytes(b'previous log\n')
    path = tmp_path / destination
    path.touch()
    alias = tmp_path / 'redirect'
    os.link(path, alias)
    with alias.open('a') as redirect:
        proc = _native_with_files(tmp_path, ['-rail', '2', '8', '8', '2'], matrix, log, **{stream: redirect})
    diagnostic = proc.stderr if stream == 'stdout' else alias.read_text()
    assert proc.returncode == 1 and 'Error:' in diagnostic and stream in diagnostic and destination in diagnostic
    assert log.read_bytes().startswith(b'previous log\n')  # Logfile did not truncate -o.
    assert 'finished at' not in (proc.stdout or alias.read_text())


@needs_simulator
@pytest.mark.parametrize('endpoints', ['16->17', '0->16', '0x->1', '0->1x', '->1', '0->', '-1->0',
                                       '0->+1', '0->2147483648', '18446744073709551616->0'])
def test_matrix_requires_two_decimal_endpoints_inside_nodes(tmp_path, endpoints):
    # Include an ordinary network row as well as the local-copy path that bypasses route lookup.
    for timing in ('', ' intra_server_tx_ps 3 intra_server_lat_ps 4'):
        with pytest.raises(subprocess.CalledProcessError) as exc:
            simulate(tmp_path, [f'{endpoints} id 1 start 0 size 1000{timing}'])
        assert exc.value.returncode == 1 and 'Error: invalid flow endpoint' in exc.value.stderr
        assert not FINISHED.search(exc.value.stdout) and not (tmp_path / 'idmap.txt').exists()


@needs_simulator
@pytest.mark.parametrize('nodes,matrix_nodes,src', [
    pytest.param(16, 16, 14, id='nonexistent-endpoints'), pytest.param(432, 4, 2, id='explicit-default-mismatch'),
    pytest.param(4, 4, 2, id='matching'), pytest.param(None, 4, 2, id='inferred'),
    *[(value, 4, 2) for value in ('4294967300', '4.5', '4x', '0', ' 4', '4 ', '+4', '-4', '')],
    pytest.param('missing', 4, 2, id='missing-value'),
])
def test_loaded_fattree_bounds_local_rows(tmp_path, nodes, matrix_nodes, src):
    topo = SIMULATOR.parent / 'topologies/mixnet_eps_leaf_spine_4n_td2_tu1_200g.topo'
    matrix = tmp_path / 'one.cm'
    matrix.write_text(f'Nodes {matrix_nodes}\nConnections 1\n{src}->{src+1} id 1 start 0 size 1000 '
                      'intra_server_tx_ps 3 intra_server_lat_ps 4\n')
    if nodes == 'missing':
        proc = subprocess.run([SIMULATOR, '-topo', topo, '-tm', matrix, '-nodes'], cwd=tmp_path,
                              capture_output=True, text=True)
    else:
        proc = _native_with_files(tmp_path, ['-topo', topo], matrix, 'run', nodes=nodes)
    if isinstance(nodes, str):
        assert proc.returncode == 1 and 'Invalid -nodes' in proc.stderr and 'finished at' not in proc.stdout
    elif nodes not in (4, None):
        assert proc.returncode == 1 and f'-nodes ({nodes}) does not match topology (4 nodes)' in proc.stderr
        assert 'finished at' not in proc.stdout
    else:
        assert proc.returncode == 0 and FINISHED.findall(proc.stdout) == [('1', '7e-06')], proc.stderr


@needs_simulator
@pytest.mark.parametrize('fabric', ['rail', 'rail3', 'rail_ocs3', 'rail_ocs', 'mixnet'])
def test_local_matrix_rows_respect_fabric_server_placement(tmp_path, fabric):
    from test_rail_selection import STATES_EIGHT, one_transfer_on_a_fabric_file

    if fabric == 'rail':
        args = ['-rail', '2', '8', '8', '2']
    elif fabric == 'mixnet':
        eps = SIMULATOR.parent / 'topologies/mixnet_eps_leaf_spine_4n_td2_tu1_200g.topo'
        (tmp_path / 'map').write_text(''.join(f'{i} {i // 8} {i % 8}\n' for i in range(16)))
        (tmp_path / 'schedule').write_text('slot 0\nplane 0 0-1 2-3 4-5 6-7\n')
        config = tmp_path / 'mix.topo'
        config.write_text(f'Type MixNet\nGpusPerServer 8\nEpsGatewayLocal 0 1\nEpsTopoFile {eps}\n'
                          'EpGroupMapFile map\nOcsScheduleFile schedule\nOcsPlanes 1\n')
        args = ['-mixnet_topo', config]
    else:
        _, config = one_transfer_on_a_fabric_file(tmp_path, fabric, STATES_EIGHT, 8, 'sender_gpu')
        args = [{'rail3': '-rail3_topo', 'rail_ocs3': '-ocs3_topo', 'rail_ocs': '-ocs_topo'}[fabric], config]
    matrix = tmp_path / 'one.cm'
    for endpoints in ('0->8', '0->1'):
        for timing in ('intra_server_ps 7', 'intra_server_tx_ps 3 intra_server_lat_ps 4'):
            matrix.write_text(f'Nodes 16\nConnections 1\n{endpoints} id 2 start 0 size 1000 {timing}\n')
            proc = _native_with_files(tmp_path, args, matrix, 'run')
            if endpoints == '0->8':
                assert proc.returncode == 1 and '0->8 crosses servers' in proc.stderr, proc.stderr
                assert not FINISHED.search(proc.stdout) and not (tmp_path / 'idmap.txt').exists()
            else:
                assert proc.returncode == 0 and FINISHED.findall(proc.stdout) == [('2', '7e-06')], proc.stderr

"""A network sender must be able to count the full extent of its final packet."""
from pathlib import Path
import subprocess

import pytest


DATACENTER = Path(__file__).resolve().parents[1] / 'sim/datacenter'
MSS = 4096
LAST_PACKET_END = (2**64 - 1) // MSS * MSS


@pytest.mark.parametrize('sender', ['ndp', 'hpcc', 'roce'])
@pytest.mark.parametrize('size', [LAST_PACKET_END, LAST_PACKET_END + 1])
def test_packetized_flow_admission(tmp_path, sender, size):
    binary = DATACENTER / f'htsim_{sender}'
    if not binary.is_file():
        pytest.skip(f'build {binary.name}')
    # A trigger with no producer admits the flow without sending any packets.
    (tmp_path / 'tm.cm').write_text(f'Nodes 16\nConnections 1\nTriggers 1\n'
                                    f'0->8 id 1 trigger 1 size {size}\ntrigger id 1 oneshot\n')
    run = subprocess.run([str(binary), '-nodes', '16', '-tm', 'tm.cm', '-strat', 'ecmp_host', '-paths', '4',
                          '-mtu', str(MSS), '-end', '1', '-o', 'out'], cwd=tmp_path,
                         capture_output=True, text=True, timeout=10)
    if size == LAST_PACKET_END:
        assert run.returncode == 0, run.stderr
        assert 'New: 0 Rtx: 0' in run.stdout
    else:
        assert run.returncode != 0
        assert f'Flow size {size} exceeds the packet-rounded limit {LAST_PACKET_END} bytes for MSS {MSS}' in run.stderr
        assert 'Starting simulation' not in run.stdout

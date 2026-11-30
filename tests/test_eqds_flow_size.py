"""EQDS must represent the payload and all packet headers before scheduling the flow."""
from pathlib import Path
import re
import subprocess

import pytest


EQDS = Path(__file__).resolve().parents[1] / 'sim/datacenter/htsim_eqds'
pytestmark = pytest.mark.skipif(not EQDS.is_file(), reason='build htsim_eqds')
MTU = 4096
HEADER = 64
# One byte short of this many full packets uses exactly INT64_MAX backlog bytes.
MAX_PAYLOAD = (2**63 // MTU) * (MTU - HEADER) - 1


@pytest.mark.parametrize('size', [MAX_PAYLOAD, MAX_PAYLOAD + 1, 2**63])
def test_eqds_backlog_limit_includes_the_last_packet_header(tmp_path, size):
    (tmp_path / 'tm.cm').write_text(f'Nodes 16\nConnections 1\n0->8 id 1 start 0 size {size}\n')
    run = subprocess.run([str(EQDS), '-nodes', '16', '-tm', 'tm.cm', '-strat', 'ecmp', '-mtu', str(MTU),
                          '-end', '80', '-o', 'out'], cwd=tmp_path, capture_output=True, text=True, timeout=10)
    if size == MAX_PAYLOAD:
        assert run.returncode == 0, run.stderr
        assert re.search(r'New: [1-9]\d* ', run.stdout)
    else:
        assert run.returncode != 0
        assert f'EQDS flow size {size} exceeds the signed 64-bit backlog including packet headers' in run.stderr
        assert 'Starting simulation' not in run.stdout

"""Device service time remaining after the H800 rail transport simulation."""

from .allgather_plan import plan_allgather
from .scenario_profiles import grouped_profile, h800_rail_domain


def service_features(domain, kind, rows, dp2=None):
    """Separate Ring and PAT work, or the largest and remaining broadcast roots."""
    uniform = all(row == rows[0] for row in rows)
    if kind == "allgather":
        if len(rows[0]) not in ((3,) if domain == "EP32" else (3, 4)):
            return None
        mode = "grouped" if uniform else "ranked"
        size = max(map(sum, rows))
    elif kind == "reducescatter" and len(rows[0]) == 1:
        mode = "scalar" if uniform else "ranked"
        size = sum(row[0] for row in rows)
    else:
        return None
    if not size or any(not all(row) for row in rows):
        return None
    if mode == "ranked" and kind == "allgather":
        # AllGatherV broadcasts every nonempty root. The slowest sender alone
        # cannot distinguish one large root from several contending roots.
        others = sum(map(sum, rows)) - size
        return (domain, kind, mode), (1, size / 2**20, others / 2**20)
    pat = 0
    if domain == "DP2" and mode == "grouped":
        if dp2 is None:
            return None
        tasks = plan_allgather(rows[0], 2, dp2.channels, dp2.ring, pat_simple=dp2.pat_simple)
        pat = sum(sum(t.stripes) for t in tasks if t.algorithm == "PAT")
    return (domain, kind, mode), (1, (size - pat) / 2**20, pat / 2**20)


# Nonnegative relative least squares on 573 H800 fit observations after
# htsim transport. Each tuple is (startup us, primary us/MiB, secondary us/MiB).
# These are effective residuals, not isolated kernel or NIC measurements.
# Reproduce with tests/fit_h800_service.py and a transport-only replay.
_COSTS = {
    ('DP2', 'allgather', 'grouped'): (53.699545, 9.965801, 130.181961),
    ('DP2', 'allgather', 'ranked'): (81.687636, 1.779004, 47.092741),
    ('DP2', 'reducescatter', 'ranked'): (42.886864, 0.0, 0.0),
    ('DP2', 'reducescatter', 'scalar'): (28.458974, 7.411157, 0.0),
    ('DP4', 'allgather', 'grouped'): (103.621024, 22.562111, 0.0),
    ('DP4', 'allgather', 'ranked'): (16.595474, 0.0, 62.085382),
    ('DP4', 'reducescatter', 'ranked'): (6.869398, 0.0, 0.0),
    ('DP4', 'reducescatter', 'scalar'): (44.244013, 4.384395, 0.0),
    ('EP32', 'allgather', 'grouped'): (130.014979, 26.246963, 0.0),
    ('EP32', 'allgather', 'ranked'): (172.123841, 0.0, 0.0),
    ('EP32', 'reducescatter', 'ranked'): (222.579784, 15.069359, 0.0),
    ('EP32', 'reducescatter', 'scalar'): (51.65586, 0.681292, 0.0),
}


def estimate_service_ms(scenario):
    """Price only the measured rail layout, algorithm and overlap policy."""
    c = scenario.collective
    if (c.kind not in ("allgather", "reducescatter")
            or c.intra_server_combine_rule is not None or not c.exclude_intra_server
            or not c.use_triggers or scenario.ring_tuning_record is not None):
        return 0.0
    model = c.allgather_model if c.kind == "allgather" else c.reducescatter_model
    domain = h800_rail_domain(scenario)
    if model != "nccl_ring" or domain is None:
        return 0.0
    profile = grouped_profile(scenario)
    if c.nchannels != 16 and profile is None:
        return 0.0
    rows = c.rank_tensor_bytes
    if rows is None:
        # The unranked runner takes the local shard for both operations.
        shard = c.tensor_bytes
        if not isinstance(shard, (tuple, list)):
            shard = (shard,)
        rows = (shard,) * (32 if domain == "EP32" else scenario.parallelism.dp)
    work = service_features(domain, c.kind, rows, profile)
    if work is None:
        return 0.0
    key, features = work
    return sum(a * b for a, b in zip(_COSTS[key], features)) / 1000

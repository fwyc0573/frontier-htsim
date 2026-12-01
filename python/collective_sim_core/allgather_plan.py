"""NCCL v2.30.7-1 host planner for one isolated ordinary ring all-gather group.

Models ncclInt8 tasks, 512 threads/channel, default thread thresholds, effective
workArgsBytes=4096, no tuner plugin or registered buffers. Stripe sizes are host
planner predictions; no device protocol timing is inferred from them.
"""
from dataclasses import dataclass


MIN_TRAFFIC = 32 << 10
MAX_CHANNELS = 64
RING_THREADS = 512
CELL_ALIGNMENT = 16
WORK_ARGS_BYTES = 4096
PROTOCOLS = ("LL", "LL128", "Simple")  # NCCL enum order breaks timing ties.


def validate_group_limits(tasks, nchannels):
    if type(nchannels) is not int or not 1 <= nchannels <= MAX_CHANNELS:
        raise ValueError(f"multi-tensor allgather requires 1..{MAX_CHANNELS} channels, got {nchannels!r}")
    # 32-byte header, 128 bytes per task, at most one 16-byte batch per task/channel.
    if tasks * (16 * nchannels + 128) > WORK_ARGS_BYTES - 32:
        raise ValueError("multi-tensor allgather exceeds the sufficient one-plan bound")


def _ceil_div(a, b):
    return (a + b - 1) // b


def _traffic_bin(traffic):
    # bitops.h: u32fpEncode(min(traffic, 1 GiB) >> 10, 2).
    x = min(traffic, 1 << 30) >> 10
    log = (x | 1).bit_length() - 1
    return (max(0, log - 1) << 2) | ((x >> max(0, log - 2)) & 3)


@dataclass(frozen=True)
class RingTask:
    issue_index: int
    protocol: str
    first_channel: int
    stripes: tuple[int, ...]


def _plan_runs(sizes, n, nchannels, record):
    order = sorted(range(len(sizes)), key=lambda i: _traffic_bin(n * sizes[i]))
    waves = _ceil_div(len(order), nchannels)
    begin = 0
    while begin < len(order):
        end = begin + 1
        while end < len(order) and sizes[order[end]] < 4 * sizes[order[begin]]:
            end += 1
        run = order[begin:end]
        traffic = n * sum(sizes[i] for i in run)
        protocol = "LL"
        if record is not None:
            def time(p):
                latency, bandwidth = record[p]
                return latency * waves + traffic / (1000 * bandwidth)
            protocol = min((p for p in PROTOCOLS if record[p][1]), key=time)
        threshold = {"LL": 8 * n, "LL128": 8, "Simple": 64}[protocol]
        limit = max(1, min(nchannels, traffic // (RING_THREADS * threshold)))
        for i in run:
            yield i, protocol, limit
        begin = end


def plan_allgather(sizes, n, nchannels, record):
    """Return tasks in plan order, with their consecutive nonempty channel stripes."""
    runs = list(_plan_runs(sizes, n, nchannels, record))
    k = min(sum(limit for _, _, limit in runs), nchannels)
    weights = [n * (4 if proto == "LL" else 1) for _, proto, _ in runs]
    total = sum(max(MIN_TRAFFIC, sizes[i] * w) for (i, _, _), w in zip(runs, weights))
    target = CELL_ALIGNMENT * _ceil_div(total // k, CELL_ALIGNMENT)

    # enqueue.cc:655-755. The cursor counts whole cells, even when the last
    # cell's padding is omitted from the data sent on the ring.
    channel = occupied = 0
    tasks = []
    for (i, protocol, _), weight in zip(runs, weights):
        cell = CELL_ALIGNMENT * _ceil_div(_ceil_div(MIN_TRAFFIC, weight), CELL_ALIGNMENT)
        cells = _ceil_div(sizes[i], cell)
        traffic_per_cell = cell * weight
        per_channel = min(cells, _ceil_div(target, traffic_per_cell))
        lo = cells if channel == nchannels - 1 else min(cells, _ceil_div(target - occupied, traffic_per_cell))
        middle, hi = divmod(cells - lo, per_channel)
        if channel + bool(lo) + middle + bool(hi) > nchannels:
            middle = nchannels - channel - 2
            per_channel, rest = divmod(cells - lo, middle + 1)
            hi = per_channel + rest
        if not hi and middle:
            hi = per_channel
            middle -= 1
        if not lo:
            channel += 1
            if middle:
                lo = per_channel
                middle -= 1
            else:
                lo, hi = hi, 0
        stripes = [lo * cell] + [per_channel * cell] * middle
        if hi:
            stripes.append(hi * cell)
        stripes[-1] -= cells * cell - sizes[i]
        tasks.append(RingTask(i, protocol, channel, tuple(stripes)))
        if hi:
            channel += len(stripes) - 1
            occupied = hi * traffic_per_cell
        else:
            occupied += lo * traffic_per_cell
        if occupied >= target and channel != nchannels - 1:
            channel += 1
            occupied = 0
    return tasks


def channel_work(tasks, nchannels):
    """Stripes in execution order for each ring, including empty channels."""
    work = [[] for _ in range(nchannels)]
    for task in tasks:
        for channel, stripe in enumerate(task.stripes, task.first_channel):
            work[channel].append(stripe)
    return work

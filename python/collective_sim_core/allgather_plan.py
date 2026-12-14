"""NCCL v2.30.7-1 host planner for one isolated all-gather group.

Models ncclInt8 tasks, 512 threads/channel, default thread thresholds, effective
workArgsBytes=4096, no tuner plugin or registered buffers. Stripe sizes are host
planner predictions. Optional DP2 PAT costs select the algorithm only.
"""
import ctypes
from dataclasses import dataclass
from math import isfinite
from typing import Optional

from .schema import MAX_FLOW_BYTES, RING_PROTOCOLS as PROTOCOLS, _number_kind, _to_f32, validate_ring_tuning_record, validate_tuning_pair


MIN_TRAFFIC = 32 << 10
MAX_CHANNELS = 64
RING_THREADS = 512
CELL_ALIGNMENT = 16
WORK_ARGS_BYTES = 4096
PAT_LATENCY_BATCH = 1024 // 128  # NCCL_MAX_DEV_WORK_BATCH_BYTES / sizeof(ncclDevWorkColl)
FLT_MAX = ctypes.c_float(3.4028234663852886e+38).value


def validate_group_limits(tasks, nchannels):
    if _number_kind(nchannels) == "i":
        nchannels = int(nchannels)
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
    algorithm: str = "RING"


class NoEligibleRingProtocol(ValueError):
    """No enabled protocol has a representable cost for this transfer."""


def _timing_cost_f32(latency, bandwidth, lat_count_f, traffic_f):
    bw = _to_f32(bandwidth)
    if bw <= 0:
        return None
    cost = _to_f32(_to_f32(_to_f32(latency) * lat_count_f)
                   + _to_f32(traffic_f / _to_f32(1000.0 * bw)))
    return cost if isfinite(cost) and 0 <= cost < FLT_MAX else None


def _select_ring_with_cost(traffic, waves, record):
    try:
        waves_f, traffic_f = _to_f32(waves), _to_f32(traffic)
        if not isfinite(waves_f) or not isfinite(traffic_f):
            raise OverflowError("ring traffic exceeds single-precision range")
    except OverflowError as exc:
        raise ValueError("ring traffic exceeds the range of protocol timing") from exc
    best_cost, selected = FLT_MAX, None
    for p in PROTOCOLS:
        cost = _timing_cost_f32(*record[p], waves_f, traffic_f)
        if cost is not None and cost < best_cost:
            selected, best_cost = p, cost
    if selected is None:
        raise NoEligibleRingProtocol("no eligible ring protocol has finite single-precision cost below FLT_MAX")
    return selected, best_cost, traffic_f


def select_ring_format(traffic, waves, record):
    """Lowest finite NCCL single-precision cost, with ties in enum order."""
    protocol, _, _ = _select_ring_with_cost(traffic, waves, record)
    return protocol


def ring_channel_threshold(n, wire_format):
    return RING_THREADS * {"LL": 8 * n, "LL128": 8, "Simple": 64}[wire_format]


def _plan_runs(sizes, n, nchannels, record, *, pat_simple=None):
    order = sorted(range(len(sizes)), key=lambda i: _traffic_bin(n * sizes[i]))
    waves = _ceil_div(len(order), nchannels)
    pat_waves_f = (_to_f32(_ceil_div(waves, PAT_LATENCY_BATCH))
                   if record is not None and pat_simple is not None else None)
    begin = 0
    while begin < len(order):
        end = begin + 1
        while end < len(order) and sizes[order[end]] < 4 * sizes[order[begin]]:
            end += 1
        run = order[begin:end]
        traffic = n * sum(sizes[i] for i in run)
        if record is None:
            algorithm, protocol = "RING", "LL"
        else:
            protocol, ring_cost, traffic_f = _select_ring_with_cost(traffic, waves, record)
            algorithm = "RING"
            if pat_simple is not None:
                pat_cost = _timing_cost_f32(*pat_simple, pat_waves_f, traffic_f)
                if pat_cost is not None and pat_cost < ring_cost:
                    algorithm, protocol = "PAT", "Simple"
        limit = max(1, min(nchannels, traffic // ring_channel_threshold(n, protocol)))
        for i in run:
            yield i, protocol, limit, algorithm
        begin = end


def _positive_int(value, label):
    if _number_kind(value) != "i" or int(value) <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return int(value)


def plan_allgather(sizes, n, nchannels, record, *, pat_simple=None):
    """Return tasks in plan order, with their consecutive nonempty channel stripes."""
    if record is not None:
        validate_ring_tuning_record(record)
    if pat_simple is not None:
        validate_tuning_pair(pat_simple, "pat_simple")
    if not isinstance(sizes, (list, tuple)):
        raise ValueError("ring plan requires tensor sizes as a nonempty list or tuple")
    sizes = [_positive_int(size, "tensor size") for size in sizes]
    if not sizes:
        raise ValueError("ring plan requires at least one tensor size")
    n = _positive_int(n, "rank count")
    nchannels = _positive_int(nchannels, "channel count")
    if len(sizes) > 1:
        validate_group_limits(len(sizes), nchannels)
        for size in sizes:
            if size > MAX_FLOW_BYTES:
                raise ValueError(
                    f"tensor size {size} exceeds the unsigned 64-bit flow size of {MAX_FLOW_BYTES} bytes"
                )
    elif sizes[0] > nchannels * MAX_FLOW_BYTES:
        capacity = nchannels * MAX_FLOW_BYTES
        raise ValueError(f"tensor size {sizes[0]} exceeds the {nchannels}-channel capacity of {capacity} bytes")
    runs = list(_plan_runs(sizes, n, nchannels, record, pat_simple=pat_simple))
    k = min(sum(limit for _, _, limit, _ in runs), nchannels)
    weights = [n * (4 if proto == "LL" else 1) for _, proto, _, _ in runs]
    total = sum(max(MIN_TRAFFIC, sizes[i] * w) for (i, _, _, _), w in zip(runs, weights))
    target = CELL_ALIGNMENT * _ceil_div(total // k, CELL_ALIGNMENT)

    # enqueue.cc:655-755. The cursor counts whole cells, even when the last
    # cell's padding is omitted from the data sent on the ring.
    channel = occupied = 0
    tasks = []
    for (i, protocol, _, algorithm), weight in zip(runs, weights):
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
        tasks.append(RingTask(i, protocol, channel, tuple(stripes), algorithm))
        if hi:
            channel += len(stripes) - 1
            occupied = hi * traffic_per_cell
        else:
            occupied += lo * traffic_per_cell
        if occupied >= target and channel != nchannels - 1:
            channel += 1
            occupied = 0
    return tasks


def channel_stripes(tasks, nchannels):
    """Logical stripes and their selected protocol, in execution order per ring."""
    work = [[] for _ in range(nchannels)]
    for task in tasks:
        for channel, stripe in enumerate(task.stripes, task.first_channel):
            work[channel].append((stripe, task.protocol))
    return work


def channel_work(tasks, nchannels):
    """Logical byte counts for each ring, including empty channels."""
    return [[size for size, _ in items] for items in channel_stripes(tasks, nchannels)]


def wire_bytes(logical_bytes: int, protocol: Optional[str]) -> int:
    """Bytes posted for one planned stripe (NCCL v2.30.7-1, ordinary ring).

    device.h:75-87 and prims_ll.h:253 send 16 B per 8 B of LL payload.
    For LL128, enqueue.cc:2225-2227 sets chunk capacity, but device.h:110-118
    and prims_ll128.h:292-306 round the send to warp slices: 256 wire words,
    240 data words (2048/1920 B). waitSend posts this size to the FIFO (:70-79);
    transport/net.cc:1362-1374,1414 passes the FIFO size to isend.
    """
    if protocol in (None, "Simple"):
        return logical_bytes
    if protocol == "LL":
        return 16 * _ceil_div(logical_bytes, 8)
    if protocol == "LL128":
        return 2048 * _ceil_div(logical_bytes, 1920)
    raise ValueError(f"unknown ring protocol: {protocol!r}")

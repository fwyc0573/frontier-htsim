"""Ordered shards for NCCL ring AllGatherV (Broadcast) and fused Reduce_Sum.

The EP32 kernels.jsonl receipt shows three AllGatherV_RING_LL launches for
three dispatch tensors and one Reduce_Sum_bf16_RING_LL launch for all combine
roots. It does not give a channel schedule or a NCCL_DEBUG_SUBSYS=TUNING log.
Stages describe kernels, not cross-column barriers. The tuning_record cost
and channel allocation below are predictions for Stage 27B's four-table
comparison and conditional D193 Item 8 tuning probe, not measured switches.
"""
from dataclasses import dataclass
from itertools import chain
from math import isfinite
from typing import Optional

from . import allgather_plan as ag, layout
from .schema import (
    MAX_FLOW_BYTES, grouped_allgather_bytes, normalize_placement_order, parse_participant_ranks,
    validate_rank_tensor_bytes, validate_ring_tuning_record,
)


RING_SLICE_BYTES = 512 << 10
MAX_RING_SLICES = 64


def ring_slice_bytes(size):
    """Largest emitted chunk on a ranked root/channel path."""
    return min(size, max(RING_SLICE_BYTES, ag._ceil_div(size, MAX_RING_SLICES)))


def validate_local_hop_duration(lat_ps, tx_ps):
    if min(lat_ps, tx_ps) < 0 or lat_ps + tx_ps > MAX_FLOW_BYTES:
        raise ValueError("local propagation plus serialization exceeds the unsigned 64-bit picosecond count")


def local_hop_ps(size_bytes, nvlink_hop):
    if nvlink_hop is None:
        return 0, 0
    try:
        lat_us, bw = map(float, nvlink_hop)
        if not isfinite(bw) or bw <= 0:
            raise ValueError("NVLink bandwidth must be positive and finite")
        tx_us = float(size_bytes) / (bw * 1e3)
    except OverflowError as exc:
        raise ValueError("local NVLink hop is outside the finite timing range") from exc
    for us in (lat_us, tx_us):
        if not 0 <= us * 1e6 < 2**64:
            raise ValueError(f"a local hop of {us} us exceeds the 64-bit picosecond count htsim_ndp reads")
    times = round(lat_us * 1e6), round(tx_us * 1e6)
    validate_local_hop_duration(*times)
    return times


def _plan_uniform_grouped(sizes, n, nchannels, record, *, cross_server, pat_simple=None):
    if record is not None:
        validate_ring_tuning_record(record)
    if not (cross_server and n == 2 and nchannels == 2 and record is not None):
        pat_simple = None
    try:
        return ag.plan_allgather(sizes, n, nchannels, record, pat_simple=pat_simple), record
    except ag.NoEligibleRingProtocol:
        if cross_server or record is None:
            raise
        # Replay valid grouped plans exactly; a local step needs no network protocol.
        return ag.plan_allgather(sizes, n, nchannels, None), None


def plan_uniform_grouped_allgather(sizes, n, nchannels, record, *, cross_server, pat_simple=None):
    tasks, _ = _plan_uniform_grouped(sizes, n, nchannels, record, cross_server=cross_server, pat_simple=pat_simple)
    return tasks


def effective_uniform_grouped_record(sizes, n, nchannels, record, *, cross_server):
    if record is None or cross_server:
        return record  # No local retry is possible.
    _, effective = _plan_uniform_grouped(sizes, n, nchannels, record, cross_server=False)
    return effective


def groups_are_cross_server(gpus_per_server, *, participant_ranks, placement_order, domain_dims,
                            dim_sizes, servers=None) -> bool:
    """Whether any actual group spans servers, including shifted implicit groups."""
    if servers == 1:
        return False

    def spans(group):
        return len({r // gpus_per_server for r in group}) > 1

    if participant_ranks:
        return spans(parse_participant_ranks(participant_ranks))
    order = normalize_placement_order(placement_order)
    dims = dict(placement_order=order, domain_dims=domain_dims, dim_sizes=dim_sizes)
    if spans(layout.first_domain_group(**dims)):
        return True
    # Each outer coordinate shifts the first group by its rank stride. Whole-server
    # shifts cannot move a local group across a boundary.
    strides = layout._strides(order, dim_sizes)
    if all(stride % gpus_per_server == 0 for d, stride in strides.items()
           if d not in domain_dims and dim_sizes.get(d, 1) > 1):
        return False
    return any(spans(group) for group in layout.domain_groups(**dims))


@dataclass(frozen=True)
class RingTransfer:
    rank: int
    column: int
    size: int
    protocol: Optional[str]
    first_channel: int
    stripes: tuple[int, ...]


@dataclass(frozen=True)
class RingStage:
    kernel: str
    transfers: tuple[RingTransfer, ...]


@dataclass(frozen=True)
class RankedRingPlan:
    mode: str
    stages: tuple[RingStage, ...] = ()
    grouped_tasks: tuple[ag.RingTask, ...] = ()
    tuning_source: str = "legacy"

    @property
    def is_noop(self):
        return self.mode == "all_zero"


def ranked_ring_mode(op, rows):
    if all(row == rows[0] for row in rows):
        if not any(rows[0]):
            return "all_zero"
        if len(rows[0]) == 1:
            return "uniform_scalar"
        if grouped_allgather_bytes(op, None, rows) is not None:
            return "uniform_grouped"
    return "ranked"


def _kernel_transfers(entries, n, channels, record):
    # Size bins select a wire format, not serialization boundaries. Preserve
    # issue/participant order independently of sorting for tuning decisions.
    entries = tuple(entries)
    formats = {}
    if record is not None:
        sizes = sorted(size for _, _, size in entries)
        start = 0
        while start < len(sizes):
            end = start + 1
            while end < len(sizes) and sizes[end] < 4 * sizes[start]:
                end += 1
            group = sizes[start:end]
            fmt = ag.select_ring_format(sum(group), ag._ceil_div(len(group), channels), record)
            formats.update(dict.fromkeys(group, fmt))
            start = end
    cursor = 0
    for rank, column, size in entries:
        fmt = formats.get(size)
        count = min(channels, size)
        if fmt is None:
            q, r = divmod(size, count)
            stripes = tuple(q + (c < r) for c in range(count))
        else:
            minimum = max(ag.MIN_TRAFFIC, ag.ring_channel_threshold(n, fmt))
            count = min(count, max(1, size // minimum))
            # Allocate whole cells; do not transmit their final padding.
            cells = ag._ceil_div(size, ag.CELL_ALIGNMENT)
            q, r = divmod(cells, count)
            stripes = [(q + (c < r)) * ag.CELL_ALIGNMENT for c in range(count)]
            stripes[-1] -= cells * ag.CELL_ALIGNMENT - size
            stripes = tuple(stripes)
        yield RingTransfer(rank, column, size, fmt, cursor, stripes)
        if fmt is not None:
            # Deal tuned work across the channels of this kernel. Stripes of
            # one transfer occupy consecutive channels, wrapping at the end.
            cursor = (cursor + count) % channels


def ranked_ring_plan(op, rank_tensor_bytes, participant_count, n_channels, tuning_record, cross_server,
                     *, pat_simple=None):
    rows = validate_rank_tensor_bytes(rank_tensor_bytes, op, "nccl_ring", "nccl_ring", n_channels,
                                      participant_count)
    if tuning_record is not None:
        validate_ring_tuning_record(tuning_record)
    mode = ranked_ring_mode(op, rows)
    n_channels = int(n_channels)
    if mode == "uniform_grouped":
        tasks = plan_uniform_grouped_allgather(rows[0], participant_count, n_channels, tuning_record,
                                              cross_server=cross_server, pat_simple=pat_simple)
        return RankedRingPlan(mode, grouped_tasks=tuple(tasks))
    if mode != "ranked":
        return RankedRingPlan(mode)

    columns = [[(r, j, row[j]) for r, row in enumerate(rows) if row[j]] for j in range(len(rows[0]))]
    kernels = columns if op == "allgather" else [tuple(chain.from_iterable(columns))]
    kernel = "AllGatherV" if op == "allgather" else "Reduce_Sum"
    record = tuning_record if cross_server else None
    stages = tuple(RingStage(kernel, tuple(_kernel_transfers(entries, len(rows), n_channels, record)))
                   for entries in kernels if entries)
    return RankedRingPlan(mode, stages, tuning_source=("tuning_record" if record else "unframed")
                          + "; channel schedule unverified: Stage 27B four-table gate / D193 Item 8")


def _emitted_stripes(plan, rows, n, channels, record, cross_server):
    if plan.mode == "uniform_scalar":
        size = rows[0][0]
        if not cross_server or record is None:
            # The scalar emitter deals quotient/remainder stripes. Only the largest
            # distinct stripe needs checking; even a huge channel count costs O(1).
            yield ag._ceil_div(size, channels), None, None
            return
        tasks = ag.plan_allgather([size], n, channels, record)
    elif plan.mode == "uniform_grouped":
        tasks = plan.grouped_tasks
    else:
        for stage in plan.stages:
            for transfer in stage.transfers:
                for stripe in transfer.stripes:
                    yield stripe, transfer.protocol, transfer.rank
        return
    for task in tasks:
        for stripe in task.stripes:
            # Local step barriers send logical bytes, not framed protocol lines.
            yield stripe, task.protocol if cross_server else None, None


def _ring_geometry(group, gpus_per_server, op):
    by_server = {}
    for rank in group:
        by_server.setdefault(rank // gpus_per_server, []).append(rank)
    n, servers = len(group), len(by_server)
    # Each server is contiguous in every channel ring. A root's n-1 hops
    # omit just one edge, so it cannot skip two or more local edges. With
    # exactly one local edge, membership is uneven and channels do not rotate:
    # the sorted pair (a,b) always supplies a->b. AG at b, or RS at a, skips it.
    untimed_root = None
    if servers > 1 and n - servers == 1:
        pair = next(ranks for ranks in by_server.values() if len(ranks) == 2)
        untimed_root = group.index(max(pair) if op == "allgather" else min(pair))
    return n, servers, untimed_root


def validate_ranked_ring_stripes(op, rows, groups, gpus_per_server, channels, mtu, record, exclude_intra_server,
                                 nvlink_hop):
    """Check each distinct group's plan before any matrix, temp spec, or subprocess exists."""
    packet_limit = MAX_FLOW_BYTES - MAX_FLOW_BYTES % mtu
    for n, servers, untimed_root in {_ring_geometry(g, gpus_per_server, op) for g in groups}:
        cross_server = servers > 1
        if n <= 1:  # no hops
            continue
        if cross_server and record is not None:
            ag.select_ring_format(1, 1, record)  # eligibility applies even to an idle ring
        plan = ranked_ring_plan(op, rows, n, channels, record, cross_server)
        if plan.is_noop or (not cross_server and exclude_intra_server):
            continue
        time_local = cross_server and n > servers and exclude_intra_server and nvlink_hop is not None
        for stripe, protocol, root in _emitted_stripes(plan, rows, n, channels, record, cross_server):
            framed = ag.wire_bytes(stripe, protocol)
            if framed > MAX_FLOW_BYTES:
                raise ValueError(f"stripe of {stripe} bytes with protocol {protocol} has {framed} framed wire bytes; "
                                 f"native maximum is {MAX_FLOW_BYTES}")
            if framed > packet_limit:
                raise ValueError(f"ring stripe size {framed} exceeds the packet-rounded limit {packet_limit} "
                                 f"for MSS {mtu}")
            if time_local and (root is None or root != untimed_root):
                local_hop_ps(framed if root is None else ring_slice_bytes(framed), nvlink_hop)

from __future__ import annotations

import array
import ctypes
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from math import inf, isfinite, isnan, prod
import re
import sys
import threading
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


CollectiveType = str
TopologyType = str
IntraServerModel = str
CombineRule = str
SUPPORTED_TOPOLOGY_KINDS = ("rail", "rail3", "fattree", "fattree3")
RAIL_SELECTIONS = ("sender_gpu", "receiver_gpu")
# The traffic record and NDP timed local event use all 64 bits. Network senders
# additionally require a representable packet-rounded extent (or a signed EQDS backlog).
MAX_FLOW_BYTES = (1 << 64) - 1
INT32_MAX = (1 << 31) - 1


def unique_dims(dims: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(dims))


PLACEMENT_DIMS = ("TP", "CP", "DP", "EP")


def normalize_placement_order(order: Sequence[str]) -> tuple[str, ...]:
    """Expand a runner placement shorthand in its default fastest-to-slowest order."""
    if any(dim not in PLACEMENT_DIMS for dim in order) or len(set(order)) != len(order):
        raise ValueError(f"placement_order requires distinct dimensions from {PLACEMENT_DIMS}, got {order!r}")
    return tuple(order) + tuple(dim for dim in PLACEMENT_DIMS if dim not in order)


def validate_placement_order(order: Sequence[str], dim_sizes: Dict[str, int]) -> None:
    for dim, size in dim_sizes.items():
        if size > 1 and dim not in order:
            raise ValueError(f"dimension {dim} has size {size} > 1 but is not in placement_order "
                             f"{list(order)}; all active dimensions must be included")


def _sequence(value):
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def is_byte_matrix(payload) -> bool:
    return _sequence(payload) and bool(payload) and all(_sequence(row) for row in payload)


def is_byte_vector(payload) -> bool:
    # Callers inspect a normalized payload; mixed and malformed forms never reach pricing.
    return isinstance(payload, (tuple, list)) and not is_byte_matrix(payload)


TOPOLOGY_CONSUMED_FIELDS: Mapping[str, Tuple[str, ...]] = {
    "rail": ("kind", "spines", "servers_per_tor", "paths", "latency_ns", "switch_latency_ns"),
    "rail3": ("kind", "paths"),
    "rail_ocs": ("kind", "paths"),
    "rail_ocs3": ("kind", "paths"),
    "mixnet": ("kind", "paths"),
    "fattree": ("kind", "paths", "tor_down", "fattree_oversub", "latency_ns", "switch_latency_ns"),
    "fattree3": ("kind", "paths", "podsize", "tor_down", "tor_up", "fattree_oversub", "latency_ns", "switch_latency_ns"),
}

_PROFILE_LOOKUP_STATE = threading.local()


def _active_stock_profiles() -> set[tuple[Any, ...]]:
    active = getattr(_PROFILE_LOOKUP_STATE, "active", None)
    if active is None:
        active = set()
        _PROFILE_LOOKUP_STATE.active = active
    return active


_INT_ARRAY_TYPECODES = frozenset("bBhHiIlLqQ")


def _freeze_lookup_arg(value: Any) -> Any:
    t = type(value)
    if t is float:
        return (float, "nan") if isnan(value) else (float, value)
    if t in (int, bool, str, bytes, type(None)):
        return (t, value)
    if t is bytearray:
        return (bytearray, bytes(value))
    if t is memoryview:
        return (memoryview, value.format, value.shape, value.tobytes())
    if is_dataclass(value) and not isinstance(value, type):
        return (
            t,
            tuple((f.name, _freeze_lookup_arg(getattr(value, f.name))) for f in fields(value)),
        )
    if isinstance(value, Mapping):
        items = [(_freeze_lookup_arg(k), _freeze_lookup_arg(v)) for k, v in value.items()]
        items.sort(key=lambda kv: (type(kv[0]).__qualname__, repr(kv[0])))
        return (Mapping, tuple(items))
    if isinstance(value, (set, frozenset)):
        return (frozenset, frozenset(_freeze_lookup_arg(v) for v in value))
    if _sequence(value):
        if is_byte_matrix(value):
            rows = []
            all_int_rows = True
            for row in value:
                rt = type(row)
                if (rt is list or rt is tuple) and set(map(type, row)) <= {int}:
                    rows.append(row if rt is tuple else tuple(row))
                elif isinstance(row, array.array) and row.typecode in _INT_ARRAY_TYPECODES:
                    rows.append(tuple(row))
                elif isinstance(row, range):
                    rows.append(tuple(row))
                else:
                    all_int_rows = False
                    break
            if all_int_rows:
                return ("_int_matrix", tuple(rows))
        return (Sequence, tuple(_freeze_lookup_arg(v) for v in value))
    try:
        hash(value)
        return (t, value)
    except TypeError:
        return (t, id(value))


def _stock_lookup_key(
    profile_name: str,
    servers: int,
    collective: "CollectiveConfig",
    parallelism: "ParallelismConfig",
) -> tuple[Any, ...]:
    return (
        str(profile_name),
        int(servers),
        _freeze_lookup_arg(collective),
        _freeze_lookup_arg(parallelism),
    )


def effective_fattree3_tor_up(tor_up: int, tor_down: int, oversub: int) -> int:
    """Resolve fattree3 tor_up=0 to its derived tor_down // oversub default."""
    if tor_up > 0:
        return tor_up
    if oversub > 0 and tor_down % oversub == 0:
        return tor_down // oversub
    return tor_up


def diff_hardware_fields(
    *,
    topology: "TopologyConfig",
    network: "NetworkConfig",
    intra_server: "IntraServerConfig",
    stock_topology: "TopologyConfig",
    stock_network: "NetworkConfig",
    stock_intra_server: "IntraServerConfig",
) -> tuple[str, ...]:
    """List every effective hardware dataclass field consumed by the active topology that differs from stock."""
    topo_names = TOPOLOGY_CONSUMED_FIELDS.get(topology.kind, tuple(f.name for f in fields(topology)))
    diffs = []
    for name in topo_names:
        eff_val = getattr(topology, name)
        stock_val = getattr(stock_topology, name)
        if topology.kind == "fattree3" and name == "tor_up":
            eff_val = effective_fattree3_tor_up(topology.tor_up, topology.tor_down, topology.fattree_oversub)
            stock_val = effective_fattree3_tor_up(
                stock_topology.tor_up, stock_topology.tor_down, stock_topology.fattree_oversub
            )
        if eff_val != stock_val:
            diffs.append(f"topology.{name}")
    for section, effective, stock in (
        ("network", network, stock_network),
        ("intra_server", intra_server, stock_intra_server),
    ):
        for f in fields(effective):
            if getattr(effective, f.name) != getattr(stock, f.name):
                diffs.append(f"{section}.{f.name}")
    return tuple(sorted(diffs))


def stock_hardware_snapshot(stock: "Scenario") -> Dict[str, Any]:
    """Return a JSON-ready hardware snapshot of a stock profile Scenario for subprocess diffing."""
    from .fabric_config import resolve_stock_fabric_hardware

    topo_dict = asdict(stock.topology)
    net_dict = asdict(stock.network)
    intra_dict = asdict(stock.intra_server)
    gpus_per_server = int(stock.cluster.gpus_per_server)
    eff_linkspeed_bps, eff_delays_us = resolve_stock_fabric_hardware(
        topo_dict, net_dict, gpus_per_server
    )
    return {
        "gpus_per_server": gpus_per_server,
        "topology": topo_dict,
        "network": net_dict,
        "intra_server": intra_dict,
        "effective_linkspeed_bps": int(eff_linkspeed_bps),
        "effective_delays_us": list(eff_delays_us),
    }


RING_PROTOCOLS = ("LL", "LL128", "Simple")  # NCCL enum order breaks timing ties.


def _int_to_f32(value: int) -> float:
    """Round once to the 24-bit significand, even above binary64's exact integer range."""
    magnitude = abs(value)
    bits = magnitude.bit_length()
    if bits <= 24:
        return float(value)
    if bits > 128:
        return -inf if value < 0 else inf
    shift = bits - 24
    significand, remainder = divmod(magnitude, 1 << shift)
    half = 1 << (shift - 1)
    if remainder > half or (remainder == half and significand & 1):
        significand += 1
    rounded = significand << shift
    result = inf if rounded.bit_length() > 128 else float(rounded)
    return -result if value < 0 else result


def _to_f32(value) -> float:
    if type(value) is int:
        return _int_to_f32(value)
    if type(value) is float:
        return ctypes.c_float(value).value
    # Only validated NumPy scalars and zero-dimensional arrays reach this branch.
    scalar = value[()]
    if scalar.dtype.kind in "iu":
        return _int_to_f32(int(scalar))
    numpy = sys.modules["numpy"]
    with numpy.errstate(over="ignore", under="ignore"):
        return float(numpy.float32(scalar))


def validate_tuning_pair(pair, label):
    if not isinstance(pair, Sequence) or isinstance(pair, (str, bytes)) or len(pair) != 2:
        raise ValueError(f"{label} requires a (latency, bandwidth) pair")
    for field, value in zip(("latency", "bandwidth"), pair):
        error = f"{label} {field} must be a finite non-negative number"
        if _number_kind(value) not in ("i", "f"):
            raise ValueError(error)
        if value < 0:
            raise ValueError(error)
        try:
            number = float(value)
        except OverflowError as exc:
            raise ValueError(error) from exc
        if not isfinite(number) or number < 0:
            raise ValueError(error)


def validate_ring_tuning_record(record) -> None:
    if not isinstance(record, Mapping) or set(record) != set(RING_PROTOCOLS):
        raise ValueError(f"ring_tuning_record requires exactly the protocols {RING_PROTOCOLS}")
    enabled = False
    for protocol, pair in record.items():
        validate_tuning_pair(pair, f"ring_tuning_record {protocol}")
        enabled |= _to_f32(pair[1]) > 0
    if not enabled:
        raise ValueError("ring_tuning_record requires positive bandwidth for at least one protocol")


def _plain_number(value):
    if _number_kind(value) == "i":
        return int(value)
    if type(value) is not float and value.dtype.itemsize > 8:
        # Preserve direct rounding across JSON export without emitting Infinity
        # for a finite record value outside the binary32 range.
        narrowed = _to_f32(value)
        if isfinite(narrowed):
            return narrowed
    return float(value)


def copy_ring_tuning_record(
    record: Optional[Mapping[str, Sequence[float]]],
    *,
    json_ready: bool = False,
) -> Optional[Dict[str, Any]]:
    if record is None:
        return None
    validate_ring_tuning_record(record)
    seq = list if json_ready else tuple
    return {str(key): seq(_plain_number(item) for item in pair) for key, pair in record.items()}


def grouped_allgather_bytes(kind, payload, rows):
    """Return the ordinary multi-tensor operand, including its uniform ranked spelling."""
    if kind == "allgather":
        if rows is not None:
            if len(rows[0]) > 1 and all(rows[0]) and all(row == rows[0] for row in rows):
                return rows[0]
        elif is_byte_vector(payload) and len(payload) > 1:
            return payload
    return None


def group_diagnostics(payload, record, overrides, profile=None):
    if profile is not None:
        if profile.ring is None:
            return {"protocol_source": "unframed", "overridden_hardware_fields": []}
        return {"protocol_source": "tuning_record", "overridden_hardware_fields": [],
                "effective_nchannels": profile.channels, "allgather_algorithms": ["RING", "PAT"]}
    if is_byte_vector(payload) and len(payload) > 1:
        return {"protocol_source": "ll_only" if record is None else "tuning_record",
                "overridden_hardware_fields": list(overrides)}
    return {}


def _number_kind(value) -> Optional[str]:
    """`"i"` for a Python int or a NumPy integer, `"f"` for a Python or NumPy float, else None.

    The list is closed and matches exact types: a subclass can redefine its conversion, and a bool,
    a duration, a tensor or another library's array names no rank and counts no bytes, although
    several of them convert through `int()` or `__index__`. A NumPy value is a scalar of a NumPy
    type or a 0-d `numpy.ndarray`; NumPy is consulted only when the caller has loaded it.
    """
    if type(value) is int:
        return "i"
    if type(value) is float:
        return "f"
    numpy = sys.modules.get("numpy")
    if numpy is None:
        return None
    numpy_scalar = isinstance(value, numpy.generic) and type(value) is value.dtype.type
    if not (numpy_scalar or (type(value) is numpy.ndarray and value.ndim == 0)):
        return None
    return {"i": "i", "u": "i", "f": "f"}.get(value.dtype.kind)


def validate_ndp_mtu(mtu) -> int:
    maximum = 65_471  # UINT16_MAX minus NdpPacket::ACKSIZE
    if _number_kind(mtu) != "i" or not 1 <= int(mtu) <= maximum:
        raise ValueError(f"Invalid -mtu '{mtu}': NDP payload "
                         f"(network.mtu must be a positive integer in 1..{maximum} bytes)")
    return int(mtu)


def resolve_ndp_network(linkspeed_mbps, mtu, q, cwnd, *, check_pacer_drain: bool = False):
    """Use the same native option ranges for an empty and a transmitting ring."""
    def count(name, value, maximum):
        if _number_kind(value) != "i" or int(value) <= 0:
            raise ValueError(f"network.{name} must be a positive integer, got {value!r}")
        if int(value) > maximum:
            raise ValueError(f"network.{name} must be at most {maximum} for NDP, got {value}")
        return int(value)

    speed = count("linkspeed_mbps", linkspeed_mbps, MAX_FLOW_BYTES // 1_000_000)
    mtu = validate_ndp_mtu(mtu)
    # sim/ndp.cpp:1874,1950 indexes an uninitialized pull CDF whenever drain time truncates to 0 ps.
    if check_pacer_drain and int(((mtu + 64) * 8_000_000_000_000) / (speed * 1_000_000)) < 1:
        raise ValueError(
            f"network.linkspeed_mbps={speed} leaves zero NDP packet drain time at network.mtu={mtu}"
        )
    q = count("q", q, 2**31 - 1)
    cwnd = count("cwnd", max(8, speed // 6250) if cwnd is None else cwnd, 2**31 - 1)
    if cwnd * mtu > 2**32 - 1:
        raise ValueError(f"network.cwnd * network.mtu must be at most {2**32 - 1} bytes for NDP")
    return speed, mtu, q, cwnd


def validate_ring_topology(kind, *, nodes, servers, gpus_per_server, linkspeed_mbps, spines,
                           servers_per_tor, podsize, tor_down, tor_up, oversub):
    """Check the dimensions consumed by native rail and generated fat-tree ring runs."""
    counts = {"nodes": nodes}
    if kind == "rail":
        counts.update(servers=servers, gpus_per_server=gpus_per_server, spines=spines,
                      servers_per_tor=servers_per_tor)
    for name, value in counts.items():
        if _number_kind(value) != "i" or not 1 <= int(value) <= INT32_MAX:
            raise ValueError(f"{kind} requires {name} in 1..{INT32_MAX}, got {value!r}")
    if kind == "rail":
        return
    if linkspeed_mbps % 1000 or linkspeed_mbps // 1000 > INT32_MAX:
        raise ValueError("linkspeed_mbps must be a multiple of 1000 with Gbps in the signed 32-bit range")
    if tor_down <= 0 or oversub <= 0 or tor_down < oversub:
        raise ValueError("fat-tree requires tor_down >= oversub >= 1")
    # The native reader multiplies uint64_t rates before taking the ratio.
    speed_bps = (linkspeed_mbps // 1000) * 1_000_000_000
    for factor, count in (("nodes", nodes), ("oversub", oversub)):
        if int(count) * speed_bps > MAX_FLOW_BYTES:
            raise ValueError(f"fat-tree {factor} * speed_bps exceeds the unsigned 64-bit range")
    if nodes % tor_down or tor_down % oversub or nodes % oversub:
        raise ValueError("incompatible fat-tree nodes, tor_down and oversub: exact division required")
    up = tor_down // oversub  # The two-tier generator always derives this, ignoring tor_up.
    if tor_down + up > 96:
        raise ValueError("fat-tree ToR needs more than 96 ports")
    if kind == "fattree":
        agg_ports = nodes // tor_down
    else:
        if podsize <= 0 or nodes % podsize or podsize % tor_down or tor_up not in (0, up):
            raise ValueError("incompatible fattree3 nodes, podsize, tor_down, tor_up and oversub")
        if nodes // podsize > 64:
            raise ValueError("fattree3 core needs more than 64 ports")
        agg_ports = 2 * (podsize // tor_down)  # same radix up and down
    if agg_ports > 64:
        raise ValueError("fat-tree aggregation switch needs more than 64 ports")


def validate_run_intervals(end_us, heartbeat_s):
    # htsim_ndp reads -end with atoi; zero runs without a horizon.
    if not (type(end_us) is int and 1 <= end_us < 2**31):
        raise ValueError(f"end_us must be an integer in 1..{2**31 - 1} us, the horizons htsim_ndp reads as given; "
                         f"got {end_us!r}")
    if not (type(heartbeat_s) is int and heartbeat_s >= 0):
        raise ValueError(f"heartbeat_s must be an integer >= 0 s; got {heartbeat_s!r}")


def normalize_tensor_bytes(payload):
    if is_byte_matrix(payload):
        return payload
    if _sequence(payload):
        if not isinstance(payload, (tuple, list)) or not payload or any(
            type(size) is not int or not 0 < size <= MAX_FLOW_BYTES for size in payload
        ):
            raise ValueError("tensor_bytes must be a nonempty vector of positive exact integers within "
                             "the unsigned 64-bit flow size, or a square byte matrix")
        return tuple(payload)
    kind = _number_kind(payload)
    if kind is None:
        raise ValueError("tensor_bytes must be a scalar byte count, byte vector, or a square byte matrix")
    count = int(payload) if kind == "i" else float(payload)
    if not 0 <= count < inf:
        raise ValueError("tensor_bytes must be >= 0 and finite")
    if kind == "f":
        # Every later division runs in Python precision: a narrow floating type would round the
        # per-peer split, an extended one may hold a value that no Python float does, and a
        # whole count above 2**53 is exact only as an integer.
        if count != payload:
            raise ValueError(f"tensor_bytes must be exactly representable as a Python float, got {payload!r}")
        if count.is_integer():
            count = int(count)
    return count


def is_ag_rs_ring(kind, allgather_model, reducescatter_model):
    return ((kind == "allgather" and allgather_model == "nccl_ring") or
            (kind == "reducescatter" and reducescatter_model == "nccl_ring"))


def _require_positive_int(value: Any, *, label: str) -> int:
    if _number_kind(value) != "i" or int(value) <= 0:
        raise ValueError(f"{label} must be a positive integer, got {value!r}")
    return int(value)


def requires_ring_preflight(kind, tensor, ranked, allgather_model, reducescatter_model, *, plan=None):
    # Both empty and transmitting ranked operands take the same preflight. A
    # scalar zero on AG/RS is not an empty ring: it is an invalid transfer.
    return ranked is not None


_UNSET_TENSOR_BYTES = object()


def normalize_rank_tensor_bytes(payload) -> tuple[tuple[int, ...], ...]:
    if not _sequence(payload) or not payload:
        raise ValueError("rank_tensor_bytes must be a nonempty rank-by-tensor sequence")
    rows = payload if _sequence(payload[0]) else [(b,) for b in payload]
    width = len(rows[0])
    result = []
    for row in rows:
        if not _sequence(row) or not width or len(row) != width:
            raise ValueError("rank_tensor_bytes requires rectangular, nonempty tensor rows")
        if any(_number_kind(b) != "i" or not 0 <= int(b) <= MAX_FLOW_BYTES for b in row):
            raise ValueError("rank_tensor_bytes requires exact non-negative integers within the unsigned 64-bit flow size")
        result.append(tuple(map(int, row)))
    return tuple(result)


def validate_rank_tensor_bytes(payload, kind, allgather_model, reducescatter_model, nchannels,
                               participants=None, *, tensor_bytes=None, plan=None):
    if tensor_bytes is not None or plan is not None:
        raise ValueError("rank_tensor_bytes is mutually exclusive with tensor_bytes and plan")
    if not is_ag_rs_ring(kind, allgather_model, reducescatter_model):
        raise ValueError("rank_tensor_bytes requires nccl_ring allgather or reducescatter")
    if _number_kind(nchannels) != "i" or int(nchannels) < 1:
        raise ValueError(f"collective.nchannels must be a positive integer, got {nchannels!r}")
    if participants is not None and _sequence(payload) and payload and len(payload) != participants:
        raise ValueError(f"rank_tensor_bytes has {len(payload)} entries for {participants} participants")
    sizes = normalize_rank_tensor_bytes(payload)
    if grouped_allgather_bytes(kind, None, sizes) is not None:
        from .allgather_plan import validate_group_limits
        validate_group_limits(len(sizes[0]), nchannels)
    return sizes


def validate_operand(tensor, ranked, plan, *, kind=None):
    # Older plan specs carry a scalar zero as a sentinel, not a second operand.
    if kind == "plan" and plan is not None and ranked is None and _number_kind(tensor) and tensor == 0:
        return
    count = sum(value is not None for value in (tensor, ranked, plan))
    if count == 0:
        raise ValueError("missing operand: tensor_bytes must be provided when rank_tensor_bytes and plan are absent")
    if count > 1:
        raise ValueError("scalar/grouped tensor_bytes, rank_tensor_bytes and plan are mutually exclusive")


def validate_scalar_transfer(payload, kind):
    if payload == 0 and kind != "alltoall":
        raise ValueError(f"tensor_bytes=0 is defined only for alltoall, not {kind}")


def validate_tensor_bytes(payload, kind, allgather_model, alltoall_model, nchannels, participants=None,
                          *, reducescatter_model=None, for_execution=True):
    """Return canonical bytes after checking the payload against the selected schedule."""
    payload = normalize_tensor_bytes(payload)
    if for_execution:
        validate_scalar_transfer(payload, kind)
    if is_byte_matrix(payload):
        validate_all_to_allv(payload, participants)
        validate_all_to_allv_schedule(kind, alltoall_model)
    elif is_byte_vector(payload):
        if not is_ag_rs_ring(kind, allgather_model, reducescatter_model) or (len(payload) > 1 and kind != "allgather"):
            raise ValueError("a byte vector requires nccl_ring allgather or singleton nccl_ring reducescatter")
        if len(payload) > 1:
            from .allgather_plan import validate_group_limits
            validate_group_limits(len(payload), nchannels)
    if is_ag_rs_ring(kind, allgather_model, reducescatter_model) and not (is_byte_vector(payload) and len(payload) > 1):
        scalar = payload[0] if is_byte_vector(payload) else payload
        if _number_kind(scalar) != "i":
            raise ValueError(f"collective.tensor_bytes for nccl_ring must be an integer byte count, got {scalar!r}")
        if _number_kind(nchannels) != "i" or int(nchannels) < 1:
            raise ValueError(f"collective.nchannels must be a positive integer, got {nchannels!r}")
    return payload


def parse_participant_ranks(items: Sequence[int | str]) -> tuple[int, ...]:
    def parse_rank(item):
        if type(item) is str and re.fullmatch(r"[+-]?\d+", item):
            return int(item, 10)
        if _number_kind(item) == "i":
            return int(item)
        raise ValueError(f"collective.participant_ranks requires integer IDs or decimal integer strings, got {item!r}")

    # The matrix rows follow this order, which a mapping, a set or a bare string does not define.
    if not isinstance(items, (list, tuple)):
        raise ValueError(f"collective.participant_ranks must be a list of rank IDs, got {items!r}")
    ranks = tuple(parse_rank(item) for item in items)
    if len(ranks) != len(set(ranks)):
        raise ValueError(f"collective.participant_ranks must not contain duplicates: {ranks}")
    return ranks


def participant_group(raw, *, nodes: int, tensor_bytes) -> tuple[int, ...]:
    """The explicit participant group in matrix row order, or () when the domain's own groups apply.

    A byte matrix may name a single rank; a scalar collective needs two.
    """
    ranks = parse_participant_ranks(raw)
    if ranks:
        if len(ranks) < 2 and not is_byte_matrix(tensor_bytes):
            raise ValueError("collective.participant_ranks must contain at least 2 ranks")
        if any(rank < 0 or rank >= nodes for rank in ranks):
            raise ValueError(f"collective.participant_ranks must be within [0, {nodes - 1}], got {ranks}")
    return ranks


@dataclass(frozen=True)
class ClusterConfig:
    servers: int
    gpus_per_server: int

    def __post_init__(self) -> None:
        for name in ("servers", "gpus_per_server"):
            value = getattr(self, name)
            if type(value) is not int and _number_kind(value) == "i":
                object.__setattr__(self, name, int(value))


@dataclass(frozen=True)
class ParallelismConfig:
    tp: int = 1
    cp: int = 1
    dp: int = 1
    ep: int = 1

    def __post_init__(self) -> None:
        for name in ("tp", "cp", "dp", "ep"):
            value = getattr(self, name)
            if type(value) is not int and _number_kind(value) == "i":
                object.__setattr__(self, name, int(value))


def _valid_dims(dims):
    return _sequence(dims) and bool(dims) and all(d in PLACEMENT_DIMS for d in dims)


def _domain_size(domain_dims, dim_sizes):
    return prod(_require_positive_int(dim_sizes[d], label=d.lower()) for d in unique_dims(domain_dims))


def _ranked_profile_layout_fits(parallelism, gpus_per_server, *, servers=..., collective=None):
    """Check layout and row cardinality without materializing any domain group."""
    dim_sizes = {d: getattr(parallelism, d.lower()) for d in PLACEMENT_DIMS}
    if any(_number_kind(v) != "i" or int(v) <= 0 for v in (*dim_sizes.values(), gpus_per_server)):
        return False
    nodes = prod(map(int, dim_sizes.values()))
    width = int(gpus_per_server)
    if nodes > INT32_MAX or nodes % width != 0 or width % int(parallelism.tp) != 0:
        return False
    if servers is not ... and (_number_kind(servers) != "i" or nodes != int(servers) * width):
        return False
    if collective is None or collective.rank_tensor_bytes is None:
        return True
    rows = collective.rank_tensor_bytes
    dims, order = collective.domain_dims, collective.placement_order
    if (not _sequence(rows) or not rows
            or not _valid_dims(dims) or len(unique_dims(dims)) != len(dims)
            or not _valid_dims(order) or len(unique_dims(order)) != len(order)):
        return False
    ranks = collective.participant_ranks
    if ranks is not None:
        try:
            parsed = participant_group(ranks, nodes=nodes, tensor_bytes=None)
        except ValueError:
            return False
        return bool(parsed) and len(rows) == len(parsed)
    return len(rows) == _domain_size(dims, dim_sizes)


@dataclass(frozen=True)
class TopologyConfig:
    kind: TopologyType = "rail"
    spines: int = 8
    servers_per_tor: int = 16
    paths: int = 8
    podsize: int = 0
    tor_down: int = 16
    tor_up: int = 0
    fattree_oversub: int = 1
    latency_ns: int = 800
    switch_latency_ns: int = 800


@dataclass(frozen=True)
class CollectiveConfig:
    kind: CollectiveType = "allreduce"
    # Meaning of tensor_bytes depends on the collective kind:
    #
    #   allreduce:     total tensor size T (bytes). Each rank holds T bytes before and
    #                  after the operation. Ring traffic per rank ≈ 2*(n-1)/n * T.
    #
    #   allgather:     per-rank INPUT size x (bytes). Each rank contributes x bytes;
    #                  after the operation every rank holds x*n bytes.
    #                  Ring traffic per rank = (n-1)*x. An ordered vector gives the per-rank
    #                  bytes for each tensor of one nccl_ring all-gather group.
    #
    #   reducescatter: per-rank OUTPUT size x (bytes). Each rank starts with x*n bytes;
    #                  after the operation every rank holds x bytes (its reduced shard).
    #                  Ring traffic per rank = (n-1)*x.
    #
    #   alltoall:      total outgoing data per rank T (bytes), sent evenly to all n peers.
    #                  Or a square matrix of exact bytes indexed by source and destination
    #                  in participant_ranks order (first domain dim varies fastest for implicit groups).
    #                  Matrices require nccl_pairwise and carry no self traffic.
    #
    #   p2p / t2g:     direct transfer size (bytes).
    tensor_bytes: int | float | Sequence[int] | Sequence[Sequence[int]] | None = _UNSET_TENSOR_BYTES
    # Must be explicitly provided by users because it defines communication scope.
    domain_dims: Optional[Tuple[str, ...]] = None
    # Must be explicitly provided by users because it defines rank/layout mapping.
    placement_order: Optional[Tuple[str, ...]] = None
    exclude_intra_server: bool = True
    use_triggers: bool = True
    allreduce_model: str = "nccl_ring"
    allgather_model: str = "nccl_ring"
    reducescatter_model: str = "nccl_ring"
    alltoall_model: str = "nccl_pairwise"
    alltoall_channels: int = 8
    alltoall_chunk_bytes: int = 8_000_000   # 8 MB; matches medium-message NCCL tuning
    alltoall_chunk_inflight_per_peer: int = 2
    nchannels: int = 8   # NCCL H800 rail default: 8 independent ring channels (nccl_ring only; ring_steps ignores this)
    # p2p selector within each domain group.
    p2p_src_index: int = 0
    p2p_dst_index: int = 1
    p2p_direction: str = "0->1"
    # Optional override for network/intra combine rule at collective-algorithm level.
    # If unset, predictor chooses by algorithm semantics.
    intra_server_combine_rule: Optional[CombineRule] = None
    # Optional explicit participant ranks in global rank space.
    # When set, runner will simulate this specific communication group instead of
    # enumerating all domain groups.
    participant_ranks: Optional[Tuple[int, ...]] = None
    plan: Optional[Dict[str, Any]] = None
    local_parameters: Optional[Dict[str, Any]] = None
    # In participant order: input shards for AllGather, reduced output shards for ReduceScatter.
    rank_tensor_bytes: Optional[tuple[tuple[int, ...], ...]] = None

    def __post_init__(self) -> None:
        tensor = self.tensor_bytes
        if tensor is _UNSET_TENSOR_BYTES:
            tensor = 1 << 20 if self.rank_tensor_bytes is None and self.plan is None else None
        validate_operand(tensor, self.rank_tensor_bytes, self.plan, kind=self.kind)
        if self.rank_tensor_bytes is not None:
            sizes = validate_rank_tensor_bytes(self.rank_tensor_bytes, self.kind, self.allgather_model,
                                              self.reducescatter_model, self.nchannels, tensor_bytes=tensor, plan=self.plan)
            object.__setattr__(self, "rank_tensor_bytes", sizes)
        elif tensor is not None:
            tensor = normalize_tensor_bytes(tensor)
        object.__setattr__(self, "tensor_bytes", tensor)
        if _number_kind(self.nchannels) == "i":
            object.__setattr__(self, "nchannels", int(self.nchannels))
        if self.participant_ranks is not None:
            object.__setattr__(self, "participant_ranks", parse_participant_ranks(self.participant_ranks))
        for name in ("domain_dims", "placement_order"):
            value = getattr(self, name)
            if value is None:
                continue
            if self.rank_tensor_bytes is not None:
                if not _valid_dims(value):
                    raise ValueError(f"collective.{name} must be non-empty with dimensions from {PLACEMENT_DIMS}")
                dims = tuple(value)
                if len(set(dims)) != len(dims):
                    raise ValueError(f"collective.{name} must not contain duplicates")
            else:
                dims = unique_dims(value)
            object.__setattr__(self, name, dims)

    def validate_payload(self, parallelism):
        if self.participant_ranks == ():
            raise ValueError("collective.participant_ranks must not be empty when provided")
        participants = None
        if self.rank_tensor_bytes is not None or is_byte_matrix(self.tensor_bytes):
            if self.participant_ranks is not None:
                participants = len(self.participant_ranks)
            else:
                if not self.domain_dims:
                    raise ValueError("collective.domain_dims must be explicitly provided and non-empty")
                sizes = {key.upper(): size for key, size in asdict(parallelism).items()}
                if any(d not in sizes for d in self.domain_dims):
                    raise ValueError(f"invalid domain dimension in {self.domain_dims}")
                if self.rank_tensor_bytes is not None:
                    if len(set(self.domain_dims)) != len(self.domain_dims):
                        raise ValueError("collective.domain_dims must not contain duplicates")
                    participants = _domain_size(self.domain_dims, sizes)
                else:
                    participants = prod(int(sizes[d]) if _number_kind(sizes[d]) == "i" else sizes[d]
                                        for d in self.domain_dims)
        if self.rank_tensor_bytes is not None:
            validate_rank_tensor_bytes(self.rank_tensor_bytes, self.kind, self.allgather_model,
                                       self.reducescatter_model, self.nchannels, participants,
                                       tensor_bytes=self.tensor_bytes, plan=self.plan)
            return
        if self.plan is not None:
            return
        # As in legacy runner specs, an explicit scalar zero can be serialized;
        # pricing and runner binding reject it where no empty transfer is defined.
        validate_tensor_bytes(self.tensor_bytes, self.kind, self.allgather_model, self.alltoall_model,
                              self.nchannels, participants, reducescatter_model=self.reducescatter_model,
                              for_execution=False)


@dataclass(frozen=True)
class NetworkConfig:
    # Per-link bandwidth in Mbps. Default 400_000 = 400 Gbps (one 400G NIC port).
    # Set to 800_000 for 800G, 200_000 for 200G, etc.
    linkspeed_mbps: int = 400_000
    mtu: int = 9216              # MTU in bytes (jumbo frames; used for switch queue sizing)
    q: int = 64                  # switch queue depth in packets (≈ 1.2x BDP at 400G/mtu=9216/RTT≈9.6μs)
    cwnd: Optional[int] = None   # congestion window in packets; None = auto-derive from linkspeed
    # NIC a server sends a cross-server flow through: with "sender_gpu" the sending GPU's own,
    # with "receiver_gpu" the one with the receiving GPU's index, so both ends are on one rail.
    rail_selection: str = "sender_gpu"
    queue_type: str = "composite"

    def __post_init__(self) -> None:
        # The window below is derived from the speed, so the speed is checked first.
        if type(self.linkspeed_mbps) is not int:
            raise ValueError(f"network.linkspeed_mbps must be an integer, got {self.linkspeed_mbps!r}")
        if self.cwnd is None:
            # BDP-based: cwnd ≈ linkspeed × RTT / (packet_size × 8), calibrated to
            # mtu=9216, RTT≈9.6μs (2-hop rail).  Gives 100G→16, 200G→32, 400G→64, 800G→128.
            object.__setattr__(self, "cwnd", max(8, self.linkspeed_mbps // 6250))


@dataclass(frozen=True)
class RunnerConfig:
    end_us: int = 20_000_000
    seed: int = 1
    build: bool = False
    progress: bool = False
    print_args: bool = False
    stop_on_finished: bool = False
    heartbeat_s: int = 5
    out_dir: str = ""


@dataclass(frozen=True)
class IntraServerConfig:
    model: IntraServerModel = "legacy_fabric"  # legacy_fabric | ignore | nvlink_analytic
    # Single-direction (one-way) NVLink bandwidth in GB/s.
    nvlink_one_way_bw_GBps: float = 450.0
    nvlink_latency_us: float = 0.5
    nvlink_efficiency: float = 0.8
    nvlink_allreduce_launch_overhead_us: float = 50.0
    nvlink_alltoall_launch_overhead_us: float = 0.0


@dataclass(frozen=True)
class Scenario:
    """Full collective simulation scenario.

    For a named ``scenario_profile``, ``ring_tuning_record`` and
    ``overridden_hardware_fields`` are derived automatically from the profile
    stock and cleared when detaching via ``dataclasses.replace(sc, scenario_profile=None)``.
    Because Python 3.10 ``dataclasses.replace`` populates omitted ``init=True``
    fields via ``getattr(sc, name)``, passing the same derived record object
    back into ``replace(sc, scenario_profile=None, ring_tuning_record=sc.ring_tuning_record)``
    is indistinguishable from omitting ``ring_tuning_record``; to retain a
    derived tuning record while detaching a profile, pass a copy (e.g.
    ``dict(sc.ring_tuning_record)`` or ``copy_ring_tuning_record(sc.ring_tuning_record)``)
    or construct ``Scenario(..., scenario_profile=None)`` directly.
    """

    cluster: ClusterConfig
    parallelism: ParallelismConfig = field(default_factory=ParallelismConfig)
    topology: TopologyConfig = field(default_factory=TopologyConfig)
    collective: CollectiveConfig = field(default_factory=CollectiveConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    runner: RunnerConfig = field(default_factory=RunnerConfig)
    intra_server: IntraServerConfig = field(default_factory=IntraServerConfig)

    ring_tuning_record: Optional[dict] = None
    overridden_hardware_fields: tuple[str, ...] = ()
    scenario_profile: Optional[str] = None
    _derived_record_ref: Optional[dict] = field(default=None, repr=False, compare=False, kw_only=True)
    _derived_overrides_ref: Optional[tuple[str, ...]] = field(default=None, repr=False, compare=False, kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_profile_is_builtin", None)
        object.__setattr__(self, "_profile_stock", None)
        if self.scenario_profile is not None:
            ranked = self.collective.rank_tensor_bytes is not None
            if (_ranked_profile_layout_fits(self.parallelism, self.cluster.gpus_per_server,
                                            servers=self.cluster.servers, collective=self.collective)
                    if ranked else self.cluster.servers > 0):
                from .scenario_profiles import (
                    _get_raw_scenario_profile_builder,
                    is_builtin_scenario_profile,
                    resolve_ring_tuning_record,
                )

                is_builtin = is_builtin_scenario_profile(self.scenario_profile)
                lookup_key = _stock_lookup_key(
                    self.scenario_profile,
                    self.cluster.servers,
                    self.collective,
                    self.parallelism,
                )
                active = _active_stock_profiles()
                if lookup_key in active:
                    # Only stock hardware is needed for the outer scenario's width check and diff.
                    object.__setattr__(self, "ring_tuning_record", None)
                    object.__setattr__(self, "overridden_hardware_fields", ())
                    object.__setattr__(self, "_derived_record_ref", None)
                    object.__setattr__(self, "_derived_overrides_ref", ())
                    object.__setattr__(self, "_profile_is_builtin", is_builtin)
                    object.__setattr__(self, "_profile_stock", stock_hardware_snapshot(self))
                    return
                active.add(lookup_key)
                try:
                    stock = _get_raw_scenario_profile_builder(self.scenario_profile)(
                        servers=self.cluster.servers,
                        collective=self.collective,
                        parallelism=self.parallelism,
                    )
                finally:
                    active.discard(lookup_key)
                if stock.cluster.gpus_per_server != self.cluster.gpus_per_server:
                    raise ValueError(
                        f"scenario profile {self.scenario_profile!r} describes servers with "
                        f"{stock.cluster.gpus_per_server} GPUs; the cluster has {self.cluster.gpus_per_server}"
                    )
                copied_record = copy_ring_tuning_record(resolve_ring_tuning_record(
                    self.scenario_profile, gpus_per_server=self.cluster.gpus_per_server,
                    collective=self.collective, parallelism=self.parallelism,
                ))
                overrides = diff_hardware_fields(
                    topology=self.topology,
                    network=self.network,
                    intra_server=self.intra_server,
                    stock_topology=stock.topology,
                    stock_network=stock.network,
                    stock_intra_server=stock.intra_server,
                )
                object.__setattr__(self, "ring_tuning_record", copied_record)
                object.__setattr__(self, "overridden_hardware_fields", overrides)
                object.__setattr__(self, "_derived_record_ref", copied_record)
                object.__setattr__(self, "_derived_overrides_ref", overrides)
                object.__setattr__(self, "_profile_is_builtin", is_builtin)
                object.__setattr__(self, "_profile_stock", stock_hardware_snapshot(stock))
                return
            object.__setattr__(self, "_derived_record_ref", None)
            object.__setattr__(self, "_derived_overrides_ref", None)
            if self.ring_tuning_record is not None:
                object.__setattr__(self, "ring_tuning_record", copy_ring_tuning_record(self.ring_tuning_record))
            object.__setattr__(self, "overridden_hardware_fields", tuple(self.overridden_hardware_fields))
            return

        if self._derived_record_ref is not None and self.ring_tuning_record is self._derived_record_ref:
            object.__setattr__(self, "ring_tuning_record", None)
        elif self.ring_tuning_record is not None:
            object.__setattr__(self, "ring_tuning_record", copy_ring_tuning_record(self.ring_tuning_record))
        if self._derived_overrides_ref is not None and self.overridden_hardware_fields is self._derived_overrides_ref:
            object.__setattr__(self, "overridden_hardware_fields", ())
        else:
            object.__setattr__(self, "overridden_hardware_fields", tuple(self.overridden_hardware_fields))
        object.__setattr__(self, "_derived_record_ref", None)
        object.__setattr__(self, "_derived_overrides_ref", None)

    def __setstate__(self, state: Dict[str, Any]) -> None:
        migrated = dict(state)
        if "_ring_tuning_record" in migrated and "ring_tuning_record" not in migrated:
            raw_rec = migrated.pop("_ring_tuning_record", None)
            raw_ov = migrated.pop("_overridden_hardware_fields", ())
            migrated.pop("_explicit_ring_tuning_record", None)
            migrated.pop("_explicit_overridden_hardware_fields", None)
            rec = copy_ring_tuning_record(raw_rec)
            ov = tuple(raw_ov or ())
            migrated["ring_tuning_record"] = rec
            migrated["overridden_hardware_fields"] = ov
            if migrated.get("scenario_profile") is not None and migrated.get("_profile_stock") is not None:
                migrated["_derived_record_ref"] = rec
                migrated["_derived_overrides_ref"] = ov
            else:
                migrated["_derived_record_ref"] = None
                migrated["_derived_overrides_ref"] = None
        else:
            migrated.setdefault("ring_tuning_record", None)
            migrated.setdefault("overridden_hardware_fields", ())
            migrated.setdefault("scenario_profile", None)
            migrated.setdefault("_derived_record_ref", None)
            migrated.setdefault("_derived_overrides_ref", None)
        migrated.setdefault("_profile_is_builtin", None)
        migrated.setdefault("_profile_stock", None)
        for key, val in migrated.items():
            object.__setattr__(self, key, val)

    def allgather_group_diagnostics(self):
        c = self.collective
        grouped = grouped_allgather_bytes(c.kind, c.tensor_bytes, c.rank_tensor_bytes)
        record = self.ring_tuning_record
        if (c.rank_tensor_bytes is not None and grouped is not None and record is not None
                and is_ag_rs_ring(c.kind, c.allgather_model, c.reducescatter_model)
                and _number_kind(c.nchannels) == "i" and int(c.nchannels) >= 1
                and _ranked_profile_layout_fits(self.parallelism, self.cluster.gpus_per_server,
                                               servers=self.cluster.servers, collective=c)):
            from .allgather_plan import validate_group_limits
            from .ranked_ring_plan import effective_uniform_grouped_record, groups_are_cross_server

            # Diagnostics can be queried before validate(). Don't plan an invalid communicator.
            try:
                validate_group_limits(len(grouped), int(c.nchannels))
                dim_sizes = {d: int(getattr(self.parallelism, d.lower())) for d in PLACEMENT_DIMS}
                validate_placement_order(c.placement_order, dim_sizes)
                servers, gpus = int(self.cluster.servers), int(self.cluster.gpus_per_server)
                ranks = participant_group(c.participant_ranks or (), tensor_bytes=None,
                                          nodes=servers * gpus)
                cross_server = groups_are_cross_server(gpus, servers=servers, participant_ranks=ranks,
                    placement_order=c.placement_order, domain_dims=c.domain_dims, dim_sizes=dim_sizes)
                record = effective_uniform_grouped_record(grouped, len(c.rank_tensor_bytes), int(c.nchannels),
                                                          record, cross_server=cross_server)
            except ValueError:
                pass
        from .scenario_profiles import grouped_profile
        return group_diagnostics(grouped, record, self.overridden_hardware_fields, grouped_profile(self))

    def validate(self) -> None:
        c = self.collective
        check_ring = requires_ring_preflight(c.kind, c.tensor_bytes, c.rank_tensor_bytes,
                                             c.allgather_model, c.reducescatter_model)
        if check_ring:
            for section in (self.parallelism, self.cluster):
                for dim in fields(section):
                    _require_positive_int(getattr(section, dim.name), label=dim.name)
            nodes = prod(int(getattr(self.parallelism, dim)) for dim in ("tp", "cp", "dp", "ep"))
            expected_nodes = int(self.cluster.servers) * int(self.cluster.gpus_per_server)
        else:
            nodes = self.parallelism.tp * self.parallelism.cp * self.parallelism.dp * self.parallelism.ep
            expected_nodes = self.cluster.servers * self.cluster.gpus_per_server
        if nodes != expected_nodes:
            raise ValueError(
                f"nodes mismatch: tp*cp*dp*ep={nodes} but servers*gpus_per_server={expected_nodes}"
            )
        if self.collective.plan is not None:
            validate_collective_plan(self.collective.plan)
            validate_operand(c.tensor_bytes, c.rank_tensor_bytes, c.plan, kind=c.kind)
            if c.kind != "plan" or c.participant_ranks is not None:
                raise ValueError("Plan must not contain scalar payload or participant override")
            if (self.cluster != ClusterConfig(2, 8) or self.parallelism != ParallelismConfig(tp=8, dp=2)
                    or tuple(self.collective.placement_order or ()) != ("TP", "DP")):
                raise ValueError("Step plan requires the frozen two-node TP8/DP2 layout")
            if self.collective.intra_server_combine_rule != "sum" or not self.collective.use_triggers:
                raise ValueError("Step plan requires sum/no-overlap and group-local triggers")
            if self.collective.local_parameters is None:
                raise ValueError("Step plan requires measured local/remainder parameters")
            for selector in (self.collective.allreduce_model, self.collective.allgather_model,
                             self.collective.reducescatter_model):
                if selector not in ("ring_steps", "nccl_ring"):
                    raise ValueError("Unsupported frozen Step collective algorithm")
            if type(self.collective.nchannels) is not int or self.collective.nchannels <= 0:
                raise ValueError("Step channels must be positive")
        elif self.collective.kind == "plan":
            raise ValueError("collective.kind='plan' requires collective.plan")
        if self.cluster.gpus_per_server % self.parallelism.tp != 0:
            raise ValueError("gpus_per_server must be divisible by tp")
        if self.topology.kind not in SUPPORTED_TOPOLOGY_KINDS:
            raise ValueError(
                f"unsupported topology.kind={self.topology.kind!r}; "
                f"supported={SUPPORTED_TOPOLOGY_KINDS}"
            )
        validate_link_delays(self.topology.kind, latency_ns=self.topology.latency_ns,
                             switch_latency_ns=self.topology.switch_latency_ns)
        # Callers pass these as given and the native options require integer text.
        for section, names in (("topology", ("spines", "servers_per_tor", "paths", "podsize", "tor_down",
                                              "tor_up", "fattree_oversub")),
                               ("network", ("mtu", "q", "cwnd"))):
            for name in names:
                value = getattr(getattr(self, section), name)
                if type(value) is not int:
                    raise ValueError(f"{section}.{name} must be an integer, got {value!r}")
        if self.intra_server.model not in ("legacy_fabric", "ignore", "nvlink_analytic"):
            raise ValueError("intra_server.model must be one of legacy_fabric|ignore|nvlink_analytic")
        validate_rail_selection(self.network.rail_selection)
        if self.collective.intra_server_combine_rule is not None and self.collective.intra_server_combine_rule not in (
            "max",
            "sum",
            "phase",
        ):
            raise ValueError("collective.intra_server_combine_rule must be one of max|sum|phase")
        if self.collective.kind == "p2p":
            if self.collective.p2p_direction not in ("0->1", "1->0", "bidir"):
                raise ValueError("collective.p2p_direction must be one of: 0->1 | 1->0 | bidir")
            if self.collective.p2p_src_index < 0:
                raise ValueError("collective.p2p_src_index must be >= 0")
            if self.collective.p2p_dst_index < 0:
                raise ValueError("collective.p2p_dst_index must be >= 0")
            if self.collective.p2p_src_index == self.collective.p2p_dst_index:
                raise ValueError("collective.p2p_src_index and collective.p2p_dst_index must differ")
        if self.collective.participant_ranks is not None:
            participant_group(self.collective.participant_ranks, nodes=expected_nodes,
                              tensor_bytes=self.collective.tensor_bytes)
        if (
            self.collective.kind == "allgather"
            and self.collective.allgather_model in ("hierarchical", "hierarchical_ring")
            and self.collective.intra_server_combine_rule not in ("sum", None)
        ):
            raise ValueError(
                "for allgather with allgather_model='hierarchical'/'hierarchical_ring', "
                "collective.intra_server_combine_rule must be 'sum' (or unset)"
            )
        if (
            self.collective.kind == "reducescatter"
            and self.collective.reducescatter_model in ("hierarchical", "hierarchical_ring")
            and self.collective.intra_server_combine_rule not in ("sum", None)
        ):
            raise ValueError(
                "for reducescatter with reducescatter_model='hierarchical'/'hierarchical_ring', "
                "collective.intra_server_combine_rule must be 'sum' (or unset)"
            )
        if not self.collective.domain_dims:
            raise ValueError("collective.domain_dims must be explicitly provided and non-empty")
        if not self.collective.placement_order:
            raise ValueError("collective.placement_order must be explicitly provided and non-empty")
        _VALID_DIMS = {"TP", "CP", "DP", "EP"}
        for d in self.collective.placement_order:
            if d not in _VALID_DIMS:
                raise ValueError(
                    f"invalid dimension {d!r} in placement_order; must be one of {sorted(_VALID_DIMS)}"
                )
        for d in self.collective.domain_dims:
            if d not in _VALID_DIMS:
                raise ValueError(
                    f"invalid dimension {d!r} in domain_dims; must be one of {sorted(_VALID_DIMS)}"
                )
        _dim_sizes = {"TP": self.parallelism.tp, "CP": self.parallelism.cp,
                       "DP": self.parallelism.dp, "EP": self.parallelism.ep}
        self.collective.validate_payload(self.parallelism)
        if is_byte_matrix(self.collective.tensor_bytes):
            if self.intra_server.model == "legacy_fabric" and not self.collective.exclude_intra_server:
                raise ValueError("all-to-allv with legacy_fabric requires exclude_intra_server=True: "
                                 "the matrix schedule sends only cross-server flows")
        validate_placement_order(self.collective.placement_order, _dim_sizes)
        if self.intra_server.model == "nvlink_analytic":
            if not bool(self.collective.exclude_intra_server):
                raise ValueError(
                    "when intra_server.model='nvlink_analytic', collective.exclude_intra_server must be True"
                )
            for name in ("nvlink_one_way_bw_GBps", "nvlink_latency_us", "nvlink_efficiency",
                         "nvlink_allreduce_launch_overhead_us", "nvlink_alltoall_launch_overhead_us"):
                value = getattr(self.intra_server, name)
                # The bound also rejects NaN, infinity and an integer beyond float range.
                if not (type(value) in (int, float) and abs(value) <= sys.float_info.max):
                    raise ValueError(f"intra_server.{name} must be a finite number, got {value!r}")
            if not self.intra_server.nvlink_one_way_bw_GBps > 0:
                raise ValueError(
                    "intra_server.nvlink_one_way_bw_GBps must be finite and > 0 (one-way bandwidth, GB/s)")
            if not self.intra_server.nvlink_latency_us >= 0:
                raise ValueError("intra_server.nvlink_latency_us must be finite and >= 0")
            if not (0 < self.intra_server.nvlink_efficiency <= 1):
                raise ValueError("intra_server.nvlink_efficiency must be in (0, 1]")
            if self.intra_server.nvlink_allreduce_launch_overhead_us < 0:
                raise ValueError(
                    "intra_server.nvlink_allreduce_launch_overhead_us must be >= 0"
                )
            if self.intra_server.nvlink_alltoall_launch_overhead_us < 0:
                raise ValueError(
                    "intra_server.nvlink_alltoall_launch_overhead_us must be >= 0"
                )

        if check_ring:
            hop = None if self.intra_server.model != "nvlink_analytic" else (
                self.intra_server.nvlink_latency_us,
                self.intra_server.nvlink_one_way_bw_GBps * self.intra_server.nvlink_efficiency)
            validate_ring_run(self.topology, self.network, nodes=nodes, end_us=self.runner.end_us,
                              heartbeat_s=self.runner.heartbeat_s,
                              servers=self.cluster.servers, gpus_per_server=self.cluster.gpus_per_server,
                              collective=c, op=c.kind, rows=c.rank_tensor_bytes, dim_sizes=_dim_sizes,
                              nvlink_hop=hop, record=self.ring_tuning_record)

    def to_runner_spec(self) -> Dict[str, Any]:
        self.validate()

        def count(value):
            return int(value) if _number_kind(value) == "i" else value

        servers = count(self.cluster.servers)
        gpus = count(self.cluster.gpus_per_server)
        diagnostics = self.allgather_group_diagnostics()
        active_ring_record = (
            self.ring_tuning_record is not None
            and is_ag_rs_ring(self.collective.kind, self.collective.allgather_model, self.collective.reducescatter_model)
        )
        profile_meta: Dict[str, Any] = {}
        if self.scenario_profile is not None:
            is_builtin = bool(getattr(self, "_profile_is_builtin", False))
            profile_meta["scenario_profile"] = self.scenario_profile
            profile_meta["scenario_profile_is_builtin"] = is_builtin
            if not is_builtin and getattr(self, "_profile_stock", None) is not None:
                profile_meta["scenario_profile_stock"] = deepcopy(self._profile_stock)
            if (
                diagnostics
                and self.intra_server.model == "nvlink_analytic"
                and any(
                    k in self.overridden_hardware_fields
                    for k in ("intra_server.nvlink_one_way_bw_GBps", "intra_server.nvlink_efficiency")
                )
            ):
                profile_meta["scenario_profile_exported_nvlink_bw_GBps"] = float(
                    self.intra_server.nvlink_one_way_bw_GBps * self.intra_server.nvlink_efficiency
                )
        elif diagnostics or active_ring_record:
            # Explicit null distinguishes an intentionally anonymous spec from a legacy profile-less export.
            profile_meta["scenario_profile"] = None
        tensor = self.collective.tensor_bytes
        if self.collective.rank_tensor_bytes is not None:
            payload = {"rank_tensor_bytes": [list(row) for row in self.collective.rank_tensor_bytes]}
        elif self.collective.plan is not None and tensor is None:
            payload = {}
        else:
            payload = {"tensor_bytes": ([list(row) for row in tensor] if is_byte_matrix(tensor) else
                                        list(tensor) if is_byte_vector(tensor) else tensor)}
        # htsim_runner.py reads `seed` from top-level spec["seed"] (primary path).
        return {
            **profile_meta,
            "seed": self.runner.seed,
            "topology": {
                "type": self.topology.kind,
                "spines": self.topology.spines,
                "servers_per_tor": self.topology.servers_per_tor,
                "podsize": self.topology.podsize,
                "tor_down": self.topology.tor_down,
                "tor_up": self.topology.tor_up,
                "oversub": self.topology.fattree_oversub,
                # A validated delay is a whole number of nanoseconds, written as that integer.
                "latency_ns": int(self.topology.latency_ns),
                "switch_latency_ns": int(self.topology.switch_latency_ns),
            },
            # htsim_runner reads nodes/servers/gpus_per_server from job.* (primary path).
            "job": {
                "nodes": count(servers * gpus),
                "servers": servers,
                "gpus_per_server": gpus,
            },
            # htsim_runner reads tp/cp/dp/ep from parallel.* (primary path).
            "parallel": {name: count(size) for name, size in asdict(self.parallelism).items()},
            # htsim_runner reads collective params from collective.* (primary path).
            "collective": {
                **({"plan": self.collective.plan} if self.collective.plan is not None else {}),
                "type": self.collective.kind,
                **payload,
                **({"ring_tuning_record": copy_ring_tuning_record(self.ring_tuning_record, json_ready=True)}
                   if diagnostics or active_ring_record else {}),
                **diagnostics,
                "domain_dims": list(self.collective.domain_dims or ()),
                "placement_order": list(self.collective.placement_order or ()),
                "exclude_intra_server": self.collective.exclude_intra_server,
                "use_triggers": self.collective.use_triggers,
                "allreduce_model": self.collective.allreduce_model,
                "allgather_model": self.collective.allgather_model,
                "reducescatter_model": self.collective.reducescatter_model,
                "alltoall_model": self.collective.alltoall_model,
                "alltoall_channels": self.collective.alltoall_channels,
                "alltoall_chunk_bytes": self.collective.alltoall_chunk_bytes,
                "alltoall_chunk_inflight_per_peer": self.collective.alltoall_chunk_inflight_per_peer,
                "nchannels": self.collective.nchannels,
                "src_index": self.collective.p2p_src_index,
                "dst_index": self.collective.p2p_dst_index,
                "direction": self.collective.p2p_direction,
                "participant_ranks": list(self.collective.participant_ranks or ()),
            },
            "network": asdict(self.network),
            # htsim_runner times the intra-server hops of cross-server nccl_ring
            # allgather/reducescatter from this NVLink model. An integer term is written
            # as the float it stands for, so one value gives one runner spec.
            **({"intra_server": {
                "nvlink_latency_us": float(self.intra_server.nvlink_latency_us),
                "nvlink_bw_GBps": float(self.intra_server.nvlink_one_way_bw_GBps * self.intra_server.nvlink_efficiency),
            }} if self.intra_server.model == "nvlink_analytic" else {}),
            "sim": {"end_us": self.runner.end_us},
            "runner": {
                "build": self.runner.build,
                "progress": self.runner.progress,
                "print_args": self.runner.print_args,
                "stop_on_finished": self.runner.stop_on_finished,
                "heartbeat_s": self.runner.heartbeat_s,
                "paths": self.topology.paths,
                "out_dir": self.runner.out_dir,
            },
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "Scenario":
        collective_raw = dict(data.get("collective", {}))
        # Enforce explicit declaration to avoid accidental semantic drift.
        if "domain_dims" not in collective_raw:
            raise ValueError("collective.domain_dims is required")
        if "placement_order" not in collective_raw:
            raise ValueError("collective.placement_order is required")
        cluster = ClusterConfig(**data["cluster"])
        parallelism = ParallelismConfig(**data.get("parallelism", {}))
        collective = CollectiveConfig(**collective_raw)
        profile_name = data.get("scenario_profile")
        derive_profile = profile_name is not None and (collective.rank_tensor_bytes is None or
            _ranked_profile_layout_fits(parallelism, cluster.gpus_per_server, servers=cluster.servers,
                                        collective=collective))
        if profile_name is None or derive_profile:
            collective.validate_payload(parallelism)
        topology_raw = dict(data.get("topology", {}))
        network_raw = dict(data.get("network", {}))
        intra_server_raw = dict(data.get("intra_server", {}))
        ring_tuning_record = data.get("ring_tuning_record")
        if profile_name is not None and ring_tuning_record is not None:
            raise ValueError("ring_tuning_record cannot be combined with scenario_profile; "
                             "omit scenario_profile to use an explicit tuning record")
        if derive_profile:
            # A named profile supplies the hardware sections; an explicit field overrides it.
            from .scenario_profiles import _get_raw_scenario_profile_builder

            lookup_key = _stock_lookup_key(profile_name, cluster.servers, collective, parallelism)
            active = _active_stock_profiles()
            added = lookup_key not in active
            if added:
                active.add(lookup_key)
            try:
                profile = _get_raw_scenario_profile_builder(profile_name)(
                    servers=cluster.servers, collective=collective, parallelism=parallelism
                )
            finally:
                if added:
                    active.discard(lookup_key)
            if profile.cluster.gpus_per_server != cluster.gpus_per_server:
                raise ValueError(
                    f"scenario profile {profile_name!r} describes servers with "
                    f"{profile.cluster.gpus_per_server} GPUs; the cluster has {cluster.gpus_per_server}"
                )
            if "linkspeed_mbps" in network_raw and "cwnd" not in network_raw:
                # The profile's window belongs to its own link speed.
                network_raw["cwnd"] = None
            topology_raw = {**asdict(profile.topology), **topology_raw}
            network_raw = {**asdict(profile.network), **network_raw}
            intra_server_raw = {**asdict(profile.intra_server), **intra_server_raw}
        topology = TopologyConfig(**topology_raw)
        network = NetworkConfig(**network_raw)
        runner = RunnerConfig(**data.get("runner", {}))
        intra_server = IntraServerConfig(**intra_server_raw)
        return Scenario(
            cluster=cluster,
            parallelism=parallelism,
            topology=topology,
            collective=collective,
            network=network,
            runner=runner,
            intra_server=intra_server,
            scenario_profile=profile_name,
            ring_tuning_record=ring_tuning_record,
            overridden_hardware_fields=tuple(data.get("overridden_hardware_fields", ())),
        )


# The fat-tree reader parses a delay with std::stoi, the narrowest of the topology readers.
MAX_NS_DELAY = 2**31 - 1


def validate_ns_delays(delays: Dict[str, Any]) -> None:
    """Each delay is a whole number of nanoseconds in 0..MAX_NS_DELAY, the form the topology files hold.

    The simulator keeps time unsigned, and its readers take whole nanoseconds, so a fraction
    would be cut off. Zero is a real value. The range comparison comes first: NaN, infinity
    and an integer beyond float range fail it before any conversion.
    """
    for name, delay in delays.items():
        if not (type(delay) in (int, float) and 0 <= delay <= MAX_NS_DELAY and float(delay).is_integer()):
            raise ValueError(
                f"topology {name} must be a whole number of nanoseconds in 0..{MAX_NS_DELAY}, got {delay!r}")


def validate_link_delays(topology: str, *, latency_ns: Any, switch_latency_ns: Any,
                         hop_latency_us: Optional[float] = None,
                         switch_latency_us: Optional[float] = None) -> None:
    """Reject a link or switch delay the simulator cannot represent.

    The microsecond fields are optional overrides of the nanosecond ones; when set, each takes the
    same range, 0..MAX_NS_DELAY nanoseconds written in microseconds, so a delay is valid in either
    unit. The fat-tree topology file reads a zero link delay as missing.
    """
    validate_ns_delays({"latency_ns": latency_ns, "switch_latency_ns": switch_latency_ns})
    for name, delay in (("hop_latency_us", hop_latency_us), ("switch_latency_us", switch_latency_us)):
        if delay is not None and not (type(delay) in (int, float) and 0 <= delay <= MAX_NS_DELAY / 1000):
            raise ValueError(
                f"topology {name} must be a number of microseconds in 0..{MAX_NS_DELAY / 1000}, got {delay!r}")
    if topology in ("fattree", "fattree3") and latency_ns == 0:
        raise ValueError(
            f"topology={topology} needs latency_ns > 0: the fat-tree topology file reads a zero link delay as missing"
        )


def validate_rail_selection(rail_selection: Any) -> None:
    if rail_selection not in RAIL_SELECTIONS:
        raise ValueError(
            f"network.rail_selection must be one of {'|'.join(RAIL_SELECTIONS)}, got {rail_selection!r}")


def validate_ring_options(topology, network, *, nodes, servers, gpus_per_server, end_us, heartbeat_s,
                          nvlink_hop, hop_latency_us=None, switch_latency_us=None):
    """Validate effective native options before resolving a CLI profile or planning a ring."""
    kind = topology.kind
    if kind not in ("rail", "fattree", "fattree3"):
        raise ValueError(f"unsupported ring topology.kind={kind!r}")
    if type(topology.paths) is not int or not 1 <= topology.paths <= 10000:
        raise ValueError("topology.paths must be an integer in 1..10000")
    for name in ("spines", "servers_per_tor", "podsize", "tor_down", "tor_up", "fattree_oversub"):
        value = getattr(topology, name)
        if type(value) is not int or value < 0:
            raise ValueError(f"topology.{name} must be a non-negative integer")
    speed, mtu, q, cwnd = resolve_ndp_network(network.linkspeed_mbps, network.mtu, network.q, network.cwnd,
                                              check_pacer_drain=True)
    validate_ring_topology(kind, nodes=nodes, servers=servers, gpus_per_server=gpus_per_server,
                           linkspeed_mbps=speed, spines=topology.spines,
                           servers_per_tor=topology.servers_per_tor, podsize=topology.podsize,
                           tor_down=topology.tor_down, tor_up=topology.tor_up, oversub=topology.fattree_oversub)
    validate_link_delays(kind, latency_ns=topology.latency_ns, switch_latency_ns=topology.switch_latency_ns,
                         hop_latency_us=hop_latency_us, switch_latency_us=switch_latency_us)
    validate_rail_selection(network.rail_selection)
    if network.queue_type not in ("composite", "composite_ecn", "lossless", "lossless_input"):
        raise ValueError(f"unsupported network.queue_type={network.queue_type!r}")
    validate_run_intervals(end_us, heartbeat_s)
    if nvlink_hop is not None:
        lat, bw = nvlink_hop
        if not (type(bw) in (int, float) and 0 < bw <= sys.float_info.max):
            raise ValueError("nvlink_bw_GBps must be positive and finite")
        if not (type(lat) in (int, float) and 0 <= lat <= 2**64 / 1e6 and round(float(lat) * 1e6) < 2**64):
            raise ValueError("nvlink_latency_us must fit the unsigned 64-bit picosecond count")
    return speed, mtu, q, cwnd


def ranked_group_rows(collective, op, rows, *, nodes, dim_sizes):
    """Bind ranked rows to an explicit group or an implicit domain, without enumerating the domain."""
    if not _valid_dims(collective.domain_dims):
        raise ValueError(f"collective.domain_dims must be non-empty with dimensions from {PLACEMENT_DIMS}")
    if len(set(collective.domain_dims)) != len(collective.domain_dims):
        raise ValueError("collective.domain_dims must not contain duplicates")
    if not _valid_dims(collective.placement_order):
        raise ValueError(f"collective.placement_order must be non-empty with dimensions from {PLACEMENT_DIMS}")
    order = normalize_placement_order(collective.placement_order)
    ranks = participant_group(collective.participant_ranks if collective.participant_ranks is not None else (),
                              nodes=nodes, tensor_bytes=None)
    expected = len(ranks) if ranks else _domain_size(collective.domain_dims, dim_sizes)
    rows = validate_rank_tensor_bytes(rows, op, collective.allgather_model, collective.reducescatter_model,
                                      collective.nchannels, expected)
    return rows, ranks, order


def validate_ring_run(topology, network, *, nodes, gpus_per_server, collective, op, rows, dim_sizes,
                      record, nvlink_hop, **options):
    """Validate ranked work with the bound record and actual participant placement, without I/O."""
    from .layout import domain_groups
    from .ranked_ring_plan import validate_ranked_ring_stripes

    resolved = validate_ring_options(topology, network, nodes=nodes, gpus_per_server=gpus_per_server,
                                     nvlink_hop=nvlink_hop, **options)
    if record is not None:
        validate_ring_tuning_record(record)
    rows, ranks, order = ranked_group_rows(collective, op, rows, nodes=nodes, dim_sizes=dim_sizes)
    groups = [ranks] if ranks else domain_groups(placement_order=order, domain_dims=collective.domain_dims,
                                                 dim_sizes=dim_sizes)
    validate_ranked_ring_stripes(op, rows, groups, gpus_per_server, collective.nchannels, resolved[1], record,
                                 collective.exclude_intra_server, nvlink_hop)
    return resolved


def validate_all_to_allv_schedule(kind: str, model: str) -> None:
    if kind != "alltoall" or model != "nccl_pairwise":
        raise ValueError("a byte matrix requires collective kind 'alltoall' and schedule 'nccl_pairwise'")


def validate_all_to_allv(matrix: Sequence[Sequence[int]], participants: int | None = None) -> None:
    """A byte matrix is in group order, independently of the ranks' physical placement."""
    if not _sequence(matrix) or not matrix or (participants is not None and len(matrix) != participants):
        raise ValueError("all-to-allv requires a nonempty square byte matrix with one row per participant")
    participants = len(matrix)
    for src, row in enumerate(matrix):
        if not _sequence(row) or len(row) != participants:
            raise ValueError(f"all-to-allv row {src} must have {participants} entries (square byte matrix)")
        for dst, size in enumerate(row):
            if type(size) is not int or size < 0:
                raise ValueError(f"all-to-allv bytes[{src}][{dst}] must be a non-negative integer, got {size!r}")
            if size > MAX_FLOW_BYTES:
                raise ValueError(f"all-to-allv bytes[{src}][{dst}] exceeds the unsigned 64-bit flow size: {size}")
        if row[src] != 0:
            raise ValueError(f"all-to-allv diagonal bytes[{src}][{src}] must be zero")


def validate_collective_plan(plan: Dict[str, Any]) -> None:
    """Validate serialized workload facts, not another native operator registry."""
    phase, sizes, tensors = plan["phase"], plan["sizes"], plan["tensors"]
    if phase not in ("dispatch", "combine", "shared_tp", "routed_tp"):
        raise ValueError("Unsupported Step plan phase")
    if len(sizes) != 2 or any(type(n) is not int or n <= 0 for n in sizes):
        raise ValueError("Step plan needs exact positive DP2 sizes")
    expected = ([[t, 8+t] for t in range(8)] if phase in ("dispatch", "combine") else
                [list(range(8)), list(range(8, 16))])
    if [list(g) for g in plan["groups"]] != expected:
        raise ValueError("Step plan groups disagree with TP8/DP2 rank order")
    if not tensors or len({t["name"] for t in tensors}) != len(tensors):
        raise ValueError("Step requires distinct ordered tensors")
    if phase != "dispatch" and len(tensors) != 1:
        raise ValueError("Step combine/TP requires one output tensor")
    for t in tensors:
        if not t["name"] or not t["dtype"] or any(type(t[k]) is not int or t[k] <= 0
                for k in ("columns", "row_stride", "element_size")) or t["columns"] != t["row_stride"]:
            raise ValueError("Step tensor geometry must be positive and contiguous")
    if plan["graph_mode"] not in ("none", "full") or (plan["graph_mode"] == "full" and sizes[0] != sizes[1]):
        raise ValueError("Invalid actual Step graph modality/physical sizes")
    if not plan["context"] or not plan["buffers"]:
        raise ValueError("Step requires native context and buffer receipts")
    uniform = sizes[0] == sizes[1]
    primitive = ("AllGather" if phase == "dispatch" else "ReduceScatter") if uniform else (
        "Broadcast" if phase == "dispatch" else "Reduce")
    stages = ([['AllReduce', 0, None]] if phase in ("shared_tp", "routed_tp") else
              [[primitive, j, root] for j in range(len(tensors)) for root in ((None,) if uniform else (0, 1))])
    if [list(s) for s in plan["stages"]] != stages:
        raise ValueError("Step plan has missing/duplicate/out-of-order tensor/root stages")

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

from .layout import (
    compute_g_in_group as _layout_compute_g,
    compute_n_group as _layout_compute_n,
    domain_groups,
    pairwise_transfers,
)
from .allgather_plan import channel_work, plan_allgather
from .ranked_ring_plan import plan_uniform_grouped_allgather, ranked_ring_mode
from .schema import Scenario, is_byte_matrix, is_byte_vector, validate_scalar_transfer


def _dim_sizes(scenario: Scenario) -> Dict[str, int]:
    return {
        "TP": scenario.parallelism.tp,
        "CP": scenario.parallelism.cp,
        "DP": scenario.parallelism.dp,
        "EP": scenario.parallelism.ep,
    }


def _compute_g_in_group(scenario: Scenario) -> int:
    """
    GPUs per server that participate in a single domain communication group.

    The placement_order convention: the FIRST dim is fastest-varying (innermost),
    the LAST dim is slowest-varying (outermost, crosses server boundaries).
    "Intra-server dims" are the fastest dims whose cumulative product does not
    exceed gpus_per_server.  g is the product of dim sizes that are BOTH in
    domain_dims AND intra-server.

    Examples with placement_order=["TP","CP","EP","DP"], gpus_per_server=8:
      domain=["DP"]  →  DP is cross-server  →  g=1  (0 intra-server NVLink needed)
      domain=["EP"]  →  EP is intra-server  →  g=8  (full NVLink within server)
    """
    participant_ranks = scenario.collective.participant_ranks
    if participant_ranks:
        gpus_per_server = max(int(scenario.cluster.gpus_per_server), 1)
        counts_per_server: Dict[int, int] = {}
        for rank in participant_ranks:
            server_idx = rank // gpus_per_server
            counts_per_server[server_idx] = counts_per_server.get(server_idx, 0) + 1
        n = sum(counts_per_server.values())
        s = len(counts_per_server)
        return max(1, int(round(float(n) / float(s))))

    return _layout_compute_g(
        placement_order=tuple(scenario.collective.placement_order or ()),
        domain_dims=tuple(scenario.collective.domain_dims or ()),
        dim_sizes=_dim_sizes(scenario),
        gpus_per_server=scenario.cluster.gpus_per_server,
    )


def reject_mixed_group_placement(scenario: Scenario) -> None:
    """Reject implicit domain groups of which some sit in one server and others span servers.

    The NVLink model reads the placement of one representative group, so it
    cannot price a workload whose groups differ in this respect.
    """
    if scenario.intra_server.model in ("legacy_fabric", "ignore") or scenario.collective.participant_ranks:
        return
    gpus_per_server = max(int(scenario.cluster.gpus_per_server), 1)
    local, spanning = [], []
    for group in domain_groups(
        placement_order=tuple(scenario.collective.placement_order or ()),
        domain_dims=tuple(scenario.collective.domain_dims or ()),
        dim_sizes=_dim_sizes(scenario),
    ):
        one_server = len({rank // gpus_per_server for rank in group}) == 1
        (local if one_server else spanning).append(list(group))
    if local and spanning:
        raise ValueError(
            f"domain groups {local} sit in one server while {spanning} span servers; "
            "price each group with collective.participant_ranks")


def _compute_n_group(scenario: Scenario) -> int:
    """Total number of ranks in the domain group."""
    participant_ranks = scenario.collective.participant_ranks
    if participant_ranks:
        return len(participant_ranks)
    return _layout_compute_n(
        placement_order=tuple(scenario.collective.placement_order or ()),
        domain_dims=tuple(scenario.collective.domain_dims or ()),
        dim_sizes=_dim_sizes(scenario),
        gpus_per_server=scenario.cluster.gpus_per_server,
    )


def _local_all_to_allv(scenario: Scenario) -> tuple[int, int]:
    """Each nonempty local peer round takes one latency and its largest transfer."""
    c = scenario.collective
    groups = [c.participant_ranks] if c.participant_ranks else domain_groups(
        placement_order=c.placement_order, domain_dims=c.domain_dims, dim_sizes=_dim_sizes(scenario))
    round_sizes = {}
    for group in groups:
        by_server = {}
        for i, rank in enumerate(group):
            by_server.setdefault(rank // scenario.cluster.gpus_per_server, []).append(i)
        for members in by_server.values():
            members.sort(key=group.__getitem__)
            for shift in range(1, len(members)):
                size = max(c.tensor_bytes[src][dst] for src, dst in pairwise_transfers([members], 0, shift))
                if size:
                    round_sizes[shift] = max(size, round_sizes.get(shift, 0))
    return len(round_sizes), sum(round_sizes.values())


def estimate_intra_server_ms(scenario: Scenario) -> Tuple[float, Dict[str, Any]]:
    cfg = scenario.intra_server
    c = scenario.collective
    if c.plan is None:
        validate_scalar_transfer(c.tensor_bytes, c.kind)

    if cfg.model in ("legacy_fabric", "ignore"):
        return 0.0, {
            "intra_server_model": cfg.model,
            "note": "intra-server time not added; preserves legacy semantics",
        }

    g = _compute_g_in_group(scenario)
    if g <= 1:
        return 0.0, {
            "intra_server_model": cfg.model,
            "note": "domain group has ≤1 GPU per server; no intra-server NVLink transfer",
        }

    if _ring_chain_times_intra_server_hops(scenario):
        return 0.0, {
            "intra_server_model": cfg.model,
            "note": "htsim times the intra-server hops inside the cross-server nccl_ring chain",
        }

    rows = c.rank_tensor_bytes
    payload = c.tensor_bytes
    mode = ranked_ring_mode(c.kind, rows) if rows is not None else None
    if mode == "all_zero":
        steps, bytes_per_rank = 0, 0.0
    elif mode == "ranked":
        # Only a fully local group reaches here. Broadcast omits the incoming
        # edge and Reduce the outgoing edge at each root; both maxima omit min.
        totals = [sum(row) for row in rows]
        steps = _estimate_steps(scenario)
        bytes_per_rank = ((g - 1) * float(totals[0]) if len(set(rows)) == 1 else
                          float(sum(totals) - min(totals)))
    elif is_byte_matrix(payload):
        steps, bytes_per_rank = _local_all_to_allv(scenario)
    else:
        if mode == "uniform_scalar":
            payload = rows[0][0]
        elif mode == "uniform_grouped":
            payload = rows[0]
        steps = _estimate_steps(scenario, payload)
        bytes_per_rank = _estimate_intra_bytes_per_rank(scenario, payload)
    # Each validated term enters the arithmetic and the report as the float it stands for, and
    # the effective bandwidth is the one-way bandwidth times the efficiency, as the runner spec
    # writes it.
    terms = {name: float(getattr(cfg, name)) for name in (
        "nvlink_one_way_bw_GBps", "nvlink_efficiency", "nvlink_latency_us",
        "nvlink_allreduce_launch_overhead_us", "nvlink_alltoall_launch_overhead_us")}
    bw_Bps = terms["nvlink_one_way_bw_GBps"] * terms["nvlink_efficiency"] * 1e9
    if not (bw_Bps > 0 and math.isfinite(bw_Bps)):
        raise ValueError(f"the intra_server terms give an effective NVLink bandwidth of {bw_Bps} B/s; "
                         "it must be finite and > 0")
    transfer_us = (bytes_per_rank / bw_Bps) * 1e6
    latency_us = steps * terms["nvlink_latency_us"]
    allreduce_launch_overhead_us = 0.0
    alltoall_launch_overhead_us = 0.0
    if scenario.collective.kind == "allreduce":
        allreduce_launch_overhead_us = steps * terms["nvlink_allreduce_launch_overhead_us"]
    if scenario.collective.kind == "alltoall":
        alltoall_launch_overhead_us = steps * terms["nvlink_alltoall_launch_overhead_us"]
    total_ms = (
        transfer_us
        + latency_us
        + allreduce_launch_overhead_us
        + alltoall_launch_overhead_us
    ) / 1000.0
    if not math.isfinite(total_ms):
        raise ValueError(f"the intra_server terms give a non-finite NVLink time, got {total_ms} ms")
    return total_ms, {
        "intra_server_model": cfg.model,
        "nvlink_bw_direction": "one_way",
        **terms,
        "effective_nvlink_bw_Bps": bw_Bps,
        "estimated_bytes_per_rank": bytes_per_rank,
        "estimated_steps": steps,
        "estimated_allreduce_launch_overhead_us": allreduce_launch_overhead_us,
        "estimated_alltoall_launch_overhead_us": alltoall_launch_overhead_us,
        "g_in_group": g,
        "num_servers": scenario.cluster.servers,
    }


def _affine_service(record, operand_bytes, *, positive_slope=True):
    a, b = record["a_ms"], record["b_ms_per_byte"]
    lower, upper = record["range_bytes"]
    if (any(not math.isfinite(v) for v in (a, b, lower, upper)) or a < 0 or b < 0
            or (positive_slope and b == 0) or not 0 < lower <= operand_bytes <= upper):
        raise ValueError("Invalid affine coefficients or unsupported physical byte range")
    if record["design_matrix_rank"] != 2 or record["distinct_sizes"] < 3:
        raise ValueError("Affine service requires identified slope/intercept and three sizes")
    qualification = record["qualification"]
    if (qualification["status"] != "PASS" or not qualification["independent"]
            or not qualification["observations"] or not record["calibration_receipt"]):
        raise ValueError("Affine service requires independent qualification and raw receipts")
    if not all(math.isfinite(v) for v in record["signed_residuals_ms"]):
        raise ValueError("Signed calibration residuals must remain finite and preserved")
    return a + b * operand_bytes


def estimate_plan_local_ms(scenario: Scenario):
    """Measured HBM proxies, or calibrated full-device TP8 ring approximation."""
    plan, params = scenario.collective.plan, scenario.collective.local_parameters
    if params["context"] != plan["context"] or not params["model_identity"]:
        raise ValueError("Local model/native context identity mismatch")
    if params["evidence_kind"] not in ("native_measurement", "cpu_fixture"):
        raise ValueError("Local service requires explicit measured or CPU-fixture evidence")
    phase, tensors, sizes = plan["phase"], plan["tensors"], plan["sizes"]
    if phase in ("shared_tp", "routed_tp"):
        cfg = params["tp_nvlink"]
        bw, efficiency = cfg["nvlink_one_way_bw_GBps"], cfg["nvlink_efficiency"]
        latency, overhead = cfg["nvlink_latency_us"], cfg["nvlink_allreduce_launch_overhead_us"]
        if (not all(math.isfinite(v) for v in (bw, efficiency, latency, overhead))
                or bw <= 0 or not 0 < efficiency <= 1 or min(latency, overhead) < 0):
            raise ValueError("Invalid calibrated TP8 effective NVLink parameters")
        bytes_per_row = tensors[0]["columns"] * tensors[0]["element_size"]
        values = []
        for rows in sizes:
            operand = rows * bytes_per_row
            fitted = _affine_service(cfg["fit"], operand)
            modeled = (2 * (8-1) / 8 * operand / (bw * efficiency * 1e9) * 1000
                       + 2 * (8-1) * (latency + overhead) / 1000)
            if not math.isclose(fitted, modeled, rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError("TP8 effective fields disagree with their measured affine fit")
            values.append(modeled)
        return tuple(values[rank // 8] for rank in range(16)), 0.0
    for rank in range(16):
        own_rows, total_rows = sizes[rank // 8], sum(sizes)
        copies = params["copy"][str(rank)]
        for tensor in tensors:
            row_bytes = tensor["columns"] * tensor["element_size"]
            copy = copies[tensor["name"]]
            own, total = own_rows * row_bytes, total_rows * row_bytes
            _affine_service(copy, total / 2)
            if phase == "dispatch":
                _affine_service(copy, own)
            else:
                _affine_service(copy, own)
                _affine_service(params["reduce"][str(rank)], own)
    feature = sum(sizes) * sum(t["columns"] * t["element_size"] for t in tensors)
    remainder = _affine_service(params["protocol"], feature, positive_slope=False)
    return plan_memory_service_ms(plan,params["copy"],params["reduce"]), remainder


def plan_memory_service_ms(plan, copies, reductions):
    """One frozen HBM proxy equation, also used before candidate remainder fitting."""
    per_rank=[]
    for rank in range(16):
        value=0.
        for tensor in plan["tensors"]:
            row_bytes=tensor["columns"]*tensor["element_size"]
            own=plan["sizes"][rank//8]*row_bytes
            copy=copies[str(rank)][tensor["name"]]
            local=copy if plan["phase"] == "dispatch" else reductions[str(rank)]
            value+=local["a_ms"]+local["b_ms_per_byte"]*own
            value+=copy["b_ms_per_byte"]*sum(plan["sizes"])*row_bytes/2
        per_rank.append(value)
    return tuple(per_rank)


def _ring_chain_times_intra_server_hops(scenario: Scenario) -> bool:
    """Whether htsim_runner prices this collective's NVLink hops itself."""
    kind = scenario.collective.kind
    if kind not in ("allgather", "reducescatter"):
        return False
    model = scenario.collective.allgather_model if kind == "allgather" else scenario.collective.reducescatter_model
    return model == "nccl_ring" and _compute_n_group(scenario) > _compute_g_in_group(scenario)


def _estimate_intra_bytes_per_rank(scenario: Scenario, payload=None) -> float:
    # g: GPUs per server in the domain group (1 = fully cross-server, no NVLink needed)
    # n: total ranks in the domain group
    # S: servers spanned by the domain group = n / g
    g = float(_compute_g_in_group(scenario))
    n = float(_compute_n_group(scenario))
    S = max(n / g, 1.0)
    if payload is None:
        payload = scenario.collective.tensor_bytes
    x = float(sum(payload) if is_byte_vector(payload) else payload)
    collective = scenario.collective.kind

    if collective == "allreduce":
        # Flat ring allreduce over n ranks:
        # total bytes/rank = 2*(n-1)/n*x.
        # Intra-server share depends on whether the ring is fully inside one server.
        if S <= 1.0:
            return (2.0 * (n - 1.0) / n) * x
        return (2.0 * (n - 1.0) / n) * ((g - 1.0) / g) * x

    if collective == "allgather":
        if scenario.collective.allgather_model in ("hierarchical", "hierarchical_ring"):
            # NVLink phase after inter-server NIC allgather:
            # each GPU holds S*x bytes; ring-allgather over g GPUs → (g-1)*S*x.
            return (g - 1.0) * S * x
        # Flat ring allgather across n ranks with g GPUs per server.
        # Each GPU always sends to its fixed right neighbor.
        # When S=1 (fully intra-server): all g ring edges are NVLink (including
        # the wrap-around edge GPU[g-1]→GPU[0]), so all (g-1) steps are NVLink.
        # When S>1: fraction (g-1)/g of GPUs have an intra-server right neighbor,
        # each forwarding all (n-1) steps over NVLink.
        if S <= 1.0:
            return (g - 1.0) * x
        return (g - 1.0) / g * (n - 1.0) * x

    if collective == "reducescatter":
        if scenario.collective.reducescatter_model in ("hierarchical", "hierarchical_ring"):
            # NVLink phase before inter-server NIC reduce-scatter:
            # ring-reducescatter over g GPUs of g*S*x bytes → (g-1)*S*x per GPU.
            return (g - 1.0) * S * x
        # Flat ring: same edge structure as allgather (symmetric traffic).
        if S <= 1.0:
            return (g - 1.0) * x
        return (g - 1.0) / g * (n - 1.0) * x

    if collective == "alltoall":
        # Legacy runner semantics: each (src,dst) pair sends ceil(x/n) bytes, so
        # intra-server bytes/rank ≈ (g-1) * x / n.
        return ((g - 1.0) / n) * x

    if collective == "p2p":
        # p2p: direct transfer between 2 ranks
        if S <= 1.0 and n >= 2:
            return x           # intra-server p2p
        return 0.0             # inter-server, NVLink not needed

    if collective == "t2g":
        return 0.0             # t2g is always cross-pod, no intra-server NVLink

    raise ValueError(f"Unsupported collective: {collective}")


def _estimate_steps(scenario: Scenario, payload=None) -> int:
    """Number of sequential NVLink steps for latency estimation."""
    g = max(_compute_g_in_group(scenario), 1)
    n = max(_compute_n_group(scenario), 1)
    S = max(float(n) / float(g), 1.0)
    collective = scenario.collective.kind

    if collective == "allreduce":
        if S <= 1.0:
            return 2 * (n - 1)
        return int(math.ceil(2.0 * (n - 1.0) * (g - 1.0) / g))
    if collective in ("allgather", "reducescatter"):
        model = (
            scenario.collective.allgather_model
            if collective == "allgather"
            else scenario.collective.reducescatter_model
        )
        if model in ("hierarchical", "hierarchical_ring"):
            return g - 1
        if S <= 1.0:
            c = scenario.collective
            if payload is None:
                payload = c.tensor_bytes
            if is_byte_vector(payload) and len(payload) > 1:
                if c.rank_tensor_bytes is not None:
                    tasks = plan_uniform_grouped_allgather(payload, n, c.nchannels, scenario.ring_tuning_record,
                                                          cross_server=False)
                else:
                    tasks = plan_allgather(payload, n, c.nchannels, scenario.ring_tuning_record)
                return (n - 1) * max(map(len, channel_work(tasks, c.nchannels)))
            return n - 1
        return int(math.ceil((n - 1.0) * (g - 1.0) / g))
    if collective == "alltoall":
        return max(1, g - 1)          # unified, no longer model-dependent
    return 1                           # p2p, t2g, etc.

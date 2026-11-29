"""Canonical rank-to-server layout computation.

This module is the single source of truth for mapping parallelism coordinates
to linear rank IDs and physical servers.  The same algorithm is independently
implemented in htsim_runner.py (_build_layout / _groups_for_domain) for the
C++ simulation path; if you change this module, verify htsim_runner.py stays
in sync.
"""
from __future__ import annotations

from itertools import product
from typing import Dict, List, Set, Tuple


def domain_groups(
    *,
    placement_order: Tuple[str, ...],
    domain_dims: Tuple[str, ...],
    dim_sizes: Dict[str, int],
) -> List[Tuple[int, ...]]:
    """Linear rank ids of every domain group, one group per setting of the other dims.

    The first dim of *placement_order* is the fastest-varying one. The first
    group fixes all non-domain dims to 0.
    """
    domain_set: Set[str] = set(domain_dims)
    inner = [d for d in placement_order if d in domain_set]
    if not inner:
        return []
    outer = [d for d in placement_order if d not in domain_set]

    strides: Dict[str, int] = {}
    stride = 1
    for dim in placement_order:
        strides[dim] = stride
        stride *= int(dim_sizes.get(dim, 1))

    groups: List[Tuple[int, ...]] = []
    for fixed in product(*(range(int(dim_sizes.get(d, 1))) for d in outer)):
        base = sum(v * strides[d] for d, v in zip(outer, fixed))
        groups.append(tuple(
            base + sum(v * strides[d] for d, v in zip(inner, vals))
            for vals in product(*(range(int(dim_sizes[d])) for d in inner))))
    return groups


def domain_group_server_counts(
    *,
    placement_order: Tuple[str, ...],
    domain_dims: Tuple[str, ...],
    dim_sizes: Dict[str, int],
    gpus_per_server: int,
) -> Dict[int, int]:
    """Count how many ranks from one domain group land on each server.

    The representative domain group is the first one of `domain_groups`, with
    all non-domain dims fixed to 0.
    """
    groups = domain_groups(placement_order=placement_order, domain_dims=domain_dims, dim_sizes=dim_sizes)
    counts: Dict[int, int] = {}
    gps = max(int(gpus_per_server), 1)
    for rank in groups[0] if groups else ():
        counts[rank // gps] = counts.get(rank // gps, 0) + 1
    return counts


def compute_g_in_group(
    *,
    placement_order: Tuple[str, ...],
    domain_dims: Tuple[str, ...],
    dim_sizes: Dict[str, int],
    gpus_per_server: int,
) -> int:
    """GPUs per server participating in one domain group."""
    counts = domain_group_server_counts(
        placement_order=placement_order,
        domain_dims=domain_dims,
        dim_sizes=dim_sizes,
        gpus_per_server=gpus_per_server,
    )
    if not counts:
        return 1
    n = sum(counts.values())
    s = len(counts)
    return max(1, int(round(float(n) / float(s))))


def compute_n_group(
    *,
    placement_order: Tuple[str, ...],
    domain_dims: Tuple[str, ...],
    dim_sizes: Dict[str, int],
    gpus_per_server: int,
) -> int:
    """Total ranks in one domain group."""
    counts = domain_group_server_counts(
        placement_order=placement_order,
        domain_dims=domain_dims,
        dim_sizes=dim_sizes,
        gpus_per_server=gpus_per_server,
    )
    return max(1, sum(counts.values()))

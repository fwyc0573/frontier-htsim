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

from .schema import unique_dims


def _strides(placement_order: Tuple[str, ...], dim_sizes: Dict[str, int]) -> Dict[str, int]:
    """Linear rank step of each dim; the first dim of *placement_order* varies fastest."""
    strides: Dict[str, int] = {}
    stride = 1
    for dim in unique_dims(placement_order):
        strides[dim] = stride
        stride *= int(dim_sizes.get(dim, 1))
    return strides


def first_domain_group(
    *,
    placement_order: Tuple[str, ...],
    domain_dims: Tuple[str, ...],
    dim_sizes: Dict[str, int],
) -> Tuple[int, ...]:
    """Linear rank ids of the domain group whose non-domain dims are all 0.

    It is the first group of `domain_groups`, built without enumerating the others.
    """
    # Match the runner's group-local rank order: _iter_coords varies the
    # first domain dimension fastest, while itertools.product varies the last.
    inner = [d for d in reversed(unique_dims(domain_dims)) if d in placement_order]
    if not inner:
        return ()
    strides = _strides(placement_order, dim_sizes)
    return tuple(
        sum(v * strides[d] for d, v in zip(inner, vals))
        for vals in product(*(range(int(dim_sizes[d])) for d in inner)))


def domain_groups(
    *,
    placement_order: Tuple[str, ...],
    domain_dims: Tuple[str, ...],
    dim_sizes: Dict[str, int],
) -> List[Tuple[int, ...]]:
    """Linear rank ids of every domain group, one group per setting of the other dims.

    Each group is `first_domain_group` shifted by the rank offset of its
    non-domain coordinates.
    """
    first = first_domain_group(placement_order=placement_order, domain_dims=domain_dims, dim_sizes=dim_sizes)
    if not first:
        return []
    domain_set: Set[str] = set(domain_dims)
    strides = _strides(placement_order, dim_sizes)
    outer = [d for d in strides if d not in domain_set]

    groups: List[Tuple[int, ...]] = []
    for fixed in product(*(range(int(dim_sizes.get(d, 1))) for d in outer)):
        base = sum(v * strides[d] for d, v in zip(outer, fixed))
        groups.append(tuple(base + rank for rank in first))
    return groups


def domain_group_server_counts(
    *,
    placement_order: Tuple[str, ...],
    domain_dims: Tuple[str, ...],
    dim_sizes: Dict[str, int],
    gpus_per_server: int,
) -> Dict[int, int]:
    """Count how many ranks from one domain group land on each server.

    The representative domain group is `first_domain_group`, with all
    non-domain dims fixed to 0.
    """
    counts: Dict[int, int] = {}
    gps = max(int(gpus_per_server), 1)
    for rank in first_domain_group(placement_order=placement_order, domain_dims=domain_dims, dim_sizes=dim_sizes):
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


def pairwise_transfers(servers, delta, shift):
    """Directed GPU pairs in one NCCL round. Each server lists its ranks in physical order."""
    for server, ranks in enumerate(servers):
        peers = servers[(server + delta) % len(servers)]
        for local, src in enumerate(ranks):
            yield src, peers[(local + shift) % len(peers)]

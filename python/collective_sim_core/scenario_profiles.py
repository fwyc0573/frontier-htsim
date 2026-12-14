from __future__ import annotations

from dataclasses import asdict, replace
from math import prod
from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping, NamedTuple, Optional, Sequence, Tuple

from .layout import first_domain_group
from .schema import (
    INT32_MAX,
    ClusterConfig,
    CollectiveConfig,
    IntraServerConfig,
    NetworkConfig,
    ParallelismConfig,
    RunnerConfig,
    Scenario,
    TopologyConfig,
    _number_kind,
    _ranked_profile_layout_fits,
    copy_ring_tuning_record,
    grouped_allgather_bytes,
    is_ag_rs_ring,
    normalize_placement_order,
    participant_group,
)

ScenarioProfileBuilder = Callable[..., Scenario]


def cluster_h100_8gpu(servers: int) -> ClusterConfig:
    """Common cluster template: H100 server with 8 GPUs."""
    return ClusterConfig(servers=servers, gpus_per_server=8)


def cluster_h800_8gpu(servers: int) -> ClusterConfig:
    """Common cluster template: H800 server with 8 GPUs."""
    return ClusterConfig(servers=servers, gpus_per_server=8)


def cluster_h200_8gpu(servers: int) -> ClusterConfig:
    """Common cluster template: H200 server with 8 GPUs."""
    return ClusterConfig(servers=servers, gpus_per_server=8)


def cluster_a100_8gpu(servers: int) -> ClusterConfig:
    """Common cluster template: A100 server with 8 GPUs."""
    return ClusterConfig(servers=servers, gpus_per_server=8)


def cluster_a800_8gpu(servers: int) -> ClusterConfig:
    """Common cluster template: A800 server with 8 GPUs."""
    return ClusterConfig(servers=servers, gpus_per_server=8)


def intra_h100_nvlink() -> IntraServerConfig:
    """
    Starter NVLink profile for H100-class servers.
    nvlink_one_way_bw_GBps is single-direction (one-way) bandwidth in GB/s.
    These are baseline defaults and should be calibrated against real measurements.
    """
    return IntraServerConfig(
        model="nvlink_analytic",
        nvlink_one_way_bw_GBps=450.0,
        nvlink_latency_us=0.5,
        nvlink_efficiency=0.8,
    )


def intra_h800_nvlink() -> IntraServerConfig:
    """
    Starter NVLink profile for H800-class servers.
    nvlink_one_way_bw_GBps is single-direction (one-way) bandwidth in GB/s.
    These are baseline defaults and should be calibrated against real measurements.
    """
    return IntraServerConfig(
        model="nvlink_analytic",
        nvlink_one_way_bw_GBps=200.0,
        nvlink_latency_us=0.6,
        nvlink_efficiency=0.8,
    )


def intra_h200_nvlink() -> IntraServerConfig:
    """
    Starter NVLink profile for H200 SXM servers (fourth-generation NVLink, as on H100).
    nvlink_one_way_bw_GBps is single-direction (one-way) bandwidth in GB/s.
    These are baseline defaults and should be calibrated against real measurements.
    """
    return IntraServerConfig(
        model="nvlink_analytic",
        nvlink_one_way_bw_GBps=450.0,
        nvlink_latency_us=0.5,
        nvlink_efficiency=0.8,
    )


def intra_a100_nvlink() -> IntraServerConfig:
    """
    Starter NVLink profile for A100 SXM servers.
    nvlink_one_way_bw_GBps is single-direction (one-way) bandwidth in GB/s.
    These are baseline defaults and should be calibrated against real measurements.
    """
    return IntraServerConfig(
        model="nvlink_analytic",
        nvlink_one_way_bw_GBps=300.0,
        nvlink_latency_us=0.8,
        nvlink_efficiency=0.78,
    )


def intra_a800_nvlink() -> IntraServerConfig:
    """
    Starter NVLink profile for A800 SXM servers.
    nvlink_one_way_bw_GBps is single-direction (one-way) bandwidth in GB/s.
    These are baseline defaults and should be calibrated against real measurements.
    """
    return IntraServerConfig(
        model="nvlink_analytic",
        nvlink_one_way_bw_GBps=180.0,
        nvlink_latency_us=0.9,
        nvlink_efficiency=0.76,
    )


def network_h800_ib() -> NetworkConfig:
    """H800 server NIC: NCCL reports 200000 Mb/s for each IB device."""
    return NetworkConfig(linkspeed_mbps=200_000)


def network_h200_ib() -> NetworkConfig:
    """H200 server NIC: the cluster's NCCL network plugin reports 400000 Mb/s for each bond device
    and sends a cross-server transfer through the NIC with the receiving GPU's index."""
    return NetworkConfig(linkspeed_mbps=400_000, rail_selection="receiver_gpu")


def topology_rail_optimized(
    *,
    servers: int,
    gpus_per_server: int = 8,
    spines: int | None = None,
    servers_per_tor: int | None = None,
    latency_ns: int = 800,
    switch_latency_ns: int = 800,
) -> TopologyConfig:
    """
    Starter rail-optimized topology template.
    Defaults are conservative and intended for quick integration.
    """
    rail_spines = spines if spines is not None else max(8, gpus_per_server)
    spt = servers_per_tor if servers_per_tor is not None else min(8, max(1, servers))
    return TopologyConfig(
        kind="rail",
        spines=rail_spines,
        servers_per_tor=spt,
        paths=rail_spines,
        latency_ns=latency_ns,
        switch_latency_ns=switch_latency_ns,
    )


def topology_fat_tree(
    *,
    servers: int,
    gpus_per_server: int = 8,
    oversub: int = 2,
    tor_down: int = 16,
    latency_ns: int = 800,
    switch_latency_ns: int = 800,
) -> TopologyConfig:
    """
    Starter 3-tier fat-tree template.
    """
    if oversub <= 0:
        raise ValueError("oversub must be > 0")
    tor_up = max(1, tor_down // oversub)
    nodes = servers * gpus_per_server
    podsize = max(1, nodes // 2)
    return TopologyConfig(
        kind="fattree3",
        spines=0,
        servers_per_tor=0,
        paths=tor_up,
        podsize=podsize,
        tor_down=tor_down,
        tor_up=tor_up,
        fattree_oversub=oversub,
        latency_ns=latency_ns,
        switch_latency_ns=switch_latency_ns,
    )


def scenario_template(
    *,
    cluster: ClusterConfig,
    topology: TopologyConfig,
    collective: CollectiveConfig,
    parallelism: ParallelismConfig | None = None,
    network: NetworkConfig | None = None,
    runner: RunnerConfig | None = None,
    intra_server: IntraServerConfig | None = None,
    scenario_profile: Optional[str] = None,
    ring_tuning_record: Optional[Mapping[str, Sequence[float]]] = None,
    overridden_hardware_fields: Sequence[str] = (),
) -> Scenario:
    """
    Build a Scenario from reusable config templates.
    """
    return Scenario(
        cluster=cluster,
        parallelism=parallelism or ParallelismConfig(),
        topology=topology,
        collective=collective,
        network=network or NetworkConfig(),
        runner=runner or RunnerConfig(),
        intra_server=intra_server or IntraServerConfig(),
        scenario_profile=scenario_profile,
        ring_tuning_record=copy_ring_tuning_record(ring_tuning_record),
        overridden_hardware_fields=tuple(overridden_hardware_fields),
    )


def _named_profile_scenario(
    profile_name: str,
    *,
    cluster: ClusterConfig,
    topology: TopologyConfig,
    collective: CollectiveConfig,
    parallelism: ParallelismConfig,
    stock_network: NetworkConfig,
    network: NetworkConfig | None,
    runner: RunnerConfig | None,
    intra_server: IntraServerConfig,
    stock_topology: TopologyConfig | None = None,
) -> Scenario:
    return scenario_template(
        cluster=cluster,
        topology=topology,
        collective=collective,
        parallelism=parallelism,
        network=network or stock_network,
        runner=runner,
        intra_server=intra_server,
        scenario_profile=profile_name,
    )


def scenario_profile_h100_rail(
    *,
    servers: int,
    collective: CollectiveConfig,
    parallelism: ParallelismConfig,
    network: NetworkConfig | None = None,
    runner: RunnerConfig | None = None,
) -> Scenario:
    """Scenario profile: H100 8-GPU servers + rail-optimized topology + H100 NVLink."""
    cluster = cluster_h100_8gpu(servers)
    topology = topology_rail_optimized(servers=cluster.servers, gpus_per_server=cluster.gpus_per_server)
    return _named_profile_scenario(
        "h100_rail",
        cluster=cluster,
        topology=topology,
        collective=collective,
        parallelism=parallelism,
        stock_network=NetworkConfig(),
        network=network,
        runner=runner,
        intra_server=intra_h100_nvlink(),
    )


def scenario_profile_h800_fattree(
    *,
    servers: int,
    collective: CollectiveConfig,
    parallelism: ParallelismConfig,
    oversub: int = 2,
    network: NetworkConfig | None = None,
    runner: RunnerConfig | None = None,
) -> Scenario:
    """Scenario profile: H800 8-GPU servers + fat-tree topology + H800 NVLink."""
    cluster = cluster_h800_8gpu(servers)
    stock_topology = topology_fat_tree(
        servers=cluster.servers,
        gpus_per_server=cluster.gpus_per_server,
        oversub=2,
    )
    topology = stock_topology if oversub == 2 else topology_fat_tree(
        servers=cluster.servers,
        gpus_per_server=cluster.gpus_per_server,
        oversub=oversub,
    )
    return _named_profile_scenario(
        "h800_fattree",
        cluster=cluster,
        topology=topology,
        collective=collective,
        parallelism=parallelism,
        stock_network=network_h800_ib(),
        network=network,
        runner=runner,
        intra_server=intra_h800_nvlink(),
        stock_topology=stock_topology,
    )


def scenario_profile_h800_rail(
    *,
    servers: int,
    collective: CollectiveConfig,
    parallelism: ParallelismConfig,
    network: NetworkConfig | None = None,
    runner: RunnerConfig | None = None,
) -> Scenario:
    """Scenario profile: H800 8-GPU servers + rail-optimized topology + H800 NVLink."""
    cluster = cluster_h800_8gpu(servers)
    topology = topology_rail_optimized(servers=cluster.servers, gpus_per_server=cluster.gpus_per_server)
    return _named_profile_scenario(
        "h800_rail",
        cluster=cluster,
        topology=topology,
        collective=collective,
        parallelism=parallelism,
        stock_network=network_h800_ib(),
        network=network,
        runner=runner,
        intra_server=intra_h800_nvlink(),
    )


def scenario_profile_h200_rail(
    *,
    servers: int,
    collective: CollectiveConfig,
    parallelism: ParallelismConfig,
    network: NetworkConfig | None = None,
    runner: RunnerConfig | None = None,
) -> Scenario:
    """Scenario profile: H200 8-GPU servers + rail-optimized topology + H200 NVLink."""
    cluster = cluster_h200_8gpu(servers)
    topology = topology_rail_optimized(servers=cluster.servers, gpus_per_server=cluster.gpus_per_server)
    return _named_profile_scenario(
        "h200_rail",
        cluster=cluster,
        topology=topology,
        collective=collective,
        parallelism=parallelism,
        stock_network=network_h200_ib(),
        network=network,
        runner=runner,
        intra_server=intra_h200_nvlink(),
    )


def scenario_profile_h100_fattree(
    *,
    servers: int,
    collective: CollectiveConfig,
    parallelism: ParallelismConfig,
    oversub: int = 2,
    network: NetworkConfig | None = None,
    runner: RunnerConfig | None = None,
) -> Scenario:
    """Scenario profile: H100 8-GPU servers + fat-tree topology + H100 NVLink."""
    cluster = cluster_h100_8gpu(servers)
    stock_topology = topology_fat_tree(
        servers=cluster.servers,
        gpus_per_server=cluster.gpus_per_server,
        oversub=2,
    )
    topology = stock_topology if oversub == 2 else topology_fat_tree(
        servers=cluster.servers,
        gpus_per_server=cluster.gpus_per_server,
        oversub=oversub,
    )
    return _named_profile_scenario(
        "h100_fattree",
        cluster=cluster,
        topology=topology,
        collective=collective,
        parallelism=parallelism,
        stock_network=NetworkConfig(),
        network=network,
        runner=runner,
        intra_server=intra_h100_nvlink(),
        stock_topology=stock_topology,
    )


def scenario_profile_a100_rail(
    *,
    servers: int,
    collective: CollectiveConfig,
    parallelism: ParallelismConfig,
    network: NetworkConfig | None = None,
    runner: RunnerConfig | None = None,
) -> Scenario:
    """Scenario profile: A100 8-GPU servers + rail-optimized topology + A100 NVLink."""
    cluster = cluster_a100_8gpu(servers)
    topology = topology_rail_optimized(servers=cluster.servers, gpus_per_server=cluster.gpus_per_server)
    return _named_profile_scenario(
        "a100_rail",
        cluster=cluster,
        topology=topology,
        collective=collective,
        parallelism=parallelism,
        stock_network=NetworkConfig(),
        network=network,
        runner=runner,
        intra_server=intra_a100_nvlink(),
    )


def scenario_profile_a100_fattree(
    *,
    servers: int,
    collective: CollectiveConfig,
    parallelism: ParallelismConfig,
    oversub: int = 2,
    network: NetworkConfig | None = None,
    runner: RunnerConfig | None = None,
) -> Scenario:
    """Scenario profile: A100 8-GPU servers + fat-tree topology + A100 NVLink."""
    cluster = cluster_a100_8gpu(servers)
    stock_topology = topology_fat_tree(
        servers=cluster.servers,
        gpus_per_server=cluster.gpus_per_server,
        oversub=2,
    )
    topology = stock_topology if oversub == 2 else topology_fat_tree(
        servers=cluster.servers,
        gpus_per_server=cluster.gpus_per_server,
        oversub=oversub,
    )
    return _named_profile_scenario(
        "a100_fattree",
        cluster=cluster,
        topology=topology,
        collective=collective,
        parallelism=parallelism,
        stock_network=NetworkConfig(),
        network=network,
        runner=runner,
        intra_server=intra_a100_nvlink(),
        stock_topology=stock_topology,
    )


def scenario_profile_a800_rail(
    *,
    servers: int,
    collective: CollectiveConfig,
    parallelism: ParallelismConfig,
    network: NetworkConfig | None = None,
    runner: RunnerConfig | None = None,
) -> Scenario:
    """Scenario profile: A800 8-GPU servers + rail-optimized topology + A800 NVLink."""
    cluster = cluster_a800_8gpu(servers)
    topology = topology_rail_optimized(servers=cluster.servers, gpus_per_server=cluster.gpus_per_server)
    return _named_profile_scenario(
        "a800_rail",
        cluster=cluster,
        topology=topology,
        collective=collective,
        parallelism=parallelism,
        stock_network=NetworkConfig(),
        network=network,
        runner=runner,
        intra_server=intra_a800_nvlink(),
    )


def scenario_profile_a800_fattree(
    *,
    servers: int,
    collective: CollectiveConfig,
    parallelism: ParallelismConfig,
    oversub: int = 2,
    network: NetworkConfig | None = None,
    runner: RunnerConfig | None = None,
) -> Scenario:
    """Scenario profile: A800 8-GPU servers + fat-tree topology + A800 NVLink."""
    cluster = cluster_a800_8gpu(servers)
    stock_topology = topology_fat_tree(
        servers=cluster.servers,
        gpus_per_server=cluster.gpus_per_server,
        oversub=2,
    )
    topology = stock_topology if oversub == 2 else topology_fat_tree(
        servers=cluster.servers,
        gpus_per_server=cluster.gpus_per_server,
        oversub=oversub,
    )
    return _named_profile_scenario(
        "a800_fattree",
        cluster=cluster,
        topology=topology,
        collective=collective,
        parallelism=parallelism,
        stock_network=NetworkConfig(),
        network=network,
        runner=runner,
        intra_server=intra_a800_nvlink(),
        stock_topology=stock_topology,
    )


class GroupProfile(NamedTuple):
    channels: int
    ring: Optional[Mapping[str, Tuple[float, float]]]
    pat_simple: Optional[Tuple[float, float]]


# NCCL 2.30.7, H800 rail, one rank per server. The scenario requests 16 channels,
# but each TP8 x DP2 subcommunicator reported two collective channels.
_H800_DP2 = GroupProfile(
    2, MappingProxyType({"LL": (11.6, 24.0), "LL128": (22.5, 44.2), "Simple": (22.4, 48.0)}),
    (17.6, 36.0),
)


def h800_rail_domain(scenario: Scenario) -> Optional[str]:
    """Identify the measured TP8 rail and full-world communicators by layout."""
    c = scenario.collective
    servers = scenario.cluster.servers
    if (scenario.scenario_profile != "h800_rail" or not getattr(scenario, "_profile_is_builtin", False)
            or scenario.overridden_hardware_fields or servers not in (2, 4)
            or scenario.cluster != cluster_h800_8gpu(servers)
            or (c.nchannels != 16 and not (servers == 2 and c.nchannels == _H800_DP2.channels))):
        return None
    ranks = tuple(c.participant_ranks or ())
    tp8 = scenario.parallelism == ParallelismConfig(tp=8, dp=servers)
    if tuple(c.domain_dims) == ("EP",) and servers == 4:
        if ranks == tuple(range(32)) or (not ranks and scenario.parallelism == ParallelismConfig(ep=32)):
            return "EP32"
    if not tp8 or tuple(c.domain_dims) != ("DP",):
        return None
    if ranks:
        if ranks != tuple(range(ranks[0], servers * 8, 8)) or len(ranks) != servers:
            return None
    elif tuple(d for d in c.placement_order if d in ("TP", "DP")) != ("TP", "DP"):
        return None
    return f"DP{servers}"


def grouped_profile(scenario: Scenario) -> Optional[GroupProfile]:
    """Only the two-rank communicator has a measured protocol selection record."""
    c = scenario.collective
    sizes = grouped_allgather_bytes(c.kind, c.tensor_bytes, c.rank_tensor_bytes)
    if c.allgather_model != "nccl_ring" or sizes is None or not 2 <= len(sizes) <= 4:
        return None
    domain = h800_rail_domain(scenario)
    if domain == "DP2":
        return _H800_DP2
    if domain in ("DP4", "EP32"):
        return GroupProfile(c.nchannels, None, None)
    return None


# Rank-zero ring all-gather tuning observations from the H200 EP dispatch communicators.
# Entries are (latency in us, bandwidth in GB/s); zero bandwidth disables a protocol.
_RING_ALLGATHER_RECORDS = MappingProxyType({
    "h200_rail": MappingProxyType({
        (16, 2, 16): MappingProxyType({"LL": (23.3, 41.6), "LL128": (0, 0), "Simple": (70.0, 204.8)}),
        (32, 4, 16): MappingProxyType({"LL": (42.7, 21.1), "LL128": (0, 0), "Simple": (145.6, 198.2)}),
    }),
})


def ring_allgather_record(profile, num_ranks, num_servers, nchannels):
    if _number_kind(nchannels) != "i":
        return None
    key = (num_ranks, num_servers, int(nchannels))
    return copy_ring_tuning_record(_RING_ALLGATHER_RECORDS.get(profile, {}).get(key))


def resolve_ring_tuning_record(
    profile_name: Optional[str],
    *,
    gpus_per_server: int,
    collective: CollectiveConfig,
    parallelism: ParallelismConfig,
) -> Optional[Dict[str, Tuple[float, float]]]:
    """Ring AG and RS share nRanks * rank_bytes, latency, bandwidth and channel thresholds
    (NCCL v2.30.7-1 enqueue.cc:91-102,2091-2096; graph/tuning.cc:289-329,588-593).
    """
    if (
        not is_builtin_scenario_profile(profile_name)
        or not is_ag_rs_ring(collective.kind, collective.allgather_model, collective.reducescatter_model)
    ):
        return None
    stock_gpus = _BUILTIN_PROFILE_GPUS_PER_SERVER.get(profile_name)
    if _number_kind(gpus_per_server) != "i" or int(gpus_per_server) != stock_gpus:
        return None
    gpus_per_server = int(gpus_per_server)
    sizes = asdict(parallelism)
    if any(_number_kind(size) != "i" or int(size) <= 0 for size in sizes.values()):
        return None
    nodes = prod(int(size) for size in sizes.values())
    if nodes > INT32_MAX or nodes % gpus_per_server != 0 or gpus_per_server % int(sizes["tp"]) != 0:
        return None
    if (collective.rank_tensor_bytes is not None
            and not _ranked_profile_layout_fits(parallelism, gpus_per_server, collective=collective)):
        return None
    if collective.participant_ranks:
        try:
            ranks = participant_group(collective.participant_ranks, nodes=nodes, tensor_bytes=None)
        except ValueError:
            return None
    else:
        dim_sizes = {k.upper(): int(v) for k, v in sizes.items()}
        if (
            not collective.domain_dims
            or not collective.placement_order
            or not all(d in dim_sizes for d in collective.domain_dims)
        ):
            return None
        ranks = first_domain_group(
            placement_order=normalize_placement_order(collective.placement_order),
            domain_dims=collective.domain_dims,
            dim_sizes=dim_sizes,
        ) or (0,)
    if not ranks or not all(type(r) is int and 0 <= r < nodes for r in ranks):
        return None
    return ring_allgather_record(
        profile_name,
        len(ranks),
        len({r // gpus_per_server for r in ranks}),
        collective.nchannels,
    )


_BUILTIN_PROFILE_BUILDERS = (
    ("h100_rail", scenario_profile_h100_rail, cluster_h100_8gpu),
    ("h100_fattree", scenario_profile_h100_fattree, cluster_h100_8gpu),
    ("h800_rail", scenario_profile_h800_rail, cluster_h800_8gpu),
    ("h800_fattree", scenario_profile_h800_fattree, cluster_h800_8gpu),
    ("h200_rail", scenario_profile_h200_rail, cluster_h200_8gpu),
    ("a100_rail", scenario_profile_a100_rail, cluster_a100_8gpu),
    ("a100_fattree", scenario_profile_a100_fattree, cluster_a100_8gpu),
    ("a800_rail", scenario_profile_a800_rail, cluster_a800_8gpu),
    ("a800_fattree", scenario_profile_a800_fattree, cluster_a800_8gpu),
)
_BUILTIN_SCENARIO_PROFILES = MappingProxyType({name: builder for name, builder, _ in _BUILTIN_PROFILE_BUILDERS})
_BUILTIN_PROFILE_GPUS_PER_SERVER = MappingProxyType({
    name: cluster(1).gpus_per_server for name, _, cluster in _BUILTIN_PROFILE_BUILDERS
})

_SCENARIO_PROFILE_REGISTRY: Dict[str, ScenarioProfileBuilder] = dict(_BUILTIN_SCENARIO_PROFILES)


def is_builtin_scenario_profile(name: Optional[str]) -> bool:
    """Return True only when *name* still maps to its original built-in profile builder."""
    return (
        name is not None
        and name in _BUILTIN_SCENARIO_PROFILES
        and _SCENARIO_PROFILE_REGISTRY.get(name) is _BUILTIN_SCENARIO_PROFILES[name]
    )


def list_scenario_profiles() -> Tuple[str, ...]:
    """Return all registered scenario profile names."""
    return tuple(sorted(_SCENARIO_PROFILE_REGISTRY.keys()))


def _get_raw_scenario_profile_builder(name: str) -> ScenarioProfileBuilder:
    """Fetch the raw registered profile builder without rebinding scenario_profile."""
    if name not in _SCENARIO_PROFILE_REGISTRY:
        raise KeyError(f"unknown scenario profile {name!r}; available={list_scenario_profiles()}")
    return _SCENARIO_PROFILE_REGISTRY[name]


def get_scenario_profile_builder(name: str) -> ScenarioProfileBuilder:
    """Fetch a scenario profile builder by name, binding the returned Scenario to *name*."""
    raw = _get_raw_scenario_profile_builder(name)
    if is_builtin_scenario_profile(name):
        return raw

    def _bound_builder(*args: Any, **kwargs: Any) -> Scenario:
        sc = raw(*args, **kwargs)
        if isinstance(sc, Scenario):
            cur_builtin = is_builtin_scenario_profile(name)
            if (
                sc.scenario_profile != name
                or not cur_builtin
                or getattr(sc, "_profile_is_builtin", None) is not cur_builtin
            ):
                return replace(sc, scenario_profile=name)
        return sc

    return _bound_builder


def register_scenario_profile(name: str, builder: ScenarioProfileBuilder, *, overwrite: bool = False) -> None:
    """
    Register a custom scenario profile builder at runtime.
    This allows downstream simulators to inject their own environment-specific profiles.
    """
    if not overwrite and name in _SCENARIO_PROFILE_REGISTRY:
        raise ValueError(f"scenario profile {name!r} already exists; pass overwrite=True to replace")
    _SCENARIO_PROFILE_REGISTRY[name] = builder



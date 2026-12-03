# collective-sim Integration API

`collective_sim_core` is a compatibility-first Python API layered on top of `htsim_runner.py`.

- Default behavior preserves legacy semantics.
- New intra-server NVLink estimation is opt-in via `intra_server.model=nvlink_analytic`.

## Minimal Usage

```python
from collective_sim_core import predict_collective_time

scenario = {
    "cluster": {"servers": 8, "gpus_per_server": 8},
    "parallelism": {"tp": 8, "cp": 1, "dp": 8, "ep": 1},
    "topology": {"kind": "rail", "spines": 8, "servers_per_tor": 8, "paths": 8},
    "collective": {
        "kind": "allreduce",
        "tensor_bytes": 268435456,
        "domain_dims": ["DP"],
        "placement_order": ["TP", "CP", "DP", "EP"],
    },
    "intra_server": {"model": "legacy_fabric"},
}

res = predict_collective_time(scenario, repo_root="/data/collective-sim")
print(res["predicted_time_ms"])
```

## NVLink Analytic Mode

```python
scenario["intra_server"] = {
    "model": "nvlink_analytic",
    "nvlink_one_way_bw_GBps": 450.0,  # one-way bandwidth (GB/s)
    "nvlink_latency_us": 0.5,
    "nvlink_efficiency": 0.8,
}
scenario["collective"]["exclude_intra_server"] = True
```

NVLink parameter semantics:
- `nvlink_one_way_bw_GBps` is **single-direction (one-way)** bandwidth in GB/s.
- In `nvlink_analytic` mode, all NVLink parameters are used:
  - `nvlink_one_way_bw_GBps`
  - `nvlink_latency_us`
  - `nvlink_efficiency`
- `combine_rule` is selected by collective algorithm, not by `intra_server` config:
  - default `sum` for `allgather/reducescatter + hierarchical`
  - default `max` for others
  - optional override via `collective.intra_server_combine_rule`
- Constraint:
  - when `intra_server.model="nvlink_analytic"`, you must set `collective.exclude_intra_server=True`

For `nccl_ring` all-gather and reduce-scatter, `tensor_bytes` counts whole logical bytes per
rank: `8192.0` is accepted as a scalar, but `8192.5` is rejected. Across servers, a scalar
or one-element payload uses the communicator's recorded ring plan when available; without
a record it splits evenly over channels. A grouped all-gather uses the planner's LL fallback
when there is no record. The runner frames each planned stripe once:
LL sends 16 bytes per 8 data bytes, LL128 sends 2048 per 1920, with partial units rounded up.
Simple and unplanned scalar stripes keep their original length. Each byte-vector element
is bounded by `UINT64_MAX` (`2**64 - 1`), including a one-element vector. Across servers, lowering a scalar
`nccl_ring` payload to network flows limits it to `nchannels * UINT64_MAX` logical bytes.
Each emitted network flow must fit in `UINT64_MAX` bytes after framing and rounding to whole
packets. A single-server collective with `exclude_intra_server=True` emits no cross-server
flows, so this cross-server scalar limit does not apply.

An anonymous scenario dictionary can supply a top-level `ring_tuning_record` to select the ring protocol.
Combining a non-`None` `ring_tuning_record` with a named `scenario_profile` raises `ValueError`.

A timed local hop submits its framed stripe to the sending GPU. Concurrent copies share that
GPU's one-way bandwidth equally until serialization ends; propagation adds latency without
occupying the sender. Traffic matrices express these components as `intra_server_tx_ps` and
`intra_server_lat_ps`. The legacy `intra_server_ps` still specifies a fixed delay. Neither
format contributes to the cross-server byte total.

## Common Scenario Profiles (H100/H800 + Rail/Fat-Tree)

```python
from collective_sim_core import (
    cluster_h100_8gpu,
    intra_h100_nvlink,
    predict_collective_time,
    scenario_template,
    topology_rail_optimized,
)
from collective_sim_core.schema import CollectiveConfig, ParallelismConfig

cluster = cluster_h100_8gpu(servers=16)
topology = topology_rail_optimized(servers=cluster.servers, gpus_per_server=cluster.gpus_per_server)
collective = CollectiveConfig(
    kind="allreduce",
    tensor_bytes=256 * 1024 * 1024,
    domain_dims=("DP",),
    placement_order=("TP", "CP", "DP", "EP"),
)

scenario = scenario_template(
    cluster=cluster,
    topology=topology,
    collective=collective,
    parallelism=ParallelismConfig(tp=8, cp=1, dp=16, ep=1),
    intra_server=intra_h100_nvlink(),
)

res = predict_collective_time(scenario, repo_root="/data/collective-sim")
print(res["predicted_time_ms"])
```

Scenario profile notes:
- Scenario profiles are starter templates, not calibrated golden values.
- For production use, calibrate NVLink/network params with your measurement data.
- Built-in profiles cover common 8-GPU SXM servers: H100/H800/A100/A800.

## Scenario Profile Registry (Extensible)

You can discover built-in scenario profiles and register custom ones:

```python
from collective_sim_core import (
    get_scenario_profile_builder,
    list_scenario_profiles,
    register_scenario_profile,
)
from collective_sim_core.schema import CollectiveConfig, ParallelismConfig, Scenario

print(list_scenario_profiles())  # ("a100_fattree", "a100_rail", "a800_fattree", "a800_rail", "h100_fattree", "h100_rail", "h800_fattree", "h800_rail")

builder = get_scenario_profile_builder("h100_rail")
scenario = builder(
    servers=16,
    collective=CollectiveConfig(
        kind="allreduce",
        tensor_bytes=256 * 1024 * 1024,
        domain_dims=("DP",),
        placement_order=("TP", "CP", "DP", "EP"),
    ),
    parallelism=ParallelismConfig(tp=8, cp=1, dp=16, ep=1),
)

def my_lab_scenario_profile(*, servers, collective, parallelism, **kwargs) -> Scenario:
    # build your own scenario here...
    return builder(servers=servers, collective=collective, parallelism=parallelism)

register_scenario_profile("my_lab_h100_rail", my_lab_scenario_profile)
```

## Output Contract

- `predicted_time_ms`: final predicted time
- `breakdown.network_ms`: network makespan from legacy runner
- `breakdown.intra_server_ms`: analytic intra-server estimate (0 for legacy mode)
- `breakdown.combine_rule`: max/sum/phase
- `assumptions`: key modeling assumptions

## tensor_bytes Semantics

The meaning of `tensor_bytes` differs by collective kind, following the same convention as
`htsim_runner.py`:

| `kind` | `tensor_bytes` represents | Ring traffic per rank |
|---|---|---|
| `allreduce` | Total tensor size `T` | `2*(n-1)/n * T` |
| `allgather` | **Per-rank input** `x` (output = `x*n`) | `(n-1)*x` |
| `reducescatter` | **Per-rank output** `x` (input = `x*n`) | `(n-1)*x` |
| `alltoall` | Total outgoing data per rank `T` (per-peer = `T/n`) | `(n-1)/n * T` |
| `p2p` / `t2g` | Direct transfer size | — |

> **Note:** `allgather` and `reducescatter` use per-rank (not total) tensor size.
> For a TP=8 allgather over a 1 GiB activation, set `tensor_bytes = 1GiB / 8 = 128 MiB`.

## Network Config

`network` is optional; all fields have sensible defaults for 400G clusters:

```python
scenario["network"] = {
    "linkspeed_mbps": 400000,  # per-link bandwidth in Mbps (default: 400 Gbps)
    "mtu": 9216,               # jumbo frame MTU in bytes
    "q": 256,                  # queue depth in packets
    "cwnd": 64,                # congestion window in packets
    "rail_selection": "sender_gpu",  # NIC a server sends a cross-server flow through
}
```

`rail_selection` is `sender_gpu` (the sending GPU's own NIC, the default) or `receiver_gpu` (the NIC with the
receiving GPU's index, so both ends of the flow are on one rail). The `h200_rail` profile sets `receiver_gpu`.
A scenario rejects any other value. In a raw runner spec a `null` in this field is an unset field, so the
default applies unless `--rail-selection` is given; any other unknown value is rejected before the runner
writes an input. `receiver_gpu` is not defined for the runner's `mixnet` topology, which picks the gateway
node of a flow itself. With a fabric read from a file (`rail3`, `rail_ocs`, `rail_ocs3`) and either value, the
runner requires the server size the simulator takes from the file to equal the job's `gpus_per_server`. The runner
reads the file before the simulator does, so a file that is not a regular file, such as a pipe, is rejected.
That size comes from the file's last line whose first field is `GpusPerServer`, where a line ends only at a line
feed and fields are split at each single space. The line's second field is read as the simulator reads it
(`(uint32_t)std::stoul`); a line without a second field, or with one that conversion cannot read, is
rejected. A `rail_ocs` or `rail_ocs3` file without such a line has eight, and a `rail3` file without one is
rejected. A run rejected by the rail selection or server size check may create a missing `--out-dir`,
writes no input, and leaves existing files there as they are. The simulator checks the rest of the file
after the runner has written its input. It exits with status 1 and a message naming its reader when a key it
knows has no value, when conversion cannot read a value, when a text or decimal-fraction value is longer than
its memory can hold, or when a read fails before the end of the file; a file it rejects can still replace an
earlier input. A key has no value when nothing, or a single space, follows it on its line. Two spaces after a key
give an empty value and leave the rest of the line unread: conversion cannot read an empty number, and an empty
`OcsQueueType` clears any earlier one: the ordinary `fifo` queue is used when `OcsNoDrop` is 0, and a nonzero
`OcsNoDrop` selects the no-drop queue whatever the queue type. The runner and the simulator keep
only a line's key, the whole value of a known key whose value is text or a decimal fraction, and the part of an
unsigned value that decides the number; they read past the rest, so a comment, other text or an unsigned value
of any length costs them no memory. Memory the run needs after the file is read, including for a value it
kept, is outside these checks. Both checks assume the file does not change while the run reads it.

To model 800G NICs, set `linkspeed_mbps=800000`.

## Required Collective Fields

`collective.domain_dims` and `collective.placement_order` are required.
They directly define communication scope and rank-to-layout mapping.
The public `CollectiveConfig` removes repeated placement dimensions, keeping their first
occurrence. A raw runner `--placement-order` override rejects repeated dimension names.

For `kind="p2p"`, you can optionally set:

- `collective.p2p_src_index`
- `collective.p2p_dst_index`
- `collective.p2p_direction` (`0->1` / `1->0` / `bidir`)

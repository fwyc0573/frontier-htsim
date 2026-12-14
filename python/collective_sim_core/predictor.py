from __future__ import annotations

from pathlib import Path
import math
from typing import Any, Dict, Union

from .intra_server_model import (
    _compute_g_in_group,
    _compute_n_group,
    estimate_intra_server_ms,
    estimate_plan_local_ms,
    reject_mixed_group_placement,
)
from .runner import run_htsim_runner
from .h800_service import estimate_service_ms
from .schema import Scenario


def completed_network_ms(payload):
    """Require a nonempty workload to finish every flow before using its makespan."""
    expected,finished=payload.get("expected_flows"),payload.get("finished_flows")
    makespan=float(payload.get("makespan_us",float("nan")))
    if (type(expected) is not int or expected <= 0 or type(finished) is not int or
            finished != expected or not math.isfinite(makespan) or makespan <= 0):
        raise ValueError(f"HTSIM pricing requires all flows and a positive finite completed makespan; "
                         f"finished {finished} of {expected} flows, makespan {makespan} us")
    return makespan/1000


def predict_collective_time(
    scenario: Union[Scenario, Dict[str, Any]],
    *,
    repo_root: Union[str, Path, None] = None,
) -> Dict[str, Any]:
    sc = scenario if isinstance(scenario, Scenario) else Scenario.from_dict(scenario)
    sc.validate()

    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    if sc.collective.plan is not None:
        local_rank_ms, remainder_ms = estimate_plan_local_ms(sc)
        tp_only = sc.collective.plan["phase"] in ("shared_tp", "routed_tp")
        payload = {} if tp_only else run_htsim_runner(
            repo_root=root, spec=sc.to_runner_spec(), out_dir=sc.runner.out_dir)
        network_ms = 0.0 if tp_only else completed_network_ms(payload)
        total = network_ms + max(local_rank_ms) + remainder_ms
        return {
            "predicted_time_ms": total,
            "breakdown": {"network_ms": network_ms, "local_rank_ms": local_rank_ms,
                          "intra_server_ms": max(local_rank_ms), "remainder_ms": remainder_ms,
                          "combined_ms": total, "combine_rule": "sum"},
            "assumptions": {"network": "joint8rails_ordered_tensor_root_element_stripes",
                            "local": "calibrated_full_device_tp8" if tp_only else "measured_copy_add_hbm_proxy",
                            "remainder": "fitted_effective_remainder_not_isolated_protocol",
                            "overlap": "none", "evidence_kind": sc.collective.local_parameters["evidence_kind"]},
            "raw_runner_payload": payload,
        }
    reject_mixed_group_placement(sc)
    # The NVLink estimate needs no run, so a rejected one stops before any input is written.
    intra_ms, intra_assumptions = estimate_intra_server_ms(sc)
    ranked = sc.collective.rank_tensor_bytes
    if ranked is not None and not any(map(any, ranked)):
        payload = {"rank_tensor_bytes": [list(row) for row in ranked], "expected_flows": 0, "finished_flows": 0,
                   "makespan_us": 0.0, "makespan_s": 0.0, "tm_total_bytes": 0, "sender_drain_us": None,
                   "metrics": {}}
    else:
        payload = run_htsim_runner(repo_root=root, spec=sc.to_runner_spec(), out_dir=sc.runner.out_dir)

    # A workload without flows is an explicit no-op; any other prices only once every flow finished.
    raw_network_ms = 0.0 if payload.get("expected_flows") == 0 else completed_network_ms(payload)
    network_ms = _effective_network_ms(
        raw_network_ms=raw_network_ms,
        scenario=sc,
    )
    combine_rule = _resolve_combine_rule(sc)
    combined_ms = _combine_time_ms(
        network_ms=network_ms,
        intra_ms=intra_ms,
        scenario=sc,
        combine_rule=combine_rule,
    )

    warnings: list[str] = []
    if (
        sc.intra_server.model in ("legacy_fabric", "ignore")
        and sc.collective.exclude_intra_server
        and raw_network_ms < 0.001
    ):
        g = _compute_g_in_group(sc)
        n = _compute_n_group(sc)
        if g > 1 and g == n:
            warnings.append(
                f"Domain group is fully intra-server (g={g}, n={n}) but "
                f"intra_server.model='{sc.intra_server.model}' returns 0ms. "
                f"Consider setting intra_server.model='nvlink_analytic' for "
                f"meaningful intra-server time estimation."
            )
    if raw_network_ms != network_ms:
        warnings.append(
            "Ignored surrogate network makespan for a fully intra-server collective "
            "group because exclude_intra_server=True and intra_server.model is active."
        )

    result: Dict[str, Any] = {
        "predicted_time_ms": combined_ms,
        "breakdown": {
            "network_ms": network_ms,
            "raw_network_ms": raw_network_ms,
            "intra_server_ms": intra_ms,
            "combined_ms": combined_ms,
            "combine_rule": combine_rule,
        },
        "assumptions": {**intra_assumptions, **sc.allgather_group_diagnostics(), "combine_rule_source": "collective_algorithm"},
        "raw_runner_payload": payload,
    }
    service_ms = estimate_service_ms(sc) if network_ms else 0.0
    if service_ms:
        result["breakdown"]["transport_combined_ms"] = combined_ms
        result["breakdown"]["service_ms"] = service_ms
        result["assumptions"]["service"] = "h800_rail_fitted_residual"
        result["predicted_time_ms"] = result["breakdown"]["combined_ms"] = combined_ms + service_ms
    if warnings:
        result["warnings"] = warnings
    return result


def estimate_intra_server_allreduce_launch_overhead_us(scenario: Union[Scenario, Dict[str, Any]]) -> float:
    """Return the launch overhead the NVLink model adds to an all-reduce, after the checks of a priced run.

    A scenario whose model or group placement adds no NVLink transfer reports zero. A Step plan is
    rejected: its local service comes from its measured parameters, not from the NVLink model.
    """
    sc = scenario if isinstance(scenario, Scenario) else Scenario.from_dict(scenario)
    sc.validate()
    if sc.collective.plan is not None:
        raise ValueError("a Step plan takes its local service from collective.local_parameters, "
                         "not from the intra_server NVLink model")
    reject_mixed_group_placement(sc)
    _, assumptions = estimate_intra_server_ms(sc)
    return assumptions.get("estimated_allreduce_launch_overhead_us", 0.0)


def _effective_network_ms(*, raw_network_ms: float, scenario: Scenario) -> float:
    if _should_ignore_surrogate_network_ms(scenario):
        return 0.0
    return raw_network_ms


def _should_ignore_surrogate_network_ms(scenario: Scenario) -> bool:
    if scenario.intra_server.model in ("legacy_fabric", "ignore"):
        return False
    if not scenario.collective.exclude_intra_server:
        return False
    g = _compute_g_in_group(scenario)
    n = _compute_n_group(scenario)
    return g > 1 and g == n


def _combine_time_ms(*, network_ms: float, intra_ms: float, scenario: Scenario, combine_rule: str) -> float:
    model = scenario.intra_server.model
    if model in ("legacy_fabric", "ignore"):
        return network_ms
    if combine_rule == "sum":
        return network_ms + intra_ms
    if combine_rule == "phase":
        return network_ms + intra_ms
    return max(network_ms, intra_ms)


def _resolve_combine_rule(scenario: Scenario) -> str:
    # Allow explicit override at collective level.
    if scenario.collective.intra_server_combine_rule in ("max", "sum", "phase"):
        return str(scenario.collective.intra_server_combine_rule)

    ctype = scenario.collective.kind
    # Hierarchical allgather/reducescatter are staged with inter-server NIC communication,
    # so sum is a safer default than max.
    if ctype == "allgather" and scenario.collective.allgather_model in ("hierarchical", "hierarchical_ring"):
        return "sum"
    if ctype == "reducescatter" and scenario.collective.reducescatter_model in ("hierarchical", "hierarchical_ring"):
        return "sum"
    # Default heuristic for non-hierarchical collectives: overlap-friendly max.
    return "max"

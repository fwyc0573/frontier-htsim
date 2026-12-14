"""Fit nonnegative residual service costs on the frozen H800 training split.

Generate rows.csv with Frontier 5ce241b17 and transport-only htsim 50c9488.
Use both H800 DGX tables (v0.28.0 and step-5-preview), the h800_rail profile,
16 channels and cross-server cases. Run from the htsim checkout with
PYTHONPATH=python python tests/fit_h800_service.py /path/to/rows.csv.
Do not fit from a replay that already includes service time.
"""
import csv
import json
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import nnls

from collective_sim_core.h800_service import service_features
from collective_sim_core.scenario_profiles import _H800_DP2

samples = defaultdict(list)
with open(sys.argv[1]) as stream:
    for row in csv.DictReader(stream):
        if row["gate_slice"] not in ("t26", "t27") or row["split"] != "fit":
            continue
        n = int(row["group_size"])
        domain = row["group"].upper() + str(n)
        kind = {"all_gatherv": "allgather", "reduce_scatterv": "reducescatter"}[row["op"]]
        if row["rank_tensor_bytes"]:
            shards = json.loads(row["rank_tensor_bytes"])
        elif row["tensor_bytes"]:
            shards = [json.loads(row["tensor_bytes"])] * n
        else:
            size, remainder = divmod(int(row["max_input_bytes"]), n)
            if kind != "reducescatter" or remainder or row["method"] != "predict_reduce_scatter":
                raise ValueError(f"Missing shard geometry at {row['version']} line {row['line']}")
            shards = [[size]] * n
        key, features = service_features(domain, kind, shards, _H800_DP2)
        samples[key].append((*features, float(row["predicted_us"]), float(row["gate_measured_us"])))

assert sum(map(len, samples.values())) == 573
for key, group in sorted(samples.items()):
    data = np.array(group)
    transport, measured = data[:, -2:].T
    costs, _ = nnls(data[:, :-2] / measured[:, None], 1 - transport / measured)
    print(f"    {key!r}: {tuple(round(float(x), 6) for x in costs)},")

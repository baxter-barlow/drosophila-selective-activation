"""Checks that the stored single volleys of sensory spikes meet both conditions of Proposition 4.

The integer program that designed these volleys bounded, for every neuron k other than the
target j, the signed sum of the volley onto k plus the excitatory synapses from j onto k.
Proposition 4(ii) asks for the positive part of the volley's sum. This script recounts,
for each of the 667 volleys of the stronger kind, (i) that the volley delivers at least 162
synapses to its target and at most 161 to every other neuron, and (ii) that
max(sum onto k, 0) + max(synapses from j onto k, 0) is at most 161 for every other neuron.
Nothing is solved or simulated: it reads the stored volleys (sensory_volleys.csv, made
from the stored designs) and the connectivity file of the published model.

    ulimit -v 12000000; python -I check_sensory_volleys.py
"""

from __future__ import annotations
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[3]

import csv
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

DATA = Path(str(_REPO / "data"))
HERE = Path(__file__).resolve().parent


def main() -> None:
    roots = [row[0] for row in list(csv.reader((DATA / "shiu-model/Completeness_783.csv").open()))[1:]]
    place = {root: index for index, root in enumerate(roots)}
    table = pq.read_table(DATA / "shiu-model/Connectivity_783.parquet", columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    sender, receiver, count = (table.column(column).to_numpy() for column in range(3))
    size = len(roots)
    wiring = sparse.csc_matrix((count.astype(np.float64), (receiver, sender)), shape=(size, size))

    with (HERE / "sensory_volleys.csv").open() as handle:
        volleys = [row for row in csv.DictReader(handle) if row["volley_condition"].startswith("stronger")]
    isolates = bounded = outputs = outputs_bounded = 0
    worst = 0.0
    for row in volleys:
        target = place[row["root_id"]]
        driven = [place[root] for root in row["volley_root_ids"].split(";") if root]
        assert len(driven) == int(row["volley_n_neurons"]), row["root_id"]
        onto = np.asarray(wiring[:, driven].sum(axis=1)).ravel()
        own = np.asarray(wiring[:, target].todense()).ravel()
        others = np.ones(size, dtype=bool)
        others[target] = False
        first = onto[target] >= 162 and onto[others].max() <= 161
        load = np.maximum(onto, 0.0) + np.maximum(own, 0.0)
        second = load[others].max() <= 161
        worst = max(worst, float(load[others].max()))
        isolates += first
        bounded += first and second
        if row["output_with_address"] == "yes":
            outputs += 1
            outputs_bounded += first and second
    print(f"{len(volleys)} volleys of the stronger kind; isolating by the counts: {isolates}; meeting both conditions of Proposition 4: {bounded}")
    print(f"of these, output neurons: {outputs_bounded} of {outputs}; largest load on another neuron over all volleys: {worst:.0f}")


if __name__ == "__main__":
    main()

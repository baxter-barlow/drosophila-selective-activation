"""Checks from synapse counts that no stimulated partner of a held-out volley can fire twice.

The stored simulations of the 171 partner volleys with all synapses intact record which
neurons outside the volley fired, and not whether a stimulated partner fired a second
time. This script settles the second point by arithmetic: for every volley and every
stimulated partner it adds the synapses that the partner receives from the other
stimulated partners (the excitatory balance, if positive) and from the target (if
excitatory). If the sum is at most 161 for every partner, no partner can reach threshold
after its forced spike, by the argument of Proposition 4(ii) applied to the stimulated
neurons. Nothing is simulated or optimized; the script reads the stored volleys and the
connectivity file of the published model.

    ulimit -v 12000000; python -I check_partner_volleys.py

Result on 2026-12-11: 171 volleys, 786 stimulated partners; the largest sum is 128
(median over volleys of the largest sum: 9). All 147 volleys after which no other neuron
fired with all synapses intact are therefore addresses in the strict sense.
"""

from __future__ import annotations
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[3]

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DATA = Path(str(_REPO / "data"))
RUNS = DATA / "fly-runs/search-2026-12-08/sync-probe/contrast"
THRESHOLD = 161  # the largest whole number of synapses below the threshold of 161.63


def main() -> None:
    table = pq.read_table(DATA / "shiu-model/Connectivity_783.parquet", columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    sender, receiver, count = (table.column(place).to_numpy() for place in range(3))
    test = json.loads((RUNS / "xa-test-testA.json").read_text())
    robust = {entry["output"]: entry for entry in json.loads((RUNS / "xa-robust-testA.json").read_text())}

    volleys = []
    for entry in test:
        level = next(level for level in entry["levels"] if level["k"] == 2)
        if not level["found"]:
            continue
        picked = robust[entry["output"]]["levels"]["exact"]["picked"]
        assert len(picked) == level["made"], entry["output"]
        volleys.append((entry["output"], picked, level["free_others"] == 0))
    stimulated = {neuron for _target, picked, _alone in volleys for neuron in picked}

    received: dict[int, dict[int, float]] = {}
    wanted = np.isin(receiver, np.fromiter(stimulated, dtype=receiver.dtype))
    for source, sink, synapses in zip(sender[wanted], receiver[wanted], count[wanted]):
        received.setdefault(int(sink), {})[int(source)] = float(synapses)

    largest = []
    for target, picked, _alone in volleys:
        worst = 0.0
        for partner in picked:
            row = received.get(partner, {})
            from_volley = sum(row.get(other, 0.0) for other in picked if other != partner)
            worst = max(worst, max(from_volley, 0.0) + max(row.get(target, 0.0), 0.0))
        largest.append(worst)
    alone = [worst for worst, (_target, _picked, intact) in zip(largest, volleys) if intact]
    print(f"{len(volleys)} volleys, {len(stimulated)} stimulated partners")
    print(f"largest sum on a stimulated partner: {max(largest):.0f} (median over volleys {float(np.median(largest)):.0f}); threshold {THRESHOLD}")
    print(f"volleys after which no other neuron fired, all synapses intact: {len(alone)}; of these, no partner can fire twice: {sum(worst <= THRESHOLD for worst in alone)}")


if __name__ == "__main__":
    main()

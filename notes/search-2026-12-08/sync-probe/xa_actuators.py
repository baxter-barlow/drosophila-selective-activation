"""Development, a first look, the wiring only (no run of the brain, no marks; nothing this file prints is evidence):
the senses are ONE set of actuators. From which neurons can a chosen output be commanded?

The thought (2026-12-10, on the user's request to think of the problem in another way). Every statement of the
first-synapse theory holds for ANY set of neurons that are made to spike from outside: nothing in Proposition 1 or in
the certificate of section 4f uses that they are sensory. So the question "which outputs can be made the first neuron
to fire" can be put to any set of actuators, and the answer is a property of the wiring. Here it is put to two sets
for each output X, with one spike of each actuator at most (a volley; the relaxed programme, so a count from this
file is an upper bound in whole neurons and a statement about the wiring only):

    senses     the sensory neurons (what the rest of this folder is about);
    partners   X's own exciting partners, the neurons one synapse before it (outputs left out: they are not tools).

and for two demands:

    strict     no other neuron reaches a threshold before or with X, the actuators themselves included (an actuator
               that the others lift over threshold would spike by itself);
    outputs    no other OUTPUT does (the interior free).

usage: python -I xa_actuators.py <name> [processes] [first so many outputs]   -> contrast/xa-actuators-<name>.json
"""
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[3]
import json
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

ROOT = pathlib.Path(str(_REPO))
sys.path.insert(0, str(ROOT / "notes" / "method-2026-12-09"))
import lit  # noqa: E402   (Primary's module: the wiring as it loads it; read only)

OUT = ROOT / "data" / "fly-runs" / "search-2026-12-08" / "sync-probe" / "contrast"
UNDER, OVER = 161.0, 162.0
TRAINS = 4.76                         # what a regular train of 150 a second gives, in spikes' worth of steady potential
SHARED = {}


def setting():
    if not SHARED:
        s = lit.setup()
        SHARED.update(W=s["W"], Wc=s["W"].tocsc(), n=s["n"], is_output=s["is_output"], is_sensory=s["is_sensory"])
    return SHARED


def best(X, cols, rows_wanted, box=1.0, fewest=False):
    """The most the actuators `cols` can put on X (each between 0 and `box` spikes' worth) while every neuron of
    `rows_wanted` stays at UNDER or less. With fewest: the least total of the actuators that still puts OVER on X, and
    how many actuators that solution uses (None, None if it cannot be done)."""
    g = setting()
    if len(cols) == 0:
        return (None, None) if fewest else 0.0
    sub = g["Wc"][:, cols].tocsr()
    gx = np.asarray(sub[int(X)].todense()).ravel()
    could = np.asarray(sub.maximum(0).sum(axis=1)).ravel() * box
    binding = np.flatnonzero(rows_wanted & (could > UNDER))
    binding = binding[binding != X]
    if fewest:
        a_ub = sparse.vstack([sub[binding], sparse.csr_matrix(-gx[None, :])], format="csr")
        res = linprog(np.ones(len(cols)), A_ub=a_ub, b_ub=np.concatenate([np.full(len(binding), UNDER), [-OVER]]), bounds=(0.0, box), method="highs")
        return (float(res.fun), int((res.x > 1e-6).sum())) if res.status == 0 else (None, None)
    if len(binding) == 0:
        return float(np.maximum(gx, 0).sum()) * box
    res = linprog(-gx, A_ub=sub[binding], b_ub=np.full(len(binding), UNDER), bounds=(0.0, box), method="highs")
    return float(-res.fun) if res.status == 0 else float("nan")


def depths():
    """Synapses from the senses, by the shortest route over any connection: 0 for a sensory neuron."""
    g = setting()
    if "depth" not in g:
        depth = np.full(g["n"], 99, dtype=np.int64)
        depth[g["is_sensory"]] = 0
        frontier = np.flatnonzero(g["is_sensory"])
        d = 0
        while len(frontier):
            d += 1
            reached = np.unique(g["Wc"][:, frontier].indices)
            frontier = reached[depth[reached] == 99]
            depth[frontier] = d
        g["depth"] = depth
    return g["depth"]


def one(X):
    g = setting()
    depth = depths()
    row = g["W"].getrow(int(X))
    exciting = row.indices[row.data > 0]
    senses = exciting[g["is_sensory"][exciting]]
    partners = exciting[~g["is_output"][exciting]]
    everyone = np.ones(g["n"], dtype=bool)
    out = dict(output=int(X), depth=int(depth[X]), sensory_partners=int(len(senses)), partners=int(len(partners)), synapses=float(row.data[row.data > 0].sum()))
    for label, cols in (("senses", senses), ("partners", partners)):
        # every neuron is judged, the actuators too: an actuator that the others lift over threshold would spike by itself
        out[f"{label}_strict"] = best(X, cols, everyone)
        out[f"{label}_outputs"] = best(X, cols, g["is_output"])
    # the profile: actuators are X's exciting partners that lie at most k synapses from the senses (strict demand)
    out["by_depth"], out["by_depth_trains"], out["used"] = [], [], []
    for k in range(0, 4):
        cols = partners[depth[partners] <= k]
        out["by_depth"].append(best(X, cols, everyone))
        out["by_depth_trains"].append(best(X, cols, everyone, box=TRAINS))         # regular trains up to 150 a second: 4.76 spikes' worth, steady
        out["used"].append(best(X, cols, everyone, fewest=True)[1])                 # one volley: how many actuators the leanest solution uses
    return out


def main():
    name = sys.argv[1]
    processes = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    g = setting()
    outputs = np.flatnonzero(g["is_output"])
    if len(sys.argv) > 3:
        outputs = outputs[:int(sys.argv[3])]
    began = time.time()
    with Pool(processes) as pool:
        results = pool.map(one, [int(x) for x in outputs], chunksize=8)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"xa-actuators-{name}.json").write_text(json.dumps(results))
    n = len(results)
    print(f"{name}: {n} outputs, one volley of the actuators (one spike each, the relaxed programme), {time.time() - began:.0f} s", flush=True)
    for label in ("senses", "partners"):
        for demand, words in (("strict", "no other neuron at a threshold, the actuators included"), ("outputs", "no other OUTPUT at a threshold")):
            got = sum(1 for r in results if r[f"{label}_{demand}"] >= OVER)
            print(f"   actuators: {label:8s}; {words}: {got} of {n} outputs can be put over threshold ({got / n:.3f})", flush=True)
    depth = depths()
    tally = np.bincount(depth[outputs].clip(max=8), minlength=9)
    print(f"   outputs at 1, 2, 3, 4, 5 and more synapses from the senses: {tally[1:5].tolist()} and {int(tally[5:].sum())}", flush=True)
    for k in range(0, 4):
        got = sum(1 for r in results if r["by_depth"][k] >= OVER)
        trains = sum(1 for r in results if r["by_depth_trains"][k] >= OVER)
        used = [r["used"][k] for r in results if r["used"][k] is not None]
        print(f"   actuators: the output's exciting partners at most {k} synapses from the senses (strict): one volley {got} of {n} ({got / n:.3f}); "
              f"trains up to 150 a second {trains} ({trains / n:.3f}); actuators in the leanest volley, quartiles {np.quantile(used, [0.25, 0.5, 0.75]).tolist() if used else []}", flush=True)
    print(f"   outputs with no exciting partner that is not an output: {sum(1 for r in results if r['partners'] == 0)}; exciting partners of an output, quartiles: "
          f"{np.quantile([r['partners'] for r in results], [0.25, 0.5, 0.75]).tolist()}", flush=True)


if __name__ == "__main__":
    main()

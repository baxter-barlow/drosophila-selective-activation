"""Control D: the held-out neurons that the partner test left undecided, put to the whole integer program.

In the test (xa_test.py, first held-out set) the integer program was given only the partners of the relaxed solution
and the 30 strongest partners. For 34 neurons the relaxation is feasible and that search found no volley. Here the
same program (fewest partners; 162 synapses or more on the target, 161 or fewer on every other neuron) is given every
eligible partner, with LIMIT seconds for each neuron. A volley that is found is simulated exactly as in the test: once
with the target's output synapses removed and once with all synapses intact, 200 ms each.

usage: python -I undecided.py [processes]     -> data/fly-runs/manuscript-controls-2026-12-11/undecided.json
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common  # noqa: E402

LIMIT = 900.0


def one(X: int) -> dict:
    import lit
    import xa_actuators as xa
    import xa_test as xt
    from tln.compiled import run_trial_quick

    g = xa.setting()
    s = lit.setup()
    depth = xa.depths()
    row = g["W"].getrow(X)
    exciting = row.indices[row.data > 0]
    partners = exciting[~g["is_output"][exciting]]
    cols = partners[depth[partners] <= 2]
    began = time.time()
    full = g["Wc"][:, cols].tocsr()
    gx = np.asarray(full[int(X)].todense()).ravel()
    heavy = np.flatnonzero(np.asarray(full.maximum(0).sum(axis=1)).ravel() > xt.UNDER)
    heavy = heavy[heavy != X]
    rows = sparse.vstack([full[heavy], sparse.csr_matrix(gx[None, :])], format="csr")
    res = milp(np.ones(len(cols)), constraints=LinearConstraint(rows, np.concatenate([np.full(len(heavy), -np.inf), [xt.OVER]]),
                                                                 np.concatenate([np.full(len(heavy), xt.UNDER), [np.inf]])),
               integrality=np.ones(len(cols)), bounds=Bounds(0, 1), options=dict(time_limit=LIMIT))
    out = dict(output=int(X), offered=int(len(cols)), binding=int(len(heavy)), status=int(res.status), seconds=round(time.time() - began, 1), found=False)
    if res.x is None:
        return out
    picked = cols[np.round(res.x) > 0.5]
    ok, on_target, most = xt.sums_ok(X, picked)
    kicks = [(xt.AT, int(i)) for i in picked]
    made = np.zeros(g["n"], dtype=bool)
    made[picked] = True
    nobody = np.empty(0, dtype=np.int64)
    arms = {}
    for arm, silenced in (("removed", np.array([X], dtype=np.int64)), ("intact", None)):
        trial = run_trial_quick(s["net"], nobody, np.empty(0), xt.STEPS * lit.STEP, np.random.default_rng(0), silenced, True, kicks)
        spikes = np.array(trial.spikes, dtype=np.int64).reshape(-1, 2)
        counts = np.bincount(spikes[:, 1], minlength=g["n"])
        others = np.flatnonzero((counts > 0) & ~made)
        others = others[others != X]
        arms[arm] = dict(target=int(counts[X]), others=int(len(others)), other_outputs=int(g["is_output"][others].sum()), twice=int((counts[picked] > 1).sum()))
    out.update(found=True, proved_fewest=bool(res.status == 0), sums_ok=bool(ok), on_target=on_target, most_elsewhere=most, made=int(len(picked)),
               picked=[int(i) for i in picked], runs=arms)
    return out


def main() -> None:
    import xa_actuators as xa

    processes = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    stored = json.loads((common.STORED / "contrast" / "xa-test-testA.json").read_text())
    todo = [r["output"] for r in stored if r["levels"][2]["relaxed"] and not r["levels"][2]["found"]]
    print(f"held-out neurons with a feasible relaxation and no volley from the restricted search: {len(todo)}; started {time.strftime('%H:%M:%S')}", flush=True)
    xa.setting()
    xa.depths()
    import lit

    lit.setup()
    results = []
    began = time.time()
    with Pool(processes) as pool:
        for k, r in enumerate(pool.imap_unordered(one, todo), 1):
            results.append(r)
            words = (f"a volley of {r['made']} partners; output removed: target {r['runs']['removed']['target']} spike(s), others {r['runs']['removed']['others']}; "
                     f"intact: others {r['runs']['intact']['others']}, partners firing twice {r['runs']['intact']['twice']}") if r["found"] else "no volley"
            print(f"   {k} of {len(todo)}: neuron {r['output']}, {r['offered']} partners offered, status {r['status']} in {r['seconds']} s; {words}; {time.time() - began:.0f} s", flush=True)
    common.DATA.mkdir(parents=True, exist_ok=True)
    (common.DATA / "undecided.json").write_text(json.dumps(results))
    found = [r for r in results if r["found"]]
    isolates = [r for r in found if r["sums_ok"] and r["runs"]["removed"]["target"] >= 1 and r["runs"]["removed"]["others"] == 0 and r["runs"]["removed"]["twice"] == 0]
    address = [r for r in isolates if r["runs"]["intact"]["target"] >= 1 and r["runs"]["intact"]["others"] == 0 and r["runs"]["intact"]["twice"] == 0]
    print(f"D1  neurons that gain an isolating volley: {len(isolates)} of {len(todo)} (a volley returned for {len(found)}, proved fewest for {sum(r['proved_fewest'] for r in found)})")
    print(f"D2  proved to have none (program infeasible): {sum(1 for r in results if not r['found'] and r['status'] == 2)}")
    print(f"D3  still undecided at {LIMIT:.0f} s: {sum(1 for r in results if not r['found'] and r['status'] != 2)}")
    print(f"D4  of the new volleys, addresses with all synapses intact: {len(address)} of {len(isolates)}; no other output neuron fires in "
          f"{sum(1 for r in isolates if r['runs']['intact']['other_outputs'] == 0)}; partners in a new volley, quartiles "
          f"{np.percentile([r['made'] for r in isolates], [25, 50, 75]).tolist() if isolates else []}, most {max([r['made'] for r in isolates], default=0)}")


if __name__ == "__main__":
    main()

"""The senses are one set of actuators: from which neurons can a chosen output be commanded alone? (theory note,
section 4i; marks AX1 onward, marks-xa1.md). One procedure for a part of the output cell types, frozen with the marks.

For every output X of the part and for k = 0, 1, 2:

    actuators   X's exciting partners that are not outputs and lie at most k synapses from the senses (the shortest
                route over any connection; 0: sensory neurons only).
    relaxed     the linear programme: each actuator between 0 and 1 spike, 162 synapses or more on X, 161 or fewer on
                every other neuron of the brain, the actuators themselves included. No solution: no volley of these
                actuators can do it (the programme in whole neurons is harder).
    volley      the same in whole neurons, fewest neurons: put to the relaxed solution's actuators and the KEEP
                strongest partners, LIMIT seconds at most. The sums are then checked in whole numbers over every neuron.
    run         the whole brain from rest, 200 ms: the chosen neurons are made to spike once, together, at step AT; X's
                own sending silenced. "Exact": X spikes, no neuron spikes that was not made to, and no chosen neuron
                spikes twice. A second run with X sending as well is read beside it.
    controls    two simple rules in place of the programme, judged by the same whole-number sums (which decide a single
                volley exactly): STRONGEST takes the actuators in order of their synapses onto X until 162 are reached;
                PRIVATE takes them in order of the share of their exciting synapses that goes to X.

usage: python -I xa_test.py run <part: development | testA> [processes]    -> contrast/xa-test-<part>.json  (written once)
       python -I xa_test.py read <part>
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
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

ROOT = pathlib.Path(str(_REPO))
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "notes" / "method-2026-12-09"))
import xa_actuators as xa  # noqa: E402
import design as theirs  # noqa: E402   (Primary's parts of the output cell types; read only)
from carve import labels  # noqa: E402

lit = xa.lit
OUT = xa.OUT
UNDER, OVER = 161.0, 162.0
STEPS, AT = 2000, 100
KEEP, LIMIT = 30, 15.0
DEPTHS = (0, 1, 2)


def sums_ok(X, picked):
    """In whole numbers, over every neuron of the brain: OVER or more on X and UNDER or fewer on every other neuron."""
    g = xa.setting()
    total = np.asarray(g["Wc"][:, picked].sum(axis=1)).ravel()
    on_target = float(total[X])
    total[X] = -np.inf
    return on_target >= OVER and float(total.max()) <= UNDER, on_target, float(total.max())


def volley(X, cols):
    """(the relaxed programme has a solution, the chosen actuators or None)."""
    g = xa.setting()
    full = g["Wc"][:, cols].tocsr()
    gfull = np.asarray(full[int(X)].todense()).ravel()
    heavy = np.flatnonzero(np.asarray(full.maximum(0).sum(axis=1)).ravel() > UNDER)
    heavy = heavy[heavy != X]
    relaxed = linprog(np.ones(len(cols)), A_ub=sparse.vstack([full[heavy], sparse.csr_matrix(-gfull[None, :])], format="csr"),
                      b_ub=np.concatenate([np.full(len(heavy), UNDER), [-OVER]]), bounds=(0.0, 1.0), method="highs")
    if relaxed.status != 0:
        return False, None
    keep = np.union1d(np.flatnonzero(relaxed.x > 1e-6), np.argsort(-gfull)[:KEEP])
    kept = cols[keep]
    sub = g["Wc"][:, kept].tocsr()
    gx = np.asarray(sub[int(X)].todense()).ravel()
    binding = np.flatnonzero(np.asarray(sub.maximum(0).sum(axis=1)).ravel() > UNDER)
    binding = binding[binding != X]
    rows = sparse.vstack([sub[binding], sparse.csr_matrix(gx[None, :])], format="csr")
    res = milp(np.ones(len(kept)), constraints=LinearConstraint(rows, np.concatenate([np.full(len(binding), -np.inf), [OVER]]),
                                                                np.concatenate([np.full(len(binding), UNDER), [np.inf]])),
               integrality=np.ones(len(kept)), bounds=Bounds(0, 1), options=dict(time_limit=LIMIT))
    if res.status != 0 or res.x is None:
        return True, None
    return True, kept[np.round(res.x) > 0.5]


def by_rule(X, cols, order):
    """The actuators in the given order until OVER synapses are on X; alone by the whole-number sums?"""
    g = xa.setting()
    onto = np.asarray(g["W"][int(X), cols].todense()).ravel()
    taken = []
    for i in order:
        taken.append(i)
        if onto[taken].sum() >= OVER:
            break
    if onto[taken].sum() < OVER:
        return False
    return bool(sums_ok(X, cols[taken])[0])


def one(X):
    from tln.compiled import run_trial_quick
    g = xa.setting()
    s = lit.setup()
    depth = xa.depths()
    X = int(X)
    row = g["W"].getrow(X)
    exciting = row.indices[row.data > 0]
    partners = exciting[~g["is_output"][exciting]]
    out = dict(output=X, levels=[])
    nobody = np.empty(0, dtype=np.int64)
    for k in DEPTHS:
        cols = partners[depth[partners] <= k]
        rec = dict(k=k, actuators_offered=int(len(cols)), relaxed=False, found=False, exact=False, strongest=False, private=False)
        if len(cols):
            rec["relaxed"], picked = volley(X, cols)
            onto = np.asarray(g["W"][X, cols].todense()).ravel()
            rec["strongest"] = by_rule(X, cols, np.argsort(-onto, kind="stable"))
            sends = np.asarray(g["Wc"][:, cols].maximum(0).sum(axis=0)).ravel()
            rec["private"] = by_rule(X, cols, np.argsort(-(onto / np.maximum(sends, 1.0)), kind="stable"))
            if picked is not None:
                ok, on_target, most = sums_ok(X, picked)
                kicks = [(AT, int(i)) for i in picked]
                made = np.zeros(g["n"], dtype=bool)
                made[picked] = True
                counts = np.zeros(g["n"], dtype=np.int64)
                trial = run_trial_quick(s["net"], nobody, np.empty(0), STEPS * lit.STEP, np.random.default_rng(0), np.array([X], dtype=np.int64), True, kicks)
                spikes = np.array(trial.spikes, dtype=np.int64).reshape(-1, 2)
                counts = np.bincount(spikes[:, 1], minlength=g["n"])
                others = np.flatnonzero((counts > 0) & ~made)
                others = others[others != X]
                free = run_trial_quick(s["net"], nobody, np.empty(0), STEPS * lit.STEP, np.random.default_rng(0), None, True, kicks)
                fs = np.array(free.spikes, dtype=np.int64).reshape(-1, 2)
                fc = np.bincount(fs[:, 1], minlength=g["n"])
                fo = np.flatnonzero((fc > 0) & ~made)
                fo = fo[fo != X]
                rec.update(found=True, sums_ok=bool(ok), on_target=on_target, most_elsewhere=most, made=int(len(picked)),
                           sensory_made=int(g["is_sensory"][picked].sum()), spikes_of_output=int(counts[X]), others=int(len(others)),
                           twice=int((counts[picked] > 1).sum()), free_others=int(len(fo)), free_other_outputs=int(g["is_output"][fo].sum()))
                rec["exact"] = bool(counts[X] >= 1 and len(others) == 0 and rec["twice"] == 0)
        out["levels"].append(rec)
    return out


def outputs_of(part):
    c = labels()
    kinds = theirs.parts()[part]
    return [int(o) for o in lit.OUTPUTS if str(c["kind"][o]) in kinds]


def read(part):
    results = json.loads((OUT / f"xa-test-{part}.json").read_text())
    n = len(results)
    lines = [f"{part}: {n} outputs"]
    exact_by = {}
    for place, k in enumerate(DEPTHS):
        level = [r["levels"][place] for r in results]
        found = [x for x in level if x["found"]]
        exact = [x for x in found if x["exact"]]
        exact_by[k] = len(exact)
        made = [x["made"] for x in exact]
        lines.append(f"   actuators at most {k} synapses from the senses: the relaxed programme has a solution for {sum(x['relaxed'] for x in level)}; a volley in whole neurons for "
                     f"{len(found)} (the sums right in whole numbers for {sum(x['sums_ok'] for x in found)}); the run exact for {len(exact)} ({len(exact) / n:.3f} of the outputs; "
                     f"{len(exact) / max(len(found), 1):.3f} of the volleys); neurons made to spike, quartiles {np.quantile(made, [0.25, 0.5, 0.75]).tolist() if made else []}")
        lines.append(f"      with the output sending too: no other neuron in {sum(1 for x in exact if x['free_others'] == 0)}, no other OUTPUT in "
                     f"{sum(1 for x in exact if x['free_other_outputs'] == 0)} of the {len(exact)}; the simple rules, alone by the whole-number sums: strongest first "
                     f"{sum(x['strongest'] for x in level)}, most private first {sum(x['private'] for x in level)}, either {sum(1 for x in level if x['strongest'] or x['private'])}")
    lines.append(f"   exact at 0, 1 and 2 synapses: {exact_by[0]}, {exact_by[1]}, {exact_by[2]} of {n}; the ratios {exact_by[1] / max(exact_by[0], 1):.2f} and {exact_by[2] / max(exact_by[1], 1):.2f}")
    new = sum(1 for r in results if r["levels"][2]["exact"] and not r["levels"][0]["exact"])
    lines.append(f"   outputs with an exact run from actuators within 2 synapses and none from the sensory neurons: {new}; not even a relaxed solution within 2 synapses: "
                 f"{sum(1 for r in results if not r['levels'][2]['relaxed'])}")
    return lines


def main():
    what, part = sys.argv[1], sys.argv[2]
    if what == "run":
        target = OUT / f"xa-test-{part}.json"
        if target.exists():
            raise SystemExit(f"{target} exists already: a part is run once")
        xa.setting()
        xa.depths()
        outputs = outputs_of(part)
        began = time.time()
        with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 3) as pool:
            results = pool.map(one, outputs, chunksize=4)
        OUT.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(results))
        print(f"{part}: {len(outputs)} outputs, {time.time() - began:.0f} s", flush=True)
    print("\n".join(read(part)))


if __name__ == "__main__":
    main()

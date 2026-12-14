"""Command a deep output through the first-order layer: say which first-order neurons are ON and OFF, let a
linear programme at the first synapse make that so, and read the rest of the brain from a run.

DEVELOPMENT. Nothing here is evidence: no pass marks are attached to this script.

The first synapse is where the mathematics is exact: the drive that sensory trains give a neuron directly is linear
in their rates. So the choices in whole numbers are made THERE (which first-order neurons carry the target, which
are to be silent, which inhibiting ones are switched on as shields), one linear programme turns them into sensory
rates, and what the rest of the brain does with it is not modelled but RUN.

  start   the calm channel that holds the target on with the fewest other outputs (`survey.py`), run.
  trace   from a run: the first-order neurons that carry the target (back along the shares of drive), and those
          that carry each other output still firing.
  ask     ON: the target's first-order carriers, at the direct drive they had. OFF: every other neuron the senses
          could lift (held to 0.6 thresholds of direct drive; an OFF that cannot be had costs a penalty).
          SHIELD: when an output still fires whose carriers are the target's own, an inhibiting neuron that the
          senses can lift, that inhibits it and not the target or its carriers, is asked ON.
  run     the stimulus in the whole brain; read; trace again; ask again. The best run is kept.

usage:  python -I steer.py RATE HOW_MANY [FIRST]      deep outputs of the development half, fewest others first
"""
import os
import pathlib
import sys
import time

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import lit  # noqa: E402
from carve import labels, name  # noqa: E402
from carve3 import SURVEY, read_run, world  # noqa: E402
from lit import ABOUT, CHANNELS, OUTPUTS, PER  # noqa: E402

FULL = 0.15
D_OFF, SHARE, ROUNDS = 0.60, 0.08, 10
VERBOSE = bool(os.environ.get("VERBOSE"))


def first_order():
    g = world()
    if "F1" not in g:
        s = lit.setup()
        g["F1"] = np.flatnonzero(~s["is_sensory"] & (g["most"] >= 0.5))
        g["WF"] = g["WI"][g["F1"]].tocsr()
        g["place_F"] = np.full(s["n"], -1, dtype=np.int64)
        g["place_F"][g["F1"]] = np.arange(len(g["F1"]))
    return g


def trace(x, k, share=SHARE, depth=6):
    """The neurons that carry k in the run x: back along connections that give `share` or more of the exciting drive."""
    s = lit.setup()
    W = s["W"]
    found, level = set(), [int(k)]
    for _ in range(depth):
        nxt = []
        for a in level:
            row = W.getrow(a)
            give = PER * row.data * x["rate"][row.indices]
            total = give[give > 0].sum()
            if total <= 0:
                continue
            for j, gv in zip(row.indices, give):
                if gv >= share * total and not s["is_sensory"][j] and int(j) not in found and j != k:
                    found.add(int(j))
                    nxt.append(int(j))
        level = nxt
        if not level:
            break
    return found


def direct_of(x):
    s = lit.setup()
    return PER * (s["W"] @ np.where(s["is_sensory"], x["rate"], 0.0))


def synth(on, weight, cap):
    """Sensory rates (at most `cap` for each calm sensory neuron) that give every neuron in `on` (dict neuron -> direct
    drive wanted) that drive, with the least weighted direct drive onto every other first-order neuron: a term for all
    exciting drive that lands elsewhere, and a larger one for what passes D_OFF."""
    g = first_order()
    F1, WF = g["F1"], g["WF"]
    if "WFpos" not in g:
        g["WFpos"] = WF.maximum(0).tocsr()
    nI, nF = WF.shape[1], len(F1)
    is_on = np.zeros(nF, dtype=bool)
    want = np.zeros(nF)
    for f, d in on.items():
        if g["place_F"][f] >= 0:
            is_on[g["place_F"][f]] = True
            want[g["place_F"][f]] = d
    off = ~is_on
    n_off, n_on = int(off.sum()), int(is_on.sum())
    w = weight[F1[off]]
    spill = np.asarray(g["WFpos"][off].T @ w).ravel()                  # what a unit of each sensory rate lands elsewhere
    A_off = sparse.hstack([1.03 * WF[off], -sparse.identity(n_off), sparse.csr_matrix((n_off, n_on))])
    A_on = sparse.hstack([-WF[is_on], sparse.csr_matrix((n_on, n_off)), -sparse.identity(n_on)])
    A = sparse.vstack([A_off, A_on]).tocsr()
    b = np.concatenate([np.full(n_off, D_OFF), -want[is_on]])
    cost = np.concatenate([1e-4 + 0.2 * spill, w, np.full(n_on, 500.0)])
    bounds = [(0.0, float(c)) for c in cap] + [(0.0, None)] * (n_off + n_on)
    found = linprog(cost, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if found.status != 0:
        return None, None, None
    x = found.x
    over = F1[off][x[nI:nI + n_off] > 0.05]
    short = F1[is_on][x[nI + n_off:] > 0.05]
    return x[:nI], over, short


def steer(T, r0, say=True):
    s, g = lit.setup(), first_order()
    x = read_run(r0)
    if x["count"][T] < 3:
        return None
    outputs = s["is_output"].copy()
    outputs[T] = False
    wide = os.environ.get("HANDLES", "channel") == "all"
    cap = np.full(len(r0), FULL) if wide else np.where(r0 > 0, FULL, 0.0)

    def others_of(v):
        return [int(o) for o in np.flatnonzero(outputs & (v["whole"] > 0))]
    best = dict(others=len(others_of(x)), r=r0.copy(), got=x, at=-1, shields=0)
    weight = np.where(s["is_output"], 5.0, 1.0)
    d0 = direct_of(x)
    on = {f: float(d0[f]) for f in trace(x, T) if d0[f] >= 1.0}             # the target's first-order carriers, as driven
    if d0[T] >= 0.2:
        on[T] = float(d0[T])
    if say:
        print(f"   start: {best['others']} other outputs; on {len(x['lit'])}; first-order carriers of the target: "
              + ", ".join(f"{name(f)} {d:.1f}" for f, d in list(on.items())[:8]), flush=True)
    if not on:
        return best
    scale, tried_scales = 1.0, 0
    for k in range(ROUNDS):
        r, over, short = synth({f: d * scale for f, d in on.items()}, weight, cap)
        if r is None:
            break
        v = read_run(r)
        left = others_of(v)
        fires = int(v["count"][T])
        if say and VERBOSE:
            print(f"      round {k}: target {fires} spikes (drive {v['drive'][T]:.2f}); other outputs {len(left)}; on {len(v['lit'])}; "
                  f"asked on {len(on)} at {scale:.2f}; over the hold {len(over)}, short {len(short)}; sensory neurons used "
                  f"{int((r > 0.008).sum())}", flush=True)
        if fires < 3:
            grew = False
            for f in trace(x, T, share=SHARE / 2):                     # more of what carried it at the start
                if d0[f] >= 1.0 and f not in on:
                    on[f] = float(d0[f])
                    grew = True
            if not grew:
                scale *= 1.15
                tried_scales += 1
                if tried_scales > 4:
                    break
            continue
        if len(left) < best["others"]:
            best = dict(others=len(left), r=r.copy(), got=v, at=k, shields=0)
            if say:
                print(f"   round {k}: other outputs firing {len(left)}; target {fires} spikes; on {len(v['lit'])}", flush=True)
        if not left:
            break
        mine = trace(v, T) | {T}
        dv = direct_of(v)
        changed = False
        for b in left:
            for f in (trace(v, b) | {b}):
                if f not in mine and g["place_F"][f] >= 0 and dv[f] > 0.2 and f not in on and weight[f] < 2000.0:
                    weight[f] = min(weight[f] * 8.0, 2000.0)
                    changed = True
        if not changed:
            if scale > 0.75 and tried_scales <= 4:                      # nothing left to push away: ask less of the carriers
                scale *= 0.92
                tried_scales += 1
                continue
            break
    return best


def main():
    rate_hz, many = float(sys.argv[1]), int(sys.argv[2])
    first = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    s, g = lit.setup(), first_order()
    c = labels()
    z = np.load(SURVEY / f"survey-{rate_hz:g}.npz", allow_pickle=False)
    calm, on, direct, held = z["calm"], z["count"] >= 3, z["direct"], z["held"]
    on = on & (held <= 1500)[:, None]
    deep = on.any(axis=0) & ~(on & (direct > 1.0)).any(axis=0)
    kind = np.array([str(c["kind"][o]) for o in OUTPUTS])
    dev = np.array([k in c["development"] for k in kind])
    pool = np.flatnonzero(deep & dev)
    beside = z["ever"].sum(axis=1) - 1
    least = np.array([beside[np.flatnonzero(on[:, p])].min() for p in pool])
    pool = pool[np.argsort(least, kind="stable")]
    print(f"started {time.strftime('%H:%M:%S')}: {len(pool)} deep outputs of the development half; {len(g['F1'])} neurons the senses can "
          f"give half a threshold or more", flush=True)
    place = np.full(s["n"], -1, dtype=np.int64)
    place[g["I"]] = np.arange(len(g["I"]))
    results = []
    for p in pool[first:first + many]:
        T = int(OUTPUTS[p])
        holders = np.flatnonzero(on[:, p])
        ch = int(calm[holders[np.argmin(beside[holders])]])
        r0 = np.zeros(len(g["I"]))
        r0[place[CHANNELS[ch]]] = rate_hz / 1000.0
        print(f"{name(T)} (neuron {T}); start: {ABOUT['channels'][ch]['name']}", flush=True)
        began = time.time()
        best = steer(T, r0)
        if best is None:
            print("   the target is not on at the start", flush=True)
            continue
        v = best["got"]
        left = [int(o) for o in np.flatnonzero(s["is_output"] & (v["whole"] > 0)) if o != T]
        same = sum(1 for o in left if str(c["kind"][o]) == str(c["kind"][T]))
        carry = trace(v, T)
        of_carriers = sum(1 for o in left if o in carry)
        print(f"   best: {best['others']} other outputs firing; {of_carriers} of them carry the target, {same} are of its type; on "
              f"{len(v['lit'])}; shields {best['shields']}; {time.time() - began:.0f} s{'   ALONE AMONG THE OUTPUTS' if not left else ''}", flush=True)
        if left:
            print("   still firing: " + ", ".join(f"{name(o)}{'*' if o in carry else ''} {int(v['whole'][o])}" for o in left[:12]), flush=True)
        results.append((T, best["others"], of_carriers, same))
    alone = sum(1 for x in results if x[1] == 0)
    typed = sum(1 for x in results if x[1] == x[3])
    but = sum(1 for x in results if x[1] > 0 and x[1] == x[2])
    print(f"targets {len(results)}: alone among the outputs {alone}; the only output TYPE {typed}; alone but for outputs that carry the "
          f"target {but}; other outputs left, sorted: {sorted(x[1] for x in results)}", flush=True)
    print(f"done {time.strftime('%H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()

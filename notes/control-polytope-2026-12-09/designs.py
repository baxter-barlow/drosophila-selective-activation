"""Coincidence addressing, step 1: a designed volley or a certificate for every neuron that sensory neurons can fire
directly. From the wiring alone; no run of the brain is made or read here.

A VOLLEY is a set of sensory neurons that each spike once, in the same step, from rest. At the first step the
published model is exact about it: a neuron fires if the signed synapse counts it gets from the spiking sensory
neurons sum to 162 or more (one arrival of 162 synapses fires a resting neuron, 161 do not).

For a target T the script decides, by linear and integer programmes over the sensory neurons that excite T (and the
56 sensory neurons that inhibit):

  ALONE       a volley with  sum onto T >= 162 + m  and, for every other neuron i,  sum onto i + (the exciting
              synapses of T onto i) <= 161 - m,  m >= 0.  Then T spikes once and no other neuron of the brain spikes:
              nobody else is fired by the volley, and T's own spike cannot lift anybody over threshold, because two
              potentials never add to more than the sum of their peaks.
  FIRST STEP  a volley that fires T and no other neuron at the first step, but none found (or none exists) for
              which T's own spike is also harmless by that bound. What T's spike then does is not told.
  IMPOSSIBLE  no volley at all fires T without firing another neuron at the first step. The linear programme's dual
              gives the CERTIFICATE: a set of blockers with weights, such that whenever T's sum reaches 162 the sum of
              at least one blocker reaches 162. (Sensory neurons that do not excite T can only add excitation
              elsewhere, so leaving them out loses nothing; the inhibiting ones are all offered.)
  UNDECIDED   the linear programme allows it and the integer programme found none within its time.

For an IMPOSSIBLE target five challenge volleys are fixed here: each fires T by the arithmetic; the first is the
linear programme's best attempt, the others are random.

usage: python -I designs.py [processes]      -> designs.json, and a summary on the screen
"""
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[2]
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
for folder in (ROOT / "python", ROOT / "python" / "scripts", ROOT / "notes" / "gate-2026-12-09"):
    sys.path.insert(0, str(folder))
from check_tu import ABOUT, CHANNELS, OUTPUTS  # noqa: E402

FIRES, QUIET = 162.0, 161.0
SEED = 20261209
CHALLENGES = 5
TIME_LIMIT = 8.0          # seconds for one integer programme
S = {}


def setup():
    """The wiring from the sensory neurons, as a matrix: rows receiving neurons, columns sensory neurons."""
    if S:
        return S
    from fly_batch import load_wiring
    net = load_wiring(ROOT / "data" / "shiu-model", str(ABOUT["version"]))
    n = net.count
    sensory = np.unique(np.concatenate(CHANNELS))
    col = np.full(n, -1, dtype=np.int64)
    col[sensory] = np.arange(len(sensory))
    senders = np.repeat(np.arange(n, dtype=np.int64), np.diff(net.starts))
    keep = col[senders] >= 0
    A = sparse.csc_matrix((net.synapses[keep], (net.targets[keep], col[senders[keep]])), shape=(n, len(sensory)))
    A.sum_duplicates()
    positive = np.asarray(A.maximum(0).sum(axis=1)).ravel()
    inhibiting = np.flatnonzero(np.asarray((A < 0).sum(axis=0)).ravel() > 0)
    S.update(net=net, n=n, sensory=sensory, A=A, rows=A.tocsr(), positive=positive, inhibiting=inhibiting)
    return S


def targets():
    s = setup()
    return np.flatnonzero(s["positive"] >= FIRES)


def sums(columns):
    """The summed synapse counts onto every neuron of the brain from the sensory neurons in `columns` (matrix columns)."""
    s = setup()
    if len(columns) == 0:
        return np.zeros(s["n"])
    return np.asarray(s["A"][:, columns].sum(axis=1)).ravel()


def own(T):
    """The exciting synapses of T onto every neuron: what its own spike adds there."""
    s = setup()
    net = s["net"]
    c = np.zeros(s["n"])
    np.maximum.at(c, net.targets[net.starts[T]:net.starts[T + 1]], np.maximum(net.synapses[net.starts[T]:net.starts[T + 1]], 0.0))
    c[T] = 0.0
    return c


def programme(aT, M, upper, integer, at_least=None):
    """max m  with  aT.y >= 162 + m,  M y <= upper - m,  y in [0, 1] (or {0, 1})."""
    d = len(aT)
    cost = np.zeros(d + 1)
    cost[-1] = -1.0
    block = sparse.vstack([sparse.csr_matrix(np.concatenate([-aT, [1.0]])[None, :]),
                           sparse.hstack([M, sparse.csr_matrix(np.ones((M.shape[0], 1)))])]).tocsr()
    limit = np.concatenate([[-FIRES], upper])
    if not integer:
        found = linprog(cost, A_ub=block, b_ub=limit, bounds=[(0.0, 1.0)] * d + [(-1e4, 1e4)], method="highs")
        if found.status != 0:
            return None, None, None
        return float(-found.fun), found.x[:d], -found.ineqlin.marginals
    cost[:d] = 1e-4                                   # among the best, fewer spikes
    found = milp(cost, constraints=LinearConstraint(block, -np.inf, limit), integrality=np.concatenate([np.ones(d), [0.0]]),
                 bounds=Bounds(np.concatenate([np.zeros(d), [0.0 if at_least is None else at_least]]), np.concatenate([np.ones(d), [1e4]])),
                 options={"time_limit": TIME_LIMIT})
    if found.x is None:
        return None, None, found.status
    return float(found.x[-1]), np.rint(found.x[:d]).astype(bool), found.status


def check(T, columns, c):
    """Exact arithmetic over the whole brain for a volley: (fires T alone at the first step, harmless by the bound, margin, who fires)."""
    total = sums(columns)
    fires = np.flatnonzero(total >= FIRES)
    others = np.delete(total + c, T)
    margin = min(total[T] - FIRES, QUIET - others.max())           # the brain has many neurons, so `others` is never empty
    return bool(len(fires) == 1 and fires[0] == T), bool(others.max() <= QUIET and total[T] >= FIRES), float(margin), float(total[T] - FIRES)


def design(T):
    began = time.time()
    s = setup()
    T = int(T)
    row = s["rows"].getrow(T)
    exciting = row.indices[row.data > 0]
    V = np.union1d(exciting, s["inhibiting"])
    sub = s["A"][:, V].tocsr()
    aT = sub.getrow(T).toarray().ravel()
    c = own(T)
    potential = np.asarray(sub.maximum(0).sum(axis=1)).ravel()
    keep = potential + c > QUIET
    keep[T] = False
    rows = np.flatnonzero(keep)
    M = sub[rows]
    out = dict(target=T, exciting=int(len(exciting)), rows=int(len(rows)))
    best, y, duals = programme(aT, M, np.full(len(rows), QUIET), integer=False)
    if best is None:
        out.update(kind="undecided", note="the linear programme failed")
    elif best < -1e-6:
        weights = duals[1:]
        hold = weights > 1e-9
        blockers = rows[hold]
        out.update(kind="impossible", lp=best, blockers=[int(b) for b in blockers], weights=[float(w) for w in weights[hold] / max(weights[hold].sum(), 1e-12)])
        rng = np.random.default_rng([SEED, T])
        volleys = []
        orders = [exciting[np.argsort(-y[np.searchsorted(V, exciting)], kind="stable")]] + [rng.permutation(exciting) for _ in range(CHALLENGES - 1)]
        weight_of = dict(zip(V.tolist(), aT.tolist()))
        for order in orders:
            reached, chosen = 0.0, []
            for column in order:
                chosen.append(int(column))
                reached += weight_of[int(column)]
                if reached >= FIRES:
                    break
            total = sums(np.array(chosen))
            fires = np.flatnonzero(total >= FIRES)
            volleys.append(dict(columns=chosen, fires=int(len(fires)), target=bool(total[T] >= FIRES), blocker=bool(np.isin(blockers, fires).any())))
        out.update(challenges=volleys)
    else:
        upper = QUIET - c[rows]
        kind, margin, chosen, status, status1 = None, None, None, None, None
        if len(rows) == 0 or upper.min() >= 0:
            margin, pick, status = programme(aT, M, upper, integer=True)
            if margin is not None:
                chosen = V[pick]
                alone, harmless, exact, slack = check(T, chosen, c)
                kind = "alone" if (alone and harmless) else None
                margin = exact
        if kind is None:
            margin1, pick, status1 = programme(aT, M, np.full(len(rows), QUIET), integer=True)
            if margin1 is not None:
                chosen = V[pick]
                alone, harmless, exact, slack = check(T, chosen, c)
                if alone:
                    kind, margin = "first step", float(total_margin(T, chosen))
            if kind is None:
                kind = "undecided"
                out.update(note=f"no volley found by the integer programme (status {status}, then {status1})")
        out.update(kind=kind, lp=best)
        if kind != "undecided":
            out.update(margin=float(margin), slack=float(slack), columns=[int(x) for x in chosen], spikes=int(len(chosen)),
                       channels=int(len({channel_of(int(x)) for x in chosen})))
    out.update(seconds=round(time.time() - began, 2))
    return out


def total_margin(T, columns):
    total = sums(columns)
    return min(total[T] - FIRES, QUIET - np.delete(total, T).max())


CHANNEL_OF = {}


def channel_of(column):
    if not CHANNEL_OF:
        s = setup()
        place = {int(neuron): k for k, neuron in enumerate(s["sensory"])}
        for k, members in enumerate(CHANNELS):
            for neuron in members:
                CHANNEL_OF[place[int(neuron)]] = k
    return CHANNEL_OF[column]


def main():
    processes = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    s = setup()
    todo = targets()
    is_output = np.zeros(s["n"], dtype=bool)
    is_output[OUTPUTS] = True
    print(f"sensory neurons {len(s['sensory'])}, {len(s['inhibiting'])} of them inhibiting; neurons they can fire directly: {len(todo)}, {int(is_output[todo].sum())} of them outputs", flush=True)
    began = time.time()
    found = []
    with Pool(processes, initializer=setup) as pool:
        for k, result in enumerate(pool.imap(design, todo.tolist(), chunksize=4), 1):
            found.append(result)
            if k % 200 == 0:
                print(f"{time.strftime('%H:%M:%S')} {k} of {len(todo)} targets", flush=True)
    for f in found:
        f["output"] = bool(is_output[f["target"]])
    (HERE / "designs.json").write_text(json.dumps(dict(
        about="designs.py: for every neuron that sensory neurons can fire directly, a volley (matrix columns = places in the sorted list of sensory neurons) or a certificate; from the wiring alone",
        sensory=[int(x) for x in s["sensory"]], designs=found)))
    kinds = [f["kind"] for f in found]
    print(f"done in {time.time() - began:.0f} s; the slowest target {max(f['seconds'] for f in found):.0f} s")
    for group, mask in (("all neurons", np.ones(len(found), dtype=bool)), ("outputs", np.array([f["output"] for f in found]))):
        line = ", ".join(f"{name} {sum(1 for f, m in zip(found, mask) if m and f['kind'] == name)}" for name in ("alone", "first step", "impossible", "undecided"))
        print(f"{group} ({int(mask.sum())}): {line}")
    alone = [f for f in found if f["kind"] == "alone"]
    if alone:
        margins, spikes, channels, slacks = (np.array([f[key] for f in alone]) for key in ("margin", "spikes", "channels", "slack"))
        print(f"the target's own slack over 162 in those volleys: middle {np.median(slacks):.0f}, least {slacks.min():.0f}; 8 or more (a twentieth of the threshold) in {int((slacks >= 8).sum())}")
        print(f"the volleys that fire a neuron alone: margin in synapses on both sides, over every neuron, middle {np.median(margins):.0f}, least {margins.min():.0f}; with a margin of 16 or more (a tenth of the threshold) {int((margins >= 16).sum())}; "
              f"spikes in a volley, middle {np.median(spikes):.0f}, least {spikes.min()}, most {spikes.max()}; channels drawn on, middle {np.median(channels):.0f}, most {channels.max()}")
    blocked = [f for f in found if f["kind"] == "impossible"]
    if blocked:
        size = np.array([len(f["blockers"]) for f in blocked])
        good = sum(all(v["target"] and v["blocker"] for v in f["challenges"]) for f in blocked)
        print(f"the certificates: blockers named, middle {np.median(size):.0f}, least {size.min()}, most {size.max()}; targets whose five challenge volleys all fire a blocker by the arithmetic: {good} of {len(blocked)}")


if __name__ == "__main__":
    main()

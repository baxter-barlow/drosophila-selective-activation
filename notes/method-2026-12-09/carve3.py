"""Light, carve, shield: the third form. Inhibiting neurons that the senses can hold on are offered as removers.

DEVELOPMENT. Nothing here is evidence: no pass marks are attached to this script.

As `carve2.py`, with one more kind of step. When carving by lower rates stalls and outputs still fire beside the
target, the programme is offered SHIELDS: inhibiting neurons that are off, that the calm senses could hold on, that
inhibit an output still firing and hardly touch the target or its carriers. A shield's rate is a variable; to have
it, the shield's own drive must be raised by sensory trains (any calm sensory neuron may be used for that), and
every neuron that those trains could switch on beside it is held under threshold in the programme. Two programmes:
the first chooses shields with the link relaxed, the second fixes the chosen ones at their rates and solves for the
sensory rates. Then the stimulus is run in the whole brain and read, as always.

Counted at the end: the other outputs that fire, and how many of them are carriers of the target (outputs that give
the target a twentieth or more of its drive): those cannot be removed without losing the target.

usage:  python -I carve3.py RATE K HOW_MANY [FIRST] [quiet]
"""
import pathlib
import sys
import time

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import lit  # noqa: E402
from carve import labels, name  # noqa: E402
from lit import ABOUT, CHANNELS, OUTPUTS, PER, ROOT, TABLE, clock_rate, clock_slope  # noqa: E402
from slp import carriers  # noqa: E402

C_OFF, C_TARGET, C_CARRY, C_HELD = 0.70, 1.50, 1.25, 0.90
FULL, RHO_CAP = 0.15, 0.06
import os  # noqa: E402
ROUNDS, SHIELD_ROUNDS = 60, int(os.environ.get("SHIELDS", "3"))
SURVEY = ROOT / "data" / "fly-runs" / "method-2026-12-09"
G = {}


def world():
    """Things of the wiring that every target uses: the calm sensory neurons, signs, what the senses could hold on."""
    if G:
        return G
    from first_look import calm_channels
    s = lit.setup()
    W = s["W"]
    calm = calm_channels()
    I = np.unique(np.concatenate([CHANNELS[int(c)] for c in calm]))
    sens = np.zeros(s["n"])
    sens[I] = FULL
    most = PER * (W.maximum(0) @ sens)
    sign = np.asarray(W.sum(axis=0)).ravel()
    G.update(calm=calm, I=I, most=most, sign=sign, WI=(PER * W[:, I]).tocsr(), Wc=W.tocsc())
    return G


def read_run(r):
    s, g = lit.setup(), world()
    hz = np.where(r * 1000.0 >= 8.0, r * 1000.0, 0.0)
    spikes = lit.run(lit.trains(g["I"], hz))
    rate, whole, count, drive = lit.read(spikes)
    return dict(rate=rate, whole=whole, count=count, drive=drive,
                lit=np.flatnonzero(~s["is_sensory"] & (count >= 3)), used=int((hz > 0).sum()))


def response(got, shields):
    """d(rate of each on-neuron) / d(input), for the inputs: every calm sensory neuron's rate, then each shield's rate."""
    s, g = lit.setup(), world()
    W, on = s["W"], got["lit"]
    A_SS = PER * W[on][:, on].toarray()
    X = np.hstack([g["WI"][on].toarray(), PER * W[on][:, shields].toarray()])
    d = got["drive"][on]
    law = clock_rate(d)
    scale = np.where((d > 1.1) & (law > 0), np.clip(got["rate"][on] / np.where(law > 0, law, 1.0), 0.7, 1.4), 1.0)
    lam = scale * clock_slope(np.maximum(d, 1.2))
    return np.linalg.solve(np.eye(len(on)) - lam[:, None] * A_SS, lam[:, None] * X)


def rows(got, M, who, shields):
    """d(drive of each neuron in `who`) / d(input), dense."""
    s, g = lit.setup(), world()
    W = s["W"]
    direct = np.hstack([g["WI"][who].toarray(), PER * W[who][:, shields].toarray()])
    return direct + PER * (W[who][:, got["lit"]] @ M)


def offer(got, T, carry, firing):
    """Shields for the outputs still firing: off, inhibiting, within the senses' reach, sparing the target and carriers."""
    s, g = lit.setup(), world()
    W = s["W"]
    Q = np.flatnonzero((g["sign"] < 0) & ~s["is_sensory"] & (g["most"] >= 1.3) & (got["count"] == 0))
    unit = PER * RHO_CAP
    harm = unit * np.abs(W[[T]][:, Q].toarray().ravel())
    if len(carry):
        harm = harm + unit * np.abs(W[carry][:, Q].toarray()).max(axis=0)
    gain = unit * np.abs(W[firing][:, Q].toarray())
    chosen = set()
    for b in range(len(firing)):
        good = np.flatnonzero((gain[b] >= 0.08) & (harm <= 0.25 * gain[b]))
        for k in good[np.argsort(-gain[b][good])][:6]:
            chosen.add(int(Q[k]))
    return np.array(sorted(chosen), dtype=np.int64)


def step(got, r, T, reach, aim, allowed_up, shields=None, fixed=None):
    """One programme. `shields`: candidates whose rates are variables (first programme) or, with `fixed` (rates told),
    constants (second programme). `allowed_up`: sensory neurons whose rate may rise, and by how much."""
    s, g = lit.setup(), world()
    outs = np.flatnonzero(s["is_output"])
    outs = outs[outs != T]
    carry = carriers(got, T)
    on_out = outs[got["whole"][outs] > 0]
    on_out = on_out[~np.isin(on_out, carry)]                     # a carrier that is an output is not pushed down
    near = outs[(got["whole"][outs] == 0) & (got["drive"][outs] >= 0.3)]
    Q = np.empty(0, dtype=np.int64) if shields is None else shields
    M = response(got, Q)
    nI, nQ = len(r), len(Q)
    N_on, N_near = rows(got, M, on_out, Q), rows(got, M, near, Q)
    N_T, N_c = rows(got, M, np.array([T]), Q), rows(got, M, carry, Q)
    n1, n2, n3 = len(on_out), len(near), len(carry)
    held = np.empty(0, dtype=np.int64)
    if nQ:
        # neurons that the allowed rises could switch on beside the shields: held under
        could = np.zeros(s["n"])
        released = -PER * np.asarray(s["W"].minimum(0) @ np.where(s["is_sensory"], 0.0, got["rate"])).ravel()
        could[:] = got["drive"] + np.asarray(g["WI"].maximum(0) @ allowed_up).ravel() + released    # and inhibition that may go
        held = np.flatnonzero(~s["is_sensory"] & (got["whole"] == 0) & (could >= np.where(s["is_output"], 0.6, C_HELD)))
        held = held[~np.isin(held, Q) & ~np.isin(held, near) & (held != T)]
    N_h = rows(got, M, held, Q) if len(held) else np.zeros((0, nI + nQ))
    N_q = rows(got, M, Q, Q) if nQ else np.zeros((0, nI))
    n4 = len(held)
    variable = nQ if fixed is None else 0
    ns = n1 + n2 + 1 + n3 + n4
    nv = 2 * nI + variable + ns

    def block(N, sign, e_at, soft=True):
        k = N.shape[0]
        parts = [sparse.csr_matrix(sign * N[:, :nI]), sparse.csr_matrix(-sign * N[:, :nI])]
        if variable:
            parts.append(sparse.csr_matrix(sign * N[:, nI:]))
        slack = sparse.lil_matrix((k, ns))
        if soft:
            slack[np.arange(k), e_at + np.arange(k)] = -1.0
        parts.append(slack.tocsr())
        return sparse.hstack(parts).tocsr()

    def const(N):                                           # what the fixed shields add to these drives
        return N[:, nI:] @ fixed if (fixed is not None and nQ) else np.zeros(N.shape[0])
    A = [block(N_on, 1.0, 0), block(N_near, 1.0, n1), block(N_T, -1.0, n1 + n2), block(N_c, -1.0, n1 + n2 + 1), block(N_h, 1.0, n1 + n2 + 1 + n3)]
    b = [aim[on_out] - got["drive"][on_out] - const(N_on), aim[near] - got["drive"][near] - const(N_near),
         -(C_TARGET - got["drive"][[T]] - const(N_T)), -(np.minimum(C_CARRY, got["drive"][carry] - 0.02) - got["drive"][carry] - const(N_c)),
         np.where(s["is_output"][held], C_OFF, C_HELD) - got["drive"][held] - const(N_h)]
    if nQ:
        need_cap = np.interp(RHO_CAP, TABLE[1], TABLE[0])
        if fixed is None:                                   # relaxed link: the shield's drive rises in proportion to its rate
            link = -N_q.copy()
            link[:, nI:] += np.diag((need_cap - got["drive"][Q]) / RHO_CAP)
            A.append(block(link, 1.0, 0, soft=False))
            b.append(np.zeros(nQ))
        else:
            onq = fixed > 0
            need = np.where(onq, np.interp(fixed, TABLE[1], TABLE[0]) + 0.05, 0.0)
            if onq.any():                                   # chosen shields: at least the drive their rate needs
                A.append(block(-N_q[onq], 1.0, 0, soft=False))
                b.append(-(need[onq] - got["drive"][Q[onq]] - const(N_q)[onq]))
            if (~onq).any():                                # the others stay off
                A.append(block(N_q[~onq], 1.0, 0, soft=False))
                b.append(C_HELD - got["drive"][Q[~onq]] - const(N_q)[~onq])
    A, b = sparse.vstack(A).tocsr(), np.concatenate(b)
    up = np.minimum(np.maximum(reach, allowed_up), FULL - r) * ((r > 0) | (allowed_up > 0))
    down = np.minimum(reach, r)
    cost = np.concatenate([np.full(nI, 2e-3), np.full(nI, 1e-3), np.full(variable, 0.8), np.ones(n1), np.full(n2, 5.0), [200.0],
                           np.full(n3, 20.0), np.full(n4, 200.0)])
    bounds = [(0.0, float(x)) for x in up] + [(0.0, float(x)) for x in down] + [(0.0, RHO_CAP)] * variable + [(0.0, None)] * ns
    found = linprog(cost, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if found.status != 0:
        return None, None, dict(status=int(found.status))
    x = found.x
    rho = x[2 * nI:2 * nI + variable] if variable else None
    return r + x[:nI] - x[nI:2 * nI], rho, dict(carriers=n3, held=n4, on_out=n1)


def carve(T, r0, say=True):
    """Carve by steps (any step that keeps the target is taken; the best state is remembered), then, up to
    SHIELD_ROUNDS times, go back to the best state, switch shields on with whatever comes on beside them, and carve again."""
    s, g = lit.setup(), world()
    got = read_run(r0)
    if got["count"][T] < 3:
        return None
    aim = np.full(s["n"], C_OFF)
    outputs = s["is_output"].copy()
    outputs[T] = False
    nothing = np.zeros(len(r0))

    def others_of(x):
        return int((outputs & (x["whole"] > 0)).sum()), int((outputs & (x["count"] > 0)).sum())

    def learn(x):
        low = np.flatnonzero(outputs & (x["whole"] > 0) & (x["drive"] < 1.0))
        aim[low] = np.minimum(aim[low], np.maximum(0.2, 0.75 * x["drive"][low]))
    best = dict(others=others_of(got)[0], late=others_of(got)[1], r=r0.copy(), got=got, shields=0)
    if say:
        print(f"   start    : other outputs firing {best['others']:3d}; target {int(got['count'][T])} spikes, drive "
              f"{got['drive'][T]:.2f}; on {len(got['lit'])}", flush=True)

    def phase(r, got, label):
        nonlocal best
        reach, idle, lost = 0.03, 0, 0
        for k in range(ROUNDS):
            new, _, about = step(got, r, T, reach, aim, nothing)
            if new is None:
                break
            tried = read_run(new)
            others, late = others_of(tried)
            learn(tried)
            if os.environ.get("VERBOSE"):
                print(f"      {label} {k:2d}: others {others} (window {late}); target {int(tried['count'][T])} spikes, drive "
                      f"{tried['drive'][T]:.2f}; on {len(tried['lit'])}; used {tried['used']}; reach {reach:.4f}; moved "
                      f"{float(np.abs(new - r).sum()):.3f}", flush=True)
            if tried["count"][T] < 3:
                reach *= 0.5
                lost += 1
                if reach < 0.002 or lost > 8:
                    break
                continue
            r, got = new, tried
            if others < best["others"]:
                best = dict(others=others, late=late, r=new.copy(), got=tried, shields=best["shields"])
                idle = 0
                if say:
                    print(f"   {label} {k:2d}: other outputs firing {others:3d} (window {late:3d}); target {int(tried['count'][T]):2d} "
                          f"spikes; on {len(tried['lit']):3d}; used {tried['used']:4d}", flush=True)
            else:
                idle += 1
            if others == 0 or idle > 12:
                break
    phase(r0.copy(), got, "carve ")
    for round_ in range(SHIELD_ROUNDS):
        if best["others"] == 0:
            break
        r, got = best["r"], best["got"]
        carry = carriers(got, T)
        firing = np.flatnonzero(outputs & (got["whole"] > 0))
        firing = firing[~np.isin(firing, carry)]
        if len(firing) == 0:
            break
        Q = offer(got, T, carry, firing)
        if len(Q) == 0:
            break
        feeders = np.asarray((g["WI"][Q].maximum(0)).sum(axis=0)).ravel() > 0
        allowed = np.where(feeders, FULL, 0.0)
        _, rho, about = step(got, r, T, 0.01, aim, allowed, Q, None)
        if rho is None:
            break
        fixed = np.where(rho >= 0.25 * RHO_CAP, np.maximum(rho, 0.03), 0.0)
        if not (fixed > 0).any():
            break
        new, _, about = step(got, r, T, 0.01, aim, allowed, Q, fixed)
        if new is None:
            break
        tried = read_run(new)
        learn(tried)
        chosen = Q[fixed > 0]
        if say:
            print(f"   shields {round_}: asked {len(chosen)}, on {int((tried['count'][chosen] >= 3).sum())}; other outputs firing "
                  f"{others_of(tried)[0]} before carving again; target {int(tried['count'][T])} spikes; on {len(tried['lit'])}", flush=True)
        if tried["count"][T] < 3:
            break
        before = best["others"]
        phase(new, tried, "carve+")
        if best["others"] >= before:
            break
        best["shields"] = round_ + 1
    return best


def main():
    rate_hz, K, many = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    first = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    say = not (len(sys.argv) > 5 and sys.argv[5] == "quiet")
    s, g = lit.setup(), world()
    c = labels()
    z = np.load(SURVEY / f"survey-{rate_hz:g}.npz", allow_pickle=False)
    calm, on, drive, direct, held = z["calm"], z["count"] >= 3, z["drive"], z["direct"], z["held"]
    on = on & (held <= 1500)[:, None]
    deep = on.any(axis=0) & ~(on & (direct > 1.0)).any(axis=0)
    kind = np.array([str(c["kind"][o]) for o in OUTPUTS])
    dev = np.array([k in c["development"] for k in kind])
    pool = np.flatnonzero(deep & dev)
    pool = pool[np.argsort(-on[:, pool].sum(axis=0), kind="stable")]
    if os.environ.get("ORDER", "") == "lot":
        pool = np.sort(pool)[np.random.default_rng([20261209, 41]).permutation(len(pool))]
    beside = z["ever"].sum(axis=1) - 1                     # other outputs that spike at all in a channel's own state
    least = np.array([beside[np.flatnonzero(on[:, p])].min() for p in pool])
    if os.environ.get("ORDER", "") == "least":             # the targets whose best channel has the fewest other outputs first
        pool = pool[np.argsort(least, kind="stable")]
    print(f"started {time.strftime('%H:%M:%S')}: {len(pool)} deep outputs of the development half; {len(g['I'])} calm sensory neurons", flush=True)
    place = np.full(s["n"], -1, dtype=np.int64)
    place[g["I"]] = np.arange(len(g["I"]))
    results = []
    for p in pool[first:first + many]:
        T = int(OUTPUTS[p])
        holders = np.flatnonzero(on[:, p])
        size = np.array([len(CHANNELS[int(calm[h])]) for h in holders])
        if os.environ.get("ORDER", "") == "least":
            holders = holders[np.argsort(beside[holders], kind="stable")][:K]
        else:
            holders = holders[np.lexsort((-drive[holders, p], size < 20))][:K]
        channels = [int(calm[h]) for h in holders]
        r0 = np.zeros(len(g["I"]))
        r0[place[np.unique(np.concatenate([CHANNELS[ch] for ch in channels]))]] = rate_hz / 1000.0
        print(f"{name(T)} (neuron {T}); start: {' + '.join(ABOUT['channels'][ch]['name'] for ch in channels)}", flush=True)
        began = time.time()
        best = carve(T, r0, say)
        if best is None:
            print("   the target is not on in the joint state", flush=True)
            continue
        x = best["got"]
        left = [int(o) for o in np.flatnonzero(s["is_output"] & (x["whole"] > 0)) if o != T]
        carry = set(carriers(x, T).tolist())
        of_carriers = sum(1 for o in left if o in carry)
        same = sum(1 for o in left if str(c["kind"][o]) == str(c["kind"][T]))
        print(f"   best: {best['others']} other outputs firing ({best['late']} in the window); {of_carriers} of them carry the target, "
              f"{same} are of its type; neurons on {len(x['lit'])}; shield rounds that helped {best['shields']}; {time.time() - began:.0f} s"
              f"{'   ALONE AMONG THE OUTPUTS' if best['others'] == 0 else ''}", flush=True)
        if left:
            print("   still firing: " + ", ".join(f"{name(o)}{'*' if o in carry else ''} {int(x['whole'][o])}" for o in left[:14]), flush=True)
        results.append((T, best["others"], of_carriers, same))
    alone = sum(1 for x in results if x[1] == 0)
    but = sum(1 for x in results if x[1] > 0 and x[1] == x[2])
    print(f"targets {len(results)}: alone among the outputs {alone}; alone but for outputs that carry the target {but}; other outputs "
          f"left, sorted: {sorted(x[1] for x in results)}", flush=True)
    print(f"done {time.strftime('%H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()

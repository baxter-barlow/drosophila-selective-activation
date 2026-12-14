"""Light, then carve, by small steps: a sequence of linear programmes on the slopes the wiring gives, each step run.

DEVELOPMENT. Nothing here is evidence: no pass marks are attached to this script.

Start: one calm channel, every sensory neuron at a regular rate (`lit.py`): a state with many outputs on.
Aim:   for a chosen output T of that state, a stimulus under which T fires and NO OTHER OUTPUT fires in the whole
       run. Neurons that are not outputs are left free.
Step:  from the last run, the rates of all neurons and so the drive of each (the wiring's sums). For the neurons that
       are on, the model's own law gives the slope of rate against drive; with the wiring that is one linear solve
       for the slope of every drive against every sensory neuron's rate, in the state as it is. A linear programme
       then changes the sensory rates a little (down, or back up to where they began) so as to lower the drive of
       every other output that is on, keep off those that are off, and keep T and the neurons that carry it on.
       The new stimulus is run in the whole brain and read; the next step starts from that run.

usage:  python -I slp.py RATE CHANNEL HOW_MANY [FIRST]     the deep outputs of the development half, strongest first
"""
import pathlib
import sys
import time

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import lit  # noqa: E402
from carve import labels, light, name  # noqa: E402
from lit import ABOUT, PER, clock_rate, clock_slope  # noqa: E402

C_OFF, C_TARGET, C_CARRY = 0.70, 1.50, 1.25      # aims for the drives, in thresholds
STEP_UP = 0.03                                    # the most a sensory rate moves in one step (spikes a millisecond)
ROUNDS = 40


def read_run(st, r):
    s = lit.setup()
    hz = np.where(r * 1000.0 >= 8.0, r * 1000.0, 0.0)
    spikes = lit.run(lit.trains(st["I"], hz))
    rate, whole, count, drive = lit.read(spikes)
    return dict(rate=rate, whole=whole, count=count, drive=drive,
                lit=np.flatnonzero(~s["is_sensory"] & (count >= 3)), used=int((hz > 0).sum()))


def slopes(st, got):
    """d(rate of each on-neuron) / d(rate of each sensory neuron of the channel), in the state of the run `got`."""
    s = lit.setup()
    W, I, on = s["W"], st["I"], got["lit"]
    A_SI = PER * W[on][:, I].toarray()
    A_SS = PER * W[on][:, on].toarray()
    d = got["drive"][on]
    law = clock_rate(d)
    scale = np.where((d > 1.1) & (law > 0), np.clip(got["rate"][on] / np.where(law > 0, law, 1.0), 0.7, 1.4), 1.0)
    lam = scale * clock_slope(np.maximum(d, 1.2))
    M = np.linalg.solve(np.eye(len(on)) - lam[:, None] * A_SS, lam[:, None] * A_SI)
    return M


def rows(st, got, M, who):
    """d(drive of each neuron in `who`) / d(rate of each sensory neuron)."""
    s = lit.setup()
    W = s["W"]
    return PER * (W[who][:, st["I"]].toarray() + W[who][:, got["lit"]].toarray() @ M)


def carriers(got, T):
    """The on-neurons that give T a twentieth or more of its exciting drive, and those that give them a tenth."""
    s = lit.setup()
    W = s["W"]
    found, level = set(), [int(T)]
    for share in (0.05, 0.10):
        nxt = []
        for k in level:
            row = W.getrow(k)
            give = PER * row.data * got["rate"][row.indices]
            total = give[give > 0].sum()
            for j, g in zip(row.indices, give):
                if g >= share * total and not s["is_sensory"][j] and got["count"][j] >= 3 and int(j) not in found and j != T:
                    found.add(int(j))
                    nxt.append(int(j))
        level = nxt
    return np.array(sorted(found), dtype=np.int64)


def step(st, got, r, T, reach):
    s = lit.setup()
    outs = np.flatnonzero(s["is_output"])
    outs = outs[outs != T]
    on_out = outs[got["whole"][outs] > 0]
    near = outs[(got["whole"][outs] == 0) & (got["drive"][outs] >= 0.4)]
    carry = carriers(got, T)
    M = slopes(st, got)
    N_on, N_near = rows(st, got, M, on_out), rows(st, got, M, near)
    N_T, N_c = rows(st, got, M, np.array([T])), rows(st, got, M, carry)
    nI = len(r)
    n1, n2, n3 = len(on_out), len(near), len(carry)
    # variables: p (up), q (down), e_on, e_near, u (target short), c (carriers short)
    nv = 2 * nI + n1 + n2 + 1 + n3
    cost = np.concatenate([np.full(nI, 2e-3), np.full(nI, 1e-3), np.ones(n1), np.full(n2, 5.0), [200.0], np.full(n3, 20.0)])
    blocks, limits = [], []
    Z = sparse.csr_matrix
    def line(N, sign, e_at, count):      # noqa: E306
        slack = np.zeros((N.shape[0], n1 + n2 + 1 + n3))
        slack[np.arange(N.shape[0]), e_at + np.arange(N.shape[0])] = -1.0
        return Z(np.hstack([sign * N, -sign * N, slack]))
    blocks.append(line(N_on, 1.0, 0, n1)); limits.append(C_OFF - got["drive"][on_out])                 # noqa: E702
    blocks.append(line(N_near, 1.0, n1, n2)); limits.append(C_OFF - got["drive"][near])                # noqa: E702
    blocks.append(line(N_T, -1.0, n1 + n2, 1)); limits.append(-(C_TARGET - got["drive"][[T]]))         # noqa: E702
    blocks.append(line(N_c, -1.0, n1 + n2 + 1, n3))
    limits.append(-(np.minimum(C_CARRY, got["drive"][carry] - 0.02) - got["drive"][carry]))
    A, b = sparse.vstack(blocks).tocsr(), np.concatenate(limits)
    up = np.minimum(reach, st["r0"] - r)
    down = np.minimum(reach, r)
    bounds = [(0.0, float(x)) for x in up] + [(0.0, float(x)) for x in down] + [(0.0, None)] * (n1 + n2 + 1 + n3)
    found = linprog(cost, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if found.status != 0:
        return None, dict(on_out=n1, near=n2, carriers=n3)
    x = found.x
    return r + x[:nI] - x[nI:2 * nI], dict(on_out=n1, near=n2, carriers=n3, told=float(x[2 * nI:2 * nI + n1].sum()))


def carve(st, T, say=True):
    s = lit.setup()
    r = st["r0"].copy()
    got = dict(rate=st["rate"], whole=st["whole"], count=st["count"], drive=st["drive"], lit=st["lit"], used=len(r))
    reach, best, trail, stalled = STEP_UP, None, [], 0
    for k in range(ROUNDS):
        new, about = step(st, got, r, T, reach)
        if new is None:
            trail.append(dict(round=k, programme="none"))
            break
        tried = read_run(st, new)
        others = int((s["is_output"] & (tried["whole"] > 0)).sum()) - int(tried["whole"][T] > 0)
        late = int((s["is_output"] & (tried["count"] > 0)).sum()) - int(tried["count"][T] > 0)
        fires = int(tried["count"][T])
        entry = dict(round=k, others=others, others_late=late, target=fires, drive=float(tried["drive"][T]), used=tried["used"],
                     lit=int(len(tried["lit"])), reach=reach, **about)
        trail.append(entry)
        if say:
            print(f"   step {k:2d}: other outputs firing {others:3d} (in the window {late:3d}); target {fires:2d} spikes, drive "
                  f"{tried['drive'][T]:.2f}; neurons on {len(tried['lit']):3d}; sensory neurons used {tried['used']:4d}; "
                  f"carriers {about['carriers']}", flush=True)
        if fires < 3:                                  # the target was lost: go back and take smaller steps
            reach *= 0.5
            stalled += 1
            if reach < 0.004 or stalled > 6:
                break
            continue
        if best is None or others < best[0]:
            best, stalled = (others, late, new.copy(), k), 0
        else:
            stalled += 1
        r, got = new, tried
        if others == 0:
            break
        if stalled > 8:
            break
    return best, trail


def main():
    rate_hz = float(sys.argv[1])
    named = [c["name"] for c in ABOUT["channels"]]
    channel = int(sys.argv[2]) if sys.argv[2].isdigit() else named.index(sys.argv[2])
    many, first = int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 0
    s = lit.setup()
    c = labels()
    print(f"started {time.strftime('%H:%M:%S')}", flush=True)
    st = light(channel, rate_hz)
    outs = st["outputs_lit"]
    deep = [int(o) for o in outs if st["direct"][o] <= 1.0]
    dev = sorted([o for o in deep if str(c["kind"][o]) in c["development"]], key=lambda o: -st["drive"][o])
    print(f"{named[channel]} at {rate_hz:g} a second: held on {len(st['lit'])}, outputs {len(outs)}, deep {len(deep)}, of these in the "
          f"development half {len(dev)}", flush=True)
    done = {}
    for T in dev[first:first + many]:
        print(f"{name(T)} (neuron {T}; drive {st['drive'][T]:.2f})", flush=True)
        began = time.time()
        best, trail = carve(st, T)
        done[T] = best
        if best is None:
            print(f"   lost at once ({time.time() - began:.0f} s)", flush=True)
        else:
            print(f"   best: {best[0]} other outputs firing in the whole run ({best[1]} in the window), at step {best[3]} "
                  f"({time.time() - began:.0f} s){'  ALONE AMONG THE OUTPUTS' if best[0] == 0 else ''}", flush=True)
    alone = sum(1 for b in done.values() if b is not None and b[0] == 0)
    print(f"alone among the outputs: {alone} of {len(done)}; best counts of other outputs: "
          f"{sorted(b[0] for b in done.values() if b is not None)}", flush=True)
    print(f"done {time.strftime('%H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()

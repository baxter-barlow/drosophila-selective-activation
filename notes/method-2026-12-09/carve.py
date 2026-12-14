"""Light, then carve: command one deep output as the only output that fires, starting from a state that holds it on.

DEVELOPMENT. Nothing here is evidence: no pass marks are attached to this script.

LIGHT. One calm channel, every sensory neuron at a regular rate with a phase of its own (`lit.py`). The run gives a
state: some hundreds of neurons held on, many outputs among them, most of them several synapses from the senses.

CARVE. For a chosen output T of that state, lower the rates of single sensory neurons (never raise them) until T is
the only output still on. The interior is left free: neurons that are not outputs may stay on or go off.

The design is one programme in whole numbers on the wiring, over the neurons the state holds on:
  - a neuron is ON (drive at least 1.15 + m thresholds; its rate a straight line in its drive, fitted between 1.15
    and its drive in the state, and scaled to the rate the run showed) or OFF (drive at most 0.95 - m for a neuron
    inside, 0.8 - m for an output; rate zero);
  - the drive of every neuron is the wiring's: PER * (synapses times rates), from sensory and from ON neurons;
  - neurons that were off stay off (those whose exciting drive in the state was 0.75 or more are held under);
  - T is ON at 1.3 + m or more, every other output is OFF; the margin m is made as large as it will go.
Then the stimulus is RUN in the whole brain, from rest, and read: does T fire, and does any other output?

usage:  python -I carve.py look RATE CHANNEL                     the state, and its outputs by depth and split
        python -I carve.py try RATE CHANNEL HOW_MANY [SECONDS]   carve for the first HOW_MANY deep outputs of the
                                                                 development half (the design line's split)
"""
import json
import pathlib
import sys
import time

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import lit  # noqa: E402
from lit import ABOUT, CHANNELS, OUTPUTS, PER, ROOT, clock_rate

D_ON, D_OFF, D_OFF_OUT, D_TARGET, M_MAX = 1.15, 0.95, 0.80, 1.30, 0.20
C = {}


def labels():
    if not C:
        a = json.loads((ROOT / "data" / "fly-runs" / "labels_783.json").read_text())
        kind = np.array(a["cell_type"], dtype=object)
        side = np.array(a["side"], dtype=object)
        names = sorted(set(str(kind[o]) for o in OUTPUTS))
        order = np.random.default_rng([20261209, 31]).permutation(len(names))
        C.update(kind=kind, side=side, development=set(names[i] for i in order[: len(names) // 2]), types=len(names))
    return C


def name(i):
    c = labels()
    return f"{c['kind'][i]}({str(c['side'][i])[0]})"


def light(channel, rate_hz):
    s = lit.setup()
    if "Wpos" not in s:
        s["Wpos"] = s["W"].maximum(0).tocsr()
    line, st = lit.state([channel], rate_hz, say=False)
    st["I"] = np.asarray(CHANNELS[channel], dtype=np.int64)
    st["r0"] = np.full(len(st["I"]), rate_hz / 1000.0)
    st["line"] = line
    sens = np.where(s["is_sensory"], st["rate"], 0.0)
    st["direct"] = PER * (s["W"] @ sens)
    st["excite"] = PER * (s["Wpos"] @ st["rate"])
    return st


def programme(st, T, inside, calibrate, seconds, near=None):
    """`inside`: the neurons offered as ON or OFF (all others are held off). `calibrate`: (rate, drive) of a run to
    fit each neuron's line to. Returns (rates of the sensory neurons, margin, the ON set told, the drives told)."""
    s = lit.setup()
    W = s["W"]
    I, r0 = st["I"], st["r0"]
    nI, nS = len(I), len(inside)
    rate, drive = calibrate
    pos = np.full(s["n"], -1, dtype=np.int64)
    pos[inside] = np.arange(nS)
    # the wiring among the offered neurons and from the sensory neurons, in thresholds per (spike a millisecond)
    A_SI = PER * W[inside][:, I].toarray()
    A_SS = PER * W[inside][:, inside].toarray()
    # each neuron's line: rate = alpha + beta * drive while ON
    d2 = np.maximum(drive[inside], D_ON + 0.3)
    law = clock_rate(drive[inside])
    scale = np.where((drive[inside] > 1.1) & (law > 0), np.clip(rate[inside] / np.where(law > 0, law, 1.0), 0.7, 1.4), 1.0)
    f1, f2 = scale * clock_rate(np.full(nS, D_ON)), scale * clock_rate(d2)
    beta = (f2 - f1) / (d2 - D_ON)
    alpha = f1 - beta * D_ON
    top = np.maximum(2.0 * rate[inside], f2) + 0.02
    lo = (np.minimum(A_SS, 0) * top[None, :]).sum(axis=1)
    hi = (np.maximum(A_SI, 0) * r0[None, :]).sum(axis=1) + (np.maximum(A_SS, 0) * top[None, :]).sum(axis=1)
    is_out = s["is_output"][inside]
    d_off = np.where(is_out, D_OFF_OUT, D_OFF)
    M1 = np.maximum(D_ON + M_MAX - lo, 0.0) + 1e-6
    M2 = np.maximum(hi - (d_off - M_MAX), 0.0) + 1e-6
    M3 = top + np.abs(alpha) + beta * np.maximum(np.abs(lo), np.abs(hi)) + 1e-6
    # neurons outside that could come on: held under
    outside = np.flatnonzero(~s["is_sensory"] & (pos < 0) & (st["excite"] >= 0.75))
    B_I = PER * W[outside][:, I].toarray()
    B_S = PER * W[outside][:, inside].toarray()
    out_off = np.where(s["is_output"][outside], D_OFF_OUT, D_OFF)
    # variables: r (nI), R (nS), z (nS), m
    nv = nI + 2 * nS + 1
    eye = np.eye(nS)
    zero_I, zero_S = np.zeros((nS, nI)), np.zeros((nS, nS))
    col = lambda x: np.asarray(x, dtype=float).reshape(-1, 1)   # noqa: E731
    rows = [
        (np.hstack([A_SI, A_SS, -np.diag(M1), col(-np.ones(nS))]), D_ON - M1, np.full(nS, np.inf)),            # on
        (np.hstack([A_SI, A_SS, -np.diag(M2), col(np.ones(nS))]), np.full(nS, -np.inf), d_off),                 # off
        (np.hstack([-beta[:, None] * A_SI, eye - beta[:, None] * A_SS, np.diag(M3), col(np.zeros(nS))]),
         np.full(nS, -np.inf), alpha + M3),                                                                      # rate, above
        (np.hstack([-beta[:, None] * A_SI, eye - beta[:, None] * A_SS, -np.diag(M3), col(np.zeros(nS))]),
         alpha - M3, np.full(nS, np.inf)),                                                                       # rate, below
        (np.hstack([zero_I, eye, -np.diag(top), col(np.zeros(nS))]), np.full(nS, -np.inf), np.zeros(nS)),        # off: no rate
        (np.hstack([B_I, B_S, np.zeros((len(outside), nS)), col(np.ones(len(outside)))]),
         np.full(len(outside), -np.inf), out_off),                                                               # outside
    ]
    t = int(pos[T])
    target = np.zeros((1, nv))
    target[0, :nI], target[0, nI:nI + nS], target[0, -1] = A_SI[t], A_SS[t], -1.0
    rows.append((target, np.array([D_TARGET]), np.array([np.inf])))
    A = sparse.csr_matrix(np.vstack([r[0] for r in rows]))
    lb, ub = np.concatenate([r[1] for r in rows]), np.concatenate([r[2] for r in rows])
    z_lo, z_hi = np.zeros(nS), np.ones(nS)
    z_hi[is_out] = 0.0
    z_lo[t] = z_hi[t] = 1.0
    bounds = Bounds(np.concatenate([np.zeros(nI), np.zeros(nS), z_lo, [0.0]]), np.concatenate([r0, top, z_hi, [M_MAX]]))
    cost = np.zeros(nv)
    cost[-1] = -1.0
    if near is not None:
        cost[:nI] = 1e-3 * np.sign(r0 / 2 - near)         # a light pull towards the last stimulus' side
    integrality = np.concatenate([np.zeros(nI), np.zeros(nS), np.ones(nS), [0.0]])
    found = milp(cost, constraints=LinearConstraint(A, lb, ub), integrality=integrality, bounds=bounds,
                 options={"time_limit": float(seconds), "mip_rel_gap": 0.05})
    if found.x is None:
        return None, None, None, found.status, len(outside)
    x = found.x
    r, R, z = x[:nI], x[nI:nI + nS], x[nI + nS:nI + 2 * nS] > 0.5
    told = A_SI @ r + A_SS @ R
    return r, float(x[-1]), inside[z], dict(zip(inside.tolist(), told.tolist())), len(outside)


def trial(st, r):
    """Run the stimulus (rates in spikes a millisecond for the neurons of st['I']) and read it."""
    s = lit.setup()
    hz = np.where(r * 1000.0 >= 8.0, r * 1000.0, 0.0)        # a train slower than 8 a second is left out
    spikes = lit.run(lit.trains(st["I"], hz))
    rate, whole, count, drive = lit.read(spikes)
    inner = ~s["is_sensory"]
    return dict(rate=rate, whole=whole, count=count, drive=drive, lit=np.flatnonzero(inner & (count >= 3)),
                used=int((hz > 0).sum()), spikes=len(spikes))


def carve(st, T, seconds, rounds=3, say=True):
    s = lit.setup()
    inside = st["lit"]
    calibrate = (st["rate"], st["drive"])
    near, history = None, []
    for k in range(rounds):
        began = time.time()
        r, m, on, told, held = programme(st, T, inside, calibrate, seconds, near)
        took = time.time() - began
        if r is None:
            history.append(dict(round=k, programme="none", status=int(on) if on is not None else -1, seconds=took))
            if say:
                print(f"   round {k}: no programme ({took:.0f} s)", flush=True)
            break
        got = trial(st, r)
        outs = np.flatnonzero(s["is_output"] & (got["whole"] > 0))
        late = np.flatnonzero(s["is_output"] & (got["count"] > 0))
        others, others_late = [int(o) for o in outs if o != T], [int(o) for o in late if o != T]
        ok = bool(got["count"][T] >= 3 and not others)
        wrong_on = int(np.setdiff1d(got["lit"], on).size)
        wrong_off = int(np.setdiff1d(on, got["lit"]).size)
        history.append(dict(round=k, margin=m, seconds=took, used=got["used"], told_on=int(len(on)), lit=int(len(got["lit"])),
                            target_spikes=int(got["count"][T]), target_drive=float(got["drive"][T]),
                            others=len(others), others_late=len(others_late), alone=ok, on_not_told=wrong_on,
                            told_not_on=wrong_off))
        if say:
            print(f"   round {k}: margin {m:.3f} ({took:.0f} s, {held} held under outside); {got['used']} of {len(r)} sensory "
                  f"neurons used; told on {len(on)}, on in the run {len(got['lit'])} ({wrong_on} not told, {wrong_off} told "
                  f"and not on); target {int(got['count'][T])} spikes in the window (drive {got['drive'][T]:.2f}, told "
                  f"{told[int(T)]:.2f}); other outputs firing: {len(others)} in the whole run, {len(others_late)} in the "
                  f"window{'  ALONE' if ok else ''}", flush=True)
        if ok:
            break
        # the next programme is fitted to this run, over the same offered neurons, and stays near this stimulus
        calibrate = (np.where(got["count"] >= 3, got["rate"], st["rate"]), np.where(got["count"] >= 3, got["drive"], st["drive"]))
        near = r
    return history


def main():
    what, rate_hz = sys.argv[1], float(sys.argv[2])
    named = [c["name"] for c in ABOUT["channels"]]
    channel = int(sys.argv[3]) if sys.argv[3].isdigit() else named.index(sys.argv[3])
    s = lit.setup()
    c = labels()
    print(f"started {time.strftime('%H:%M:%S')}", flush=True)
    st = light(channel, rate_hz)
    outs = st["outputs_lit"]
    deep = [int(o) for o in outs if st["direct"][o] <= 1.0]
    dev = [o for o in deep if str(c["kind"][o]) in c["development"]]
    print(f"{ABOUT['channels'][channel]['name']} at {rate_hz:g} a second: held on {len(st['lit'])}, outputs {len(outs)}, of these "
          f"not over threshold by the senses' direct drive {len(deep)}, of these in the development half of the cell types "
          f"{len(dev)} ({len(set(str(c['kind'][o]) for o in dev))} types)", flush=True)
    if what == "look":
        d = st["drive"][st["lit"]]
        print("   drive of the held neurons, quartiles: %.2f %.2f %.2f; over 3: %d; at or under 1: %d"
              % (*np.percentile(d, [25, 50, 75]), int((d > 3).sum()), int((d <= 1).sum())))
        for o in dev[:40]:
            print(f"   {name(o):<16} drive {st['drive'][o]:.2f}, direct {st['direct'][o]:.2f}, {st['count'][o]} spikes")
    elif what == "try":
        many, seconds = int(sys.argv[4]), float(sys.argv[5]) if len(sys.argv) > 5 else 60.0
        order = sorted(dev, key=lambda o: -st["drive"][o])
        results = {}
        for T in order[:many]:
            print(f"{name(T)} (neuron {T}; drive {st['drive'][T]:.2f}, direct {st['direct'][T]:.2f})", flush=True)
            results[T] = carve(st, T, seconds)
        alone = sum(1 for h in results.values() if h and h[-1].get("alone"))
        print(f"alone among the outputs: {alone} of {len(results)}", flush=True)
    print(f"done {time.strftime('%H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()

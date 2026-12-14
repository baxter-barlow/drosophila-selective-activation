"""States held on by regular trains: what a stimulus with no chance in it lights, and what the wiring says about it.

DEVELOPMENT. Nothing here is evidence: no pass marks are attached to this script.

A sensory neuron fires a REGULAR train at a rate of its own (150 a second at most), each neuron with a phase of its
own drawn once from a seed. Then nothing in the published model is left to chance. This script runs such a stimulus
in the whole brain, from rest, and asks three things of the state it finds:

  1. Which neurons are held on, and do they fire evenly (the coefficient of variation of their intervals)?
  2. Does the wiring give their rates? For a neuron with a steady drive of D thresholds the model's own equations
     give the interval rho + T(D) (a spike sets membrane and current to zero and for rho the neuron takes nothing).
     The drive of every neuron is computed here from the measured rates of the neurons that send to it.
  3. Which outputs are on, and how much of their drive comes straight from the senses?

usage:  python -I lit.py state RATE CHANNEL [CHANNEL ...]      (channel numbers; RATE in spikes a second)
        python -I lit.py survey RATE [HOW_MANY]                 (calm channels, largest first)
"""
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[2]
import pathlib
import sys
import time

import numpy as np
from scipy import sparse
from scipy.optimize import brentq

ROOT = pathlib.Path(str(_REPO))
HERE = pathlib.Path(__file__).resolve().parent
for folder in (ROOT / "python", ROOT / "python" / "scripts", ROOT / "notes" / "gate-2026-12-09",
               ROOT / "notes" / "control-polytope-2026-12-09"):
    sys.path.insert(0, str(folder))
from check_tu import ABOUT, CHANNELS, OUTPUTS  # noqa: E402

STEP = 0.1                                 # ms
TAU_M, TAU_S, RHO = 20.0, 5.0, 2.2         # ms, the published values
PER = 0.275 * TAU_S / 7.0                  # thresholds of steady drive, for one synapse and one spike a millisecond
SEED = 20261209
STEPS, SETTLE = 4000, 1000                 # a run of 400 ms; rates are read over the last 300 ms
S = {}


def setup():
    if S:
        return S
    from fly_batch import load_wiring
    net = load_wiring(ROOT / "data" / "shiu-model", str(ABOUT["version"]))
    n = net.count
    senders = np.repeat(np.arange(n, dtype=np.int64), np.diff(net.starts))
    W = sparse.csr_matrix((net.synapses, (net.targets, senders)), shape=(n, n))
    W.sum_duplicates()
    sensory = np.unique(np.concatenate(CHANNELS))
    is_sensory = np.zeros(n, dtype=bool)
    is_sensory[sensory] = True
    is_output = np.zeros(n, dtype=bool)
    is_output[OUTPUTS] = True
    S.update(net=net, n=n, W=W, sensory=sensory, is_sensory=is_sensory, is_output=is_output)
    return S


def _table():
    """The clock's rate (spikes a millisecond) against its steady drive D (thresholds), from the model's equations."""
    def left(T, D):
        return D * (1.0 - (TAU_M * np.exp(-T / TAU_M) - TAU_S * np.exp(-T / TAU_S)) / (TAU_M - TAU_S)) - 1.0
    D = np.concatenate([1.0 + np.logspace(-6, 0, 400), np.linspace(2.0, 80.0, 1200)[1:]])
    T = np.array([brentq(left, 1e-9, 5000.0, args=(d,)) for d in D])
    return D, 1.0 / (RHO + T)


TABLE = _table()


def clock_rate(D):
    """Spikes a millisecond of a neuron with steady drive D; zero at or under one threshold."""
    D = np.asarray(D, dtype=float)
    return np.where(D > 1.0, np.interp(D, TABLE[0], TABLE[1]), 0.0)


def clock_slope(D, h=1e-3):
    D = np.asarray(D, dtype=float)
    return np.where(D > 1.0 + h, (clock_rate(D + h) - clock_rate(D - h)) / (2 * h), 0.0)


def trains(neurons, rates, steps=STEPS, start=0, seed=SEED):
    """Regular trains as forced spikes: (step, neuron). A phase of its own for every neuron, drawn once from the seed
    and the neuron's number, so that changing one neuron's rate moves no other neuron's spikes."""
    kicks = []
    for i, r in zip(neurons, rates):
        if r <= 0.0:
            continue
        period = 10000.0 / r
        phase = np.random.default_rng([seed, int(i)]).uniform(0.0, 1.0) * period
        at = np.rint(np.arange(start + phase, steps - 0.5, period)).astype(np.int64)
        kicks += [(int(t), int(i)) for t in at]
    return kicks


def run(kicks, steps=STEPS):
    """Every spike of the whole brain as an array of (step, neuron)."""
    from tln.compiled import run_trial_quick
    s = setup()
    trial = run_trial_quick(s["net"], np.empty(0, dtype=np.int64), np.empty(0), steps * STEP, np.random.default_rng(0),
                            None, True, kicks)
    return np.array(trial.spikes, dtype=np.int64).reshape(-1, 2)


def read(spikes, steps=STEPS, settle=SETTLE):
    """Rates over the window (spikes a millisecond), counts over the whole run, and the drive the wiring gives."""
    s = setup()
    late = spikes[:, 0] >= settle
    count = np.bincount(spikes[late, 1], minlength=s["n"])
    whole = np.bincount(spikes[:, 1], minlength=s["n"])
    rate = count / ((steps - settle) * STEP)
    drive = PER * (s["W"] @ rate)
    return rate, whole, count, drive


def evenness(spikes, neurons, settle=SETTLE):
    """Coefficient of variation of the intervals in the window, for each of `neurons` with four spikes or more."""
    late = spikes[spikes[:, 0] >= settle]
    order = np.lexsort((late[:, 0], late[:, 1]))
    late = late[order]
    wanted = np.zeros(setup()["n"], dtype=bool)
    wanted[neurons] = True
    late = late[wanted[late[:, 1]]]
    out = {}
    cuts = np.flatnonzero(np.diff(late[:, 1])) + 1
    for block in np.split(late, cuts):
        if len(block) >= 4:
            gaps = np.diff(block[:, 0])
            out[int(block[0, 1])] = float(gaps.std() / gaps.mean())
    return out


def quartiles(x):
    return "none" if len(x) == 0 else "%.3f %.3f %.3f" % tuple(np.percentile(x, [25, 50, 75]))


def state(channels, rate_hz, say=True):
    s = setup()
    neurons = np.unique(np.concatenate([CHANNELS[c] for c in channels]))
    began = time.time()
    spikes = run(trains(neurons, np.full(len(neurons), float(rate_hz))))
    took = time.time() - began
    rate, whole, count, drive = read(spikes)
    inner = ~s["is_sensory"]
    lit = np.flatnonzero(inner & (count >= 3))
    ever = np.flatnonzero(inner & (whole >= 1))
    told = clock_rate(drive)
    cv = evenness(spikes, lit)
    sure = lit[drive[lit] > 1.1]
    ratio = rate[sure] / told[sure]
    below = int((drive[lit] <= 1.0).sum())
    silent_over = int((inner & (count == 0) & (drive > 1.1)).sum())
    outs_lit = lit[s["is_output"][lit]]
    outs_ever = ever[s["is_output"][ever]]
    sens_rate = np.where(s["is_sensory"], rate, 0.0)
    direct = PER * (s["W"] @ sens_rate)
    first = int((direct[outs_lit] > 1.0).sum())
    line = dict(channels=list(map(int, channels)), names=[ABOUT["channels"][c]["name"] for c in channels], sensory=len(neurons),
                seconds=took, spikes=len(spikes), ever=len(ever), lit=len(lit), outputs_ever=len(outs_ever),
                outputs_lit=len(outs_lit), outputs_lit_by_direct=first, cv=quartiles(np.array(list(cv.values()))),
                ratio=quartiles(ratio), lit_under_threshold=below, silent_over=silent_over,
                over_a_tenth=int((np.array(list(cv.values())) > 0.1).sum()) if cv else 0)
    if say:
        print(f"{'+'.join(line['names'])} ({line['sensory']} sensory neurons at {rate_hz:g} a second): run {took:.1f} s, "
              f"{len(spikes)} spikes; neurons that spike at all {len(ever)}, held on (3 spikes or more in the window) "
              f"{len(lit)}; outputs {len(outs_ever)} and {len(outs_lit)}, of these {first} over threshold by the senses' "
              f"direct drive alone", flush=True)
        print(f"   evenness of the held neurons (cv of intervals, quartiles): {line['cv']}; over 0.1: {line['over_a_tenth']}"
              f"\n   measured rate over the rate the wiring gives, held neurons with a drive over 1.1 ({len(sure)}): "
              f"{line['ratio']}\n   held on with a mean drive at or under one threshold: {below}; silent with a drive "
              f"over 1.1: {silent_over}", flush=True)
    return line, dict(spikes=spikes, rate=rate, whole=whole, count=count, drive=drive, lit=lit, outputs_lit=outs_lit)


def main():
    what = sys.argv[1]
    setup()
    print(f"started {time.strftime('%H:%M:%S')}", flush=True)
    if what == "state":
        state([int(c) for c in sys.argv[3:]], float(sys.argv[2]))
    elif what == "survey":
        from first_look import calm_channels
        calm = calm_channels()
        size = np.array([len(CHANNELS[c]) for c in calm])
        chosen = calm[np.argsort(-size)][: int(sys.argv[3]) if len(sys.argv) > 3 else 12]
        for c in chosen:
            state([int(c)], float(sys.argv[2]))
    print(f"done {time.strftime('%H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()

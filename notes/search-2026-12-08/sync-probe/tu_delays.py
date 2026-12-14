"""Unequal delays: a run of the whole brain in which every connection has its own delay, and its two checks.

The published model gives every synapse a delay of 1.8 ms (18 steps). `run_delays` is tln.spiking.run_trial with a
delay in steps for each connection (in the order of network.targets). Everything else is the same, in the same
order: integrate, kick, detect, take what arrives (unless frozen), reset.

usage: python -I tu_delays.py equal      every delay at 18 steps: a stored run of the design test again, count for count?
       python -I tu_delays.py brian      unequal delays: the same spikes as Brian2 with the same delays, on 3 s of the whole brain?
"""
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tv_common import BASE, CHANNELS, NAMES, STATE_RATE, network  # noqa: E402


def draw_delays(net, half_width_ms, seed):
    """A delay in steps for every connection: 1.8 ms plus a uniform draw within half_width_ms, rounded, at least one step."""
    if half_width_ms <= 0:
        return np.full(len(net.targets), 18, dtype=np.int64)
    rng = np.random.default_rng([20261209, 51, int(round(100 * half_width_ms)), seed])
    return np.maximum(1, np.rint(18 + rng.uniform(-10 * half_width_ms, 10 * half_width_ms, len(net.targets)))).astype(np.int64)


def run_delays(net, stimulated, rates, duration, rng, delays, silenced=None, record=False, forced=None):
    """Spike counts (and spikes, if asked) of one run from rest with a delay for each connection."""
    p = net.parameters
    steps = int(round(duration / p.step))
    frozen_for = int(round(p.refractory / p.step)) - 1
    keep = float(np.exp(-p.step / p.membrane))
    fade = float(np.exp(-p.step / p.synapse))
    carry = (fade - keep) / (1.0 - p.membrane / p.synapse)
    kick = p.weight * p.kick_factor
    chance = rates * (p.step / 1000.0)
    count = net.count
    v = np.full(count, p.rest)
    g = np.zeros(count)
    spare = np.empty(count)
    wake = np.zeros(count, dtype=np.int64)
    never_frozen = np.zeros(count, dtype=np.bool_)
    never_frozen[stimulated] = True
    sends = np.ones(count, dtype=np.bool_)
    if silenced is not None:
        sends[silenced] = False
    counts = np.zeros(count, dtype=np.int64)
    starts, targets = net.starts, net.targets
    sizes = net.synapses * p.weight
    ring = int(delays.max()) + 1
    due_receivers = [[] for _ in range(ring)]
    due_weights = [[] for _ in range(ring)]
    forced_at = {}
    for at, neuron in forced or []:
        forced_at.setdefault(at, []).append(neuron)
        never_frozen[neuron] = True
    forced_at = {at: np.array(n, dtype=np.int64) for at, n in forced_at.items()}
    arrived = np.zeros(count)
    spikes = []
    nobody = np.empty(0, dtype=np.int64)
    for step in range(steps):
        np.subtract(v, p.rest, out=v)
        np.multiply(v, keep, out=v)
        np.add(v, p.rest, out=v)
        np.multiply(g, carry, out=spare)
        np.add(v, spare, out=v)
        np.multiply(g, fade, out=g)
        kicked = stimulated[rng.random(len(stimulated)) < chance] if len(stimulated) else nobody
        v[kicked] += kick
        if step in forced_at:
            v[forced_at[step]] += kick
        fired = np.flatnonzero(v > p.threshold)
        slot = step % ring
        if due_receivers[slot]:
            receivers = np.concatenate(due_receivers[slot])
            weights = np.concatenate(due_weights[slot])
            due_receivers[slot], due_weights[slot] = [], []
            taken = wake[receivers] <= step
            receivers = receivers[taken]
            np.add.at(arrived, receivers, weights[taken])
            g[receivers] += arrived[receivers]
            arrived[receivers] = 0.0
        if len(fired):
            senders = fired[sends[fired]]
            if len(senders):
                lengths = starts[senders + 1] - starts[senders]
                total = int(lengths.sum())
                if total:
                    ends = np.cumsum(lengths)
                    entries = np.arange(total) + np.repeat(starts[senders] - (ends - lengths), lengths)
                    d = delays[entries]
                    first = int(d[0])
                    if (d == first).all():
                        due_receivers[(step + first) % ring].append(targets[entries])
                        due_weights[(step + first) % ring].append(sizes[entries])
                    else:
                        for dd in np.unique(d):
                            m = d == dd
                            due_receivers[(step + int(dd)) % ring].append(targets[entries[m]])
                            due_weights[(step + int(dd)) % ring].append(sizes[entries[m]])
            v[fired] = p.reset
            g[fired] = 0.0
            wake[fired] = np.where(never_frozen[fired], 0, step + frozen_for + 1)
            counts[fired] += 1
            if record:
                spikes.extend((step, int(n)) for n in fired)
    return counts, spikes


def check_equal():
    net = network()
    s, v, f = 60, 2, 15.0                      # JO-EV4 | BM_FrOr: the design test's smallest state
    milli = int(round(1000 * f))
    steps = 60 * 10000
    state, state_rates = CHANNELS[s], np.full(len(CHANNELS[s]), STATE_RATE)
    times = np.flatnonzero(np.random.default_rng([9195, s, v, milli, 1]).random(steps) < f / 10000.0)
    forced = [(int(t), int(n)) for t in times for n in CHANNELS[v]]
    t = time.time()
    counts, _ = run_delays(net, state, state_rates, 60000.0, np.random.default_rng([9195, s, v, milli]), draw_delays(net, 0.0, 0), forced=forced)
    old = np.load(BASE / f"sync-probe/test4/volley_{s}_{v}.npz")["counts"]
    print(f"every delay at 18 steps, the volley run of {NAMES[s]} | {NAMES[v]} again ({time.time() - t:.0f} s): neurons with a count other than the stored run's: {int((counts != old).sum())} of {len(old)} (spikes {int(counts.sum())} and {int(old.sum())})")


def check_brian():
    from brian2 import Network, NeuronGroup, SpikeGeneratorGroup, SpikeMonitor, Synapses, defaultclock, ms, mV, prefs
    net = network()
    delays = draw_delays(net, 1.5, 0)
    # a pulse of BM_Taste at 0.5 s, and eight spikes of the one sensory neuron of CB4149 at 200 a second from 1.0 s
    kicks = [(5000, int(n)) for n in CHANNELS[NAMES.index("BM_Taste")]] + [(10000 + 50 * j, int(CHANNELS[NAMES.index("CB4149")][0])) for j in range(8)]
    steps = 30000
    t = time.time()
    counts, mine = run_delays(net, np.empty(0, dtype=np.int64), np.empty(0), steps * 0.1, np.random.default_rng(0), delays, record=True, forced=kicks)
    took = time.time() - t
    prefs.codegen.target = "numpy"
    defaultclock.dt = 0.1 * ms
    params = dict(v_0=-52 * mV, v_rst=-52 * mV, v_th=-45 * mV, t_mbr=20 * ms, tau=5 * ms)
    eqs = """
    dv/dt = (v_0 - v + g) / t_mbr : volt (unless refractory)
    dg/dt = -g / tau               : volt (unless refractory)
    rfc                            : second
    """
    neu = NeuronGroup(N=net.count, model=eqs, method="linear", threshold="v > v_th", reset="v = v_rst; g = 0 * mV", refractory="rfc", namespace=params)
    neu.v = params["v_0"]; neu.g = 0 * mV; neu.rfc = 2.2 * ms
    pre = np.repeat(np.arange(net.count), np.diff(net.starts))
    syn = Synapses(neu, neu, "w : volt", on_pre="g += w")
    syn.connect(i=pre, j=net.targets)
    syn.w = net.synapses * 0.275 * mV
    syn.delay = delays * 0.1 * ms
    stimulated = sorted({n for _, n in kicks})
    for n in stimulated:
        neu[int(n)].rfc = 0 * ms
    index = {n: k for k, n in enumerate(stimulated)}
    gen = SpikeGeneratorGroup(len(stimulated), [index[n] for _, n in kicks], [(s - 1) * 0.1 for s, _ in kicks] * ms)
    drive = Synapses(gen, neu, on_pre="v += 68.75 * mV")
    drive.connect(i=np.arange(len(stimulated)), j=np.asarray(stimulated))
    mon = SpikeMonitor(neu)
    t = time.time()
    Network(neu, syn, gen, drive, mon).run(steps * 0.1 * ms, namespace=params)
    theirs = sorted(zip(np.round(np.asarray(mon.t / ms) / 0.1).astype(int).tolist(), np.asarray(mon.i).tolist()))
    mine = sorted(mine)
    print(f"delays drawn within 1.5 ms of 1.8 ms ({int(delays.min())} to {int(delays.max())} steps): the delay run {took:.0f} s, Brian2 {time.time() - t:.0f} s; spikes {len(mine)} and {len(theirs)}; every spike at the same step: {'yes' if mine == theirs else 'NO'}")
    if mine != theirs:
        a, b = set(mine), set(theirs)
        print(f"   only in the delay run {len(a - b)}, only in Brian2 {len(b - a)}; first differences {sorted(a ^ b)[:6]}")


if __name__ == "__main__":
    check_equal() if sys.argv[1] == "equal" else check_brian()

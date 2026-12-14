"""The switch in the original simulator. The published model is set up in Brian2 (as the project's small-network
comparison does: notes/review-2026-12-08/code-library/brian_net.py) on the whole wiring of version 783, and a few
cells of the least-burst test are run in it and, with the same kicks, in the project's own simulator.

In Brian2 a generator fires at step s and the kicked neuron spikes at s + 1; the project's simulator is given the
kick at s + 1, as in that comparison.

usage: python -I tb_brian.py time                 builds the network and runs 100 ms with no stimulus (how long it takes)
       python -I tb_brian.py run [processes]      the cells of tb-cells.json in both simulators -> test8/tb_<k>.npz
       python -I tb_brian.py score                the readings of TB1 and TB2
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tw_common import OUT, PAIR, START, STEPS, network, sensory  # noqa: E402

ON = 100


def brian(net, kicks, steps):
    """Every spike (step, neuron) of the whole brain in Brian2 for generator spikes [(step, neuron)]."""
    from brian2 import Network, NeuronGroup, SpikeGeneratorGroup, SpikeMonitor, Synapses, defaultclock, ms, mV, prefs
    prefs.codegen.target = "numpy"
    defaultclock.dt = 0.1 * ms
    params = dict(v_0=-52 * mV, v_rst=-52 * mV, v_th=-45 * mV, t_mbr=20 * ms, tau=5 * ms)
    eqs = """
    dv/dt = (v_0 - v + g) / t_mbr : volt (unless refractory)
    dg/dt = -g / tau               : volt (unless refractory)
    rfc                            : second
    """
    neu = NeuronGroup(N=net.count, model=eqs, method="linear", threshold="v > v_th", reset="v = v_rst; g = 0 * mV", refractory="rfc", namespace=params)
    neu.v = params["v_0"]
    neu.g = 0 * mV
    neu.rfc = 2.2 * ms
    pre = np.repeat(np.arange(net.count), np.diff(net.starts))
    syn = Synapses(neu, neu, "w : volt", on_pre="g += w", delay=1.8 * ms)
    syn.connect(i=pre, j=net.targets)
    syn.w = net.synapses * 0.275 * mV
    stimulated = sorted({n for _, n in kicks})
    for n in stimulated:
        neu[int(n)].rfc = 0 * ms
    objects = [neu, syn]
    if kicks:
        index = {n: k for k, n in enumerate(stimulated)}
        gen = SpikeGeneratorGroup(len(stimulated), [index[n] for _, n in kicks], [s * 0.1 for s, _ in kicks] * ms)
        drive = Synapses(gen, neu, on_pre="v += 68.75 * mV")
        drive.connect(i=np.arange(len(stimulated)), j=np.asarray(stimulated))
        objects += [gen, drive]
    mon = SpikeMonitor(neu)
    Network(*objects, mon).run(steps * 0.1 * ms, namespace=params)
    return np.round(np.asarray(mon.t / ms) / 0.1).astype(np.int64), np.asarray(mon.i).astype(np.int64)


def one(job):
    from tln.spiking import run_trial
    k, cell = job
    net = network()
    n = sensory(cell["channel"])
    started = time.time()
    at, who = brian(net, [(START + j * cell["interval"] - 1, n) for j in range(cell["count"])], STEPS)
    took = time.time() - started
    trial = run_trial(net, np.empty(0, dtype=np.int64), np.empty(0), STEPS * 0.1, np.random.default_rng(0), None, True, [(START + j * cell["interval"], n) for j in range(cell["count"])])
    mine = np.array(sorted(trial.spikes), dtype=np.int64).reshape(-1, 2)
    theirs = np.array(sorted(zip(at.tolist(), who.tolist())), dtype=np.int64).reshape(-1, 2)
    np.savez_compressed(OUT / f"tb_{k}.npz", brian=theirs, project=mine, seconds=took)
    return k, took, len(theirs), len(mine)


def main():
    if sys.argv[1] == "time":
        net = network()
        t = time.time()
        at, who = brian(net, [], 1000)
        print(f"Brian2, the whole brain, 100 ms with no stimulus: {time.time() - t:.0f} s in all (building included); spikes {len(at)}")
        return
    cells = json.loads((HERE / "tb-cells.json").read_text())["cells"]
    if sys.argv[1] == "run":
        with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 3) as pool:
            for k, took, a, b in pool.imap_unordered(one, list(enumerate(cells)), chunksize=1):
                print(f"cell {k}: Brian2 {took:.0f} s; spikes: Brian2 {a}, the project's simulator {b}", flush=True)
        return
    same_outcome = same_set = identical = 0
    for k, cell in enumerate(cells):
        z = np.load(OUT / f"tb_{k}.npz")
        out = {}
        for name in ("brian", "project"):
            s = z[name]
            late = s[s[:, 0] >= STEPS - 10000]
            counts = np.bincount(late[:, 1], minlength=max(int(s[:, 1].max()) + 1 if len(s) else 1, max(PAIR) + 1))
            out[name] = dict(on=bool((counts[list(PAIR)] >= ON).all()), pair=counts[list(PAIR)].tolist(), fast=set(np.flatnonzero(counts >= 10).tolist()), spikes=len(s))
        b, p = out["brian"], out["project"]
        exact = z["brian"].shape == z["project"].shape and bool((z["brian"] == z["project"]).all())
        same_outcome += b["on"] == p["on"] == bool(cell["set"])
        same_set += b["fast"] == p["fast"]
        identical += exact
        print(f"cell {k}: {cell['channel']}, {cell['count']} spikes at {10000 / cell['interval']:.0f} a second (the closed form: {'set' if cell['set'] else 'not set'}): Brian2 {'ON' if b['on'] else 'off'} (pair {b['pair']} in the last second, {len(b['fast'])} neurons at 10 a second or more, {b['spikes']} spikes in all); "
              f"the project's simulator {'ON' if p['on'] else 'off'} (pair {p['pair']}, {len(p['fast'])} neurons, {p['spikes']} spikes); every spike at the same step: {'yes' if exact else 'NO'}")
    n = len(cells)
    print(f"TB1  the switch is set or not set alike in both simulators, and as the closed form said: {same_outcome} of {n} cells (mark: all): {'PASS' if same_outcome == n else 'FAIL'}")
    print(f"TB2  the neurons at 10 a second or more in the last second are the same set in both simulators: {same_set} of {n} cells (mark: all): {'PASS' if same_set == n else 'FAIL'}")
    print(f"     beside the marks: every spike of every neuron at the same step in both simulators: {identical} of {n} cells")


if __name__ == "__main__":
    main()

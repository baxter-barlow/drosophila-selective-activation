"""Runs of the first demand of lim_test.py in the original simulator (marks-lim1.md).

Up to the first spike of a neuron that is not sensory, a run depends only on what sensory neurons send. So the
published model is set up in Brian2 (tb_brian.brian, as in marks-9.md, marks-11.md and marks-24.md) on the wiring of
the sensory neurons alone, which is the muted brain of lim_test.py, and a sample of the stimuli of one part is given
one after another in windows of WINDOW steps. The same kicks are run in the project's simulator on the same muted
wiring. A generator spike at step s - 1 for a kick at step s.

The sample: SAMPLE stimuli of the part's plan, by lot, from the kinds of the first demand (not the kind `delays`).

usage: python -I lim_brian.py plan <development|test>     -> limit/lim-brian-<part>-plan.json (no run)
       python -I lim_brian.py run <development|test>      -> limit/lim-brian-<part>.npz
       python -I lim_brian.py score <development|test>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lim_cert as L  # noqa: E402
import lim_test as test  # noqa: E402
from tb_brian import brian  # noqa: E402

from tln.spiking import SpikingNetwork, run_trial  # noqa: E402

SAMPLE, WINDOW = 40, 2400


def muted_net():
    """The wiring of the sensory neurons alone: every other neuron sends nothing."""
    s = L.wiring()
    net = s["net"]
    lengths = np.diff(net.starts) * s["is_sensory"]
    sources = np.repeat(np.arange(net.count, dtype=np.int64), np.diff(net.starts))
    keep = s["is_sensory"][sources]
    starts = np.concatenate([[0], np.cumsum(lengths)]).astype(net.starts.dtype)
    return SpikingNetwork(net.count, starts, net.targets[keep], net.synapses[keep], net.parameters)


def plan(part):
    tasks = json.loads((L.OUT / f"lim-test-{part}-plan.json").read_text())["tasks"]
    mine = [t for t in tasks if t["demand"] == "first" and t["kind"] != "delays"]
    order = np.random.default_rng([20261210, 404, 0 if part == "development" else 1]).permutation(len(mine))[:SAMPLE]
    chosen = [mine[i] for i in sorted(order)]
    kinds = {}
    for t in chosen:
        kinds[t["kind"]] = kinds.get(t["kind"], 0) + 1
    (L.OUT / f"lim-brian-{part}-plan.json").write_text(json.dumps([dict(number=t["number"], kind=t["kind"], cls=t["cls"], target=t["target"], forced=t["forced"]) for t in chosen]))
    print(f"{part}: {len(chosen)} stimuli of {len(mine)}, by lot; kinds {kinds}; {len(chosen) * WINDOW} steps in all")


def run(part):
    chosen = json.loads((L.OUT / f"lim-brian-{part}-plan.json").read_text())
    net = muted_net()
    kicks = sorted((w * WINDOW + int(step), int(neuron)) for w, t in enumerate(chosen) for step, neuron in t["forced"])
    steps = len(chosen) * WINDOW
    started = time.time()
    at, who = brian(net, [(s - 1, n) for s, n in kicks], steps)
    took = time.time() - started
    trial = run_trial(net, np.empty(0, dtype=np.int64), np.empty(0), steps * 0.1, np.random.default_rng(0), None, True, kicks)
    project = np.array(sorted(trial.spikes), dtype=np.int64).reshape(-1, 2)
    theirs = np.array(sorted(zip(at.tolist(), who.tolist())), dtype=np.int64).reshape(-1, 2)
    np.savez_compressed(L.OUT / f"lim-brian-{part}.npz", brian=theirs, project=project, seconds=took)
    print(f"{part}: {steps} steps, {len(kicks)} kicks; Brian2 {took:.0f} s; spikes: Brian2 {len(theirs)}, the project's simulator {len(project)}")


def score(part):
    chosen = json.loads((L.OUT / f"lim-brian-{part}-plan.json").read_text())
    z = np.load(L.OUT / f"lim-brian-{part}.npz")
    theirs, project = z["brian"], z["project"]
    same = len(theirs) == len(project) and bool((theirs == project).all())
    print(f"{part}: spikes in Brian2 {len(theirs)}, in the project's simulator {len(project)}; the same spikes at the same steps: {same}")
    is_sensory = L.wiring()["is_sensory"]
    agree = events = 0
    for w, t in enumerate(chosen):
        found = []
        for spikes in (theirs, project):
            mine = spikes[(spikes[:, 0] >= w * WINDOW) & (spikes[:, 0] < (w + 1) * WINDOW)]
            at, who, _ = test.event(mine, ~is_sensory, is_sensory)
            found.append((at, tuple(who)))
        events += int(found[1][0] >= 0)
        agree += int(found[0] == found[1])
    print(f"   windows {len(chosen)}; with a first neuron that is not sensory {events}; the same first step and the same neurons at it in both simulators: {agree}")


def main():
    {"plan": plan, "run": run, "score": score}[sys.argv[1]](sys.argv[2])


if __name__ == "__main__":
    main()

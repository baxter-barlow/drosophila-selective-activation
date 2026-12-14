"""Development (no marks; nothing here is evidence): the stimuli the referee built for the outputs that section 4f had
left between Proposition L3 and Proposition L2, run once more by the session that asked for the referee.

The referee's files lim-referee/j2_stimuli.json and k2_stimuli.json hold, for 22 outputs, trains of kicks on sensory
neurons (some of them inhibiting: shields) under which, by its report, the output is the first neuron to fire that the
stimulus does not kick. Here, with code of this session (only the rule that turns a stored train into kicks is the
referee's, since it defines the stimulus):

    - the kicks are on sensory neurons only, and of the class (one kick each; gaps of 66 steps or more; of 23 or more);
    - the model is run with nothing silenced until just after the step the referee gives;
    - the first spike of a neuron that is not sensory is read: its step, and which neurons fire at that step;
    - the class of the spikes the sensory neurons FIRED before that step is read, as the marks of marks-lim1.md do.

usage: python -I lim_recheck.py      -> prints
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lim_cert as L  # noqa: E402

from tln.spiking import run_trial  # noqa: E402

GAP = {"one spike": None, "150 a second": 66, "gap of 23 steps": 23}
ORDER = ("one spike", "150 a second", "gap of 23 steps", "a spike at every step")


def kicks_of(rec):
    """The referee's rule (lim-referee/k3_verify.py): a train is (neuron, gap, spikes, steps from the last arrival to the reading)."""
    at = rec["reading"]
    kicks = []
    if "trains" in rec:
        for nn, gg, m, q in rec["trains"]:
            kicks += [(at - 18 - q - gg * s, nn) for s in range(m)]
    else:
        for nn, gg, m, q in rec["exciting_trains"]:
            kicks += [(at - 18 - q - gg * s, nn) for s in range(m)]
        for nn, gs, phase in rec["shield_trains"]:
            last = at - 18 - phase
            kicks += [(t, nn) for t in range(last, -1, -gs)] + [(t, nn) for t in range(last + gs, at + 3, gs)]
    return sorted(set(kicks))


def narrowest(steps, neurons):
    """The narrowest class that every neuron's spikes satisfy."""
    if not len(steps):
        return "one spike"
    order = np.lexsort((steps, neurons))
    n, s = neurons[order], steps[order]
    same = n[1:] == n[:-1]
    if not same.any():
        return "one spike"
    least = int((s[1:] - s[:-1])[same].min())
    return "150 a second" if least >= 66 else "gap of 23 steps" if least >= 23 else "a spike at every step"


def main():
    s = L.wiring()
    net, is_sensory = s["net"], s["is_sensory"]
    first = {r["neuron"]: r for r in json.loads((L.OUT / "lim-first-outputs.json").read_text())["results"]}
    design = {r["neuron"]: r for r in json.loads((L.OUT / "lim-design-outputs.json").read_text())}
    records = json.loads((HERE / "lim-referee" / "j2_stimuli.json").read_text()) + json.loads((HERE / "lim-referee" / "k2_stimuli.json").read_text())
    nobody, none = np.empty(0, dtype=np.int64), np.empty(0)
    passed, by_class = 0, {}
    started = time.time()
    for rec in records:
        j, cls, fires = int(rec["output"]), rec["cls"], int(rec["fires_at"])
        kicks = [(int(a), int(b)) for a, b in kicks_of(rec)]
        steps = np.array([a for a, _ in kicks], dtype=np.int64)
        who = np.array([b for _, b in kicks], dtype=np.int64)
        on_sensory = bool(is_sensory[who].all()) and bool((steps >= 0).all())
        kick_class = narrowest(steps, who)
        of_class = on_sensory and ORDER.index(kick_class) <= ORDER.index(cls)
        t0 = time.time()
        spikes = np.array(run_trial(net, nobody, none, (fires + 3) * net.parameters.step, np.random.default_rng(0), None, True, kicks).spikes, dtype=np.int64).reshape(-1, 2)
        rest = spikes[~is_sensory[spikes[:, 1]]]
        at = int(rest[:, 0].min()) if len(rest) else -1
        firsts = sorted(int(x) for x in np.unique(rest[rest[:, 0] == at, 1])) if at >= 0 else []
        sens = spikes[is_sensory[spikes[:, 1]] & (spikes[:, 0] < at)] if at >= 0 else spikes[is_sensory[spikes[:, 1]]]
        fired_class = narrowest(sens[:, 0], sens[:, 1])
        own = len(sens) - int((steps < at).sum()) if at >= 0 else 0            # spikes of sensory neurons beyond their kicks
        ok = of_class and firsts == [j] and at == fires and ORDER.index(fired_class) <= ORDER.index(cls)
        passed += ok
        by_class.setdefault(cls, []).append((j, ok))
        l2 = first[j]["lead"][cls] if j in first else 0.0
        l3 = design[j]["lead"][cls] if j in design else 0.0
        print(f"{cls:16s} output {j:6d}: lead by L2 {l2:.4f}, by L3 {l3:.4f}; {len(kicks)} kicks on {len(set(who.tolist()))} sensory neurons ({int((~np.isin(who, np.flatnonzero(s['w'][j].toarray().ravel() > 0))).sum())} kicks on neurons that do not excite the target);"
              f" kicks of the class: {of_class}; first neuron that is not sensory fires at step {at} (the referee: {fires}): {firsts[:5]}; spikes fired by sensory neurons before it are of the class: {fired_class == cls or ORDER.index(fired_class) <= ORDER.index(cls)}"
              f" (beyond their kicks: {own}); HOLDS: {ok}; {time.time() - t0:.0f} s", flush=True)
    print(f"stimuli that hold: {passed} of {len(records)}; by class: " + "; ".join(f"{c}: {sum(ok for _, ok in v)} of {len(v)}" for c, v in by_class.items()) + f"; seconds {time.time() - started:.0f}")
    for cls in GAP:
        can = {j for j, r in first.items() if r["lead"][cls] > 1.0}
        made = {j for j, r in design.items() if r["lead"][cls] > 1.0}
        shown = {j for c, v in by_class.items() if c == cls for j, ok in v if ok}
        print(f"   {cls:16s}: can be first at most (L2) {len(can)}; a stimulus by L3's programme {len(made)}; between them {len(can - made)}; of those, with a stimulus of the referee that holds here {len((can - made) & shown)}; left {sorted((can - made) - shown)};"
              f" others it gave {sorted(shown - (can - made))}")


if __name__ == "__main__":
    main()

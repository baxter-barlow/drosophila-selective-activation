"""Referee: every stimulus of j2_stimuli.json and k2_stimuli.json checked once more WITHOUT a simulator, from the
kernel and the whole-number counts: step by step up to the target's spike,
  - the kicks are of the class (from the kick list);
  - no neuron that is not kicked, other than the target, is over threshold at any step up to and at the target's step;
  - no kicked sensory neuron can fire by itself: the EXCITING part of what it gets (no inhibition counted, nothing
    cleared) stays under threshold at every step;
  - the target passes threshold at the step the run had.
Margins are printed as shares of T, so that rounding (about 1e-13) can be judged against them."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import ref_kernel as K
from ref_wiring import Wiring

W = Wiring()
n = W.n
HERE = Path(__file__).resolve().parent
S_exc = W.S.maximum(0).tocsr()
GAP = {"one spike": None, "150 a second": 66, "gap of 23 steps": 23}
started = time.time()


def kicks_of_record(rec):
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


records = json.loads((HERE / "j2_stimuli.json").read_text()) + json.loads((HERE / "k2_stimuli.json").read_text())
good = 0
for rec in records:
    j, cls, at, fires = rec["output"], rec["cls"], rec["reading"], rec["fires_at"]
    g = GAP[cls]
    kicks = kicks_of_record(rec)
    by = {}
    for s, i in kicks:
        by.setdefault(i, []).append(s)
    neurons = sorted(by)
    in_class = all(W.is_s[i] for i in neurons) and (all(len(v) == 1 for v in by.values()) if g is None else all(min(np.diff(sorted(v)), default=10 ** 9) >= g for v in by.values()))
    cols = W.col[np.array(neurons)]
    sub = W.S[:, cols].tocsr()
    sub_e = S_exc[:, cols]
    touched = np.flatnonzero(np.diff(sub.indptr) > 0)
    sub_t, sub_et = sub[touched], sub_e[touched]
    kicked = np.zeros(n, dtype=bool); kicked[np.array(neurons)] = True
    is_kicked_t = kicked[touched]
    last = fires + 1
    y = np.zeros((len(neurons), last))
    for a, nn in enumerate(neurons):
        for s in by[nn]:
            lo = s + 19
            if lo < last:
                y[a, lo:] += K.H[1:last - lo + 1]
    tpos = int(np.flatnonzero(touched == j)[0])
    worst_other, worst_kicked, first_over, target_at = 0.0, 0.0, None, None
    for step in range(last):
        v = (sub_t @ y[:, step]) / K.PEAK / K.T                  # in thresholds
        ve = (sub_et @ y[:, step]) / K.PEAK / K.T
        target_at = float(v[tpos])
        others = v.copy(); others[tpos] = -np.inf; others[is_kicked_t] = -np.inf
        worst_other = max(worst_other, float(others.max()))
        if is_kicked_t.any():
            worst_kicked = max(worst_kicked, float(ve[is_kicked_t].max()))
        if first_over is None and v[tpos] > 1.0:
            first_over = step
    ok = in_class and worst_other < 1.0 and worst_kicked < 1.0 and first_over == fires
    good += ok
    print(f"{cls:16s} output {j:6d}: {len(kicks)} kicks on {len(neurons)} sensory neurons, of the class: {in_class}; the target first over T at step {first_over} (the run: {fires}), at {target_at:.6f} T;"
          f" highest other neuron that is not kicked, up to that step: {worst_other:.6f} T; highest exciting part on a kicked sensory neuron: {worst_kicked:.6f} T; ALL HOLD: {ok}")
print(f"stimuli that pass every check: {good} of {len(records)}; seconds {time.time() - started:.0f}")
rec = next(r for r in records if r["output"] == 48718)
print("output 48718, one spike each: (sensory neuron, step of its one kick), reading step %d: %s" % (rec["reading"], sorted((nn, rec["reading"] - 18 - q) for nn, gg, m, q in rec["trains"])))
print("   inhibiting sensory neurons among them:", rec["shield_neurons"])

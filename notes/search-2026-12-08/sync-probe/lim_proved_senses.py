"""Development (no marks; nothing here is evidence): a command through the SENSES that is proved for the whole run (lim-keys.md,
predictions Q1 to Q3, committed before this file was run).

A chosen sensory neuron fires a regular train with a gap of 66 steps (150 a second), with a phase of its own; the others are
silent. A train's activity lies between Q (its trough) and P (its peak), from the kernel. For an output j and a set X:

    Q C+(j) - P C-(j) >= 1.02 T                         the output fires
    P C+(j) <= 1.2 T                                    its drive is low, so that K4 bounds what it sends by g
    P C+(m) - Q C-(m) + max(0, W[m, j]) g < 0.98 T      every other neuron of the brain, sensory ones included

Then (Propositions K4 and K6) the output fires while the trains last and no other neuron ever fires, with nothing silenced.

    find   a programme in whole numbers for each output the senses can command at 150 a second; every set found is checked
           again with the exact figures (no run)
    run    every set found, in the model, nothing silenced

usage: python -I lim_proved_senses.py find | run
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lim_cert as L  # noqa: E402

GAP = 66
CLASS = "150 a second"
LIMIT = 60                     # seconds a search for one output may take
OUT = L.OUT / "lim-proved-senses.json"
TRAIN, FIRST, TAIL = 3000, 10, 500


def figures():
    k = L.kernel()
    h, T = k["h"], k["T"]
    peak = h.max()
    lattice = np.array([h[o::GAP].sum() for o in range(GAP)]) / peak         # the steady train read at each offset of its gap
    P, Q = float(lattice.max()), float(lattice.min())

    def box(gap):
        return max(h[o::gap].sum() for o in range(gap)) / peak

    def sending(drive):                                                        # K4, as lim_keys_proof.py uses it
        x = drive - 1.0 + 0.05
        gap = 23 if x >= 1.0 else int(min(4000, max(23, np.floor(200.0 * np.log(1.0 / x)))))
        return box(gap)

    return T, P, Q, sending


def find():
    T, P, Q, sending = figures()
    g_top = sending(1.2)
    s = L.wiring()
    st = L.setting("design")                                                   # rows: every neuron; columns: the sensory neurons
    m, mc, place = st["m"], st["mc"], st["place"]
    w = s["w"]
    first = {r["neuron"]: r for r in json.loads((L.OUT / "lim-first-outputs.json").read_text())["results"]}
    can = sorted(j for j, r in first.items() if r["lead"][CLASS] >= 1.0)
    print(f"a train with a gap of {GAP} steps: peak P = {P:.4f}, trough Q = {Q:.4f} peaks of one spike; the sending counted for a drive of 1.2 thresholds: {g_top:.3f}; outputs the senses can command at 150 a second: {len(can)}")
    out = []
    started = time.time()
    for j_neuron in can:
        j = int(place[j_neuron])
        row = m.getrow(j)
        excite = row.indices[row.data > 0]
        send = np.asarray(w[:, j_neuron].maximum(0).todense()).ravel() * g_top       # what the output can send to each neuron, at most
        send_rows = send[st["rows"]]
        could = P * np.asarray(mc[:, excite].maximum(0).sum(axis=1)).ravel() + send_rows
        could[j] = 0.0
        rows = np.flatnonzero(could >= 0.98 * T)                                   # the neurons that the set could bring to threshold
        shields = st["negative"][np.unique(st["m_negative"][rows].indices)] if len(rows) and len(st["negative"]) else np.empty(0, dtype=np.int64)
        cols = np.union1d(excite, shields)
        a = mc[:, cols].tocsr()
        plus, minus = a.maximum(0), (-a).maximum(0)
        tj_plus, tj_minus = np.asarray(plus.getrow(j).todense()).ravel(), np.asarray(minus.getrow(j).todense()).ravel()
        cons = [LinearConstraint((Q * tj_plus - P * tj_minus)[None, :], lb=1.02 * T, ub=np.inf),
                LinearConstraint((P * tj_plus)[None, :], lb=-np.inf, ub=1.2 * T)]
        if len(rows):
            cons.append(LinearConstraint((P * plus[rows] - Q * minus[rows]).toarray(), lb=-np.inf, ub=0.98 * T - send_rows[rows] - 1e-6))
        res = milp(c=np.ones(len(cols)), constraints=cons, integrality=np.ones(len(cols)), bounds=Bounds(0, 1), options=dict(time_limit=LIMIT))
        record = dict(neuron=int(j_neuron), lead=float(first[j_neuron]["lead"][CLASS]), status=int(res.status), found=False, checked=False)
        if res.x is not None and res.status in (0, 1):
            x = np.round(res.x).astype(np.int64)
            chosen = cols[x > 0]
            sub = mc[:, chosen]
            cp = np.asarray(sub.maximum(0).sum(axis=1)).ravel()
            cm = np.asarray((-sub).maximum(0).sum(axis=1)).ravel()
            fires = Q * cp[j] - P * cm[j]
            drive = P * cp[j] / T
            g = sending(drive)
            load = P * cp - Q * cm + np.asarray(w[:, j_neuron].maximum(0).todense()).ravel()[st["rows"]] * g
            load[j] = -np.inf
            ok = fires >= T * (1 + 1e-6) and drive < 2.0 and load.max() < T * (1 - 1e-6)
            record.update(found=True, checked=bool(ok), neurons=[int(v) for v in st["cols"][chosen]], synapses_on_the_output=float(cp[j]), inhibiting_on_the_output=float(cm[j]),
                          least_reading=float(fires / T), drive=float(drive), sending=float(g), largest_load=float(load.max() / T),
                          shields=int((np.asarray(sub.min(axis=0).todense()).ravel() < 0).sum()))
        out.append(record)
    OUT.write_text(json.dumps(out))
    good = [r for r in out if r["checked"]]
    print(f"a set found and checked with the exact figures: {len(good)} of {len(can)} (found and not passing the check: {sum(r['found'] and not r['checked'] for r in out)}; "
          f"no set, by the status of the search: {sorted(set(r['status'] for r in out if not r['found']))}); {time.time() - started:.0f} s")
    if good:
        print(f"   sensory neurons in a set, quartiles {np.percentile([len(r['neurons']) for r in good], [25, 50, 75]).tolist()}; sets with an inhibiting sensory neuron {sum(r['shields'] > 0 for r in good)}; "
              f"largest load on another neuron, quartiles {np.round(np.percentile([r['largest_load'] for r in good], [25, 50, 75]), 3).tolist()} thresholds, the largest {max(r['largest_load'] for r in good):.4f}; "
              f"least reading of the output, quartiles {np.round(np.percentile([r['least_reading'] for r in good], [25, 50, 75]), 3).tolist()}")
        leads = np.array([r["lead"] for r in out])
        got = np.array([r["checked"] for r in out])
        for lo, hi in ((1.0, 1.1), (1.1, 1.22), (1.22, 1.5), (1.5, 2.0), (2.0, 1e9)):
            sel = (leads >= lo) & (leads < hi)
            print(f"   lead {lo} to {hi if hi < 1e8 else 'more'}: {int(got[sel].sum())} of {int(sel.sum())}")
    print(f"Q1  {len(good)} outputs with a set that passes the proof; predicted at least 90: {'held' if len(good) >= 90 else 'FAILED'}")


def run():
    from tln.spiking import run_trial
    s = L.wiring()
    net, is_sensory = s["net"], s["is_sensory"]
    nobody, none = np.empty(0, dtype=np.int64), np.empty(0)
    good = [r for r in json.loads(OUT.read_text()) if r["checked"]]
    rng = np.random.default_rng(20261210)
    as_told = three = 0
    counts_all = []
    started = time.time()
    for r in good:
        j = r["neuron"]
        kicks = []
        for i in r["neurons"]:
            phase = int(rng.integers(0, GAP))
            kicks += [(FIRST + phase + t, int(i)) for t in range(0, TRAIN, GAP)]
        kicks.sort()
        steps = FIRST + GAP + TRAIN + TAIL
        spikes = np.array(run_trial(net, nobody, none, steps * net.parameters.step, np.random.default_rng(0), None, True, kicks).spikes, dtype=np.int64).reshape(-1, 2)
        counts = np.bincount(spikes[:, 1], minlength=net.count)
        driven = np.array(r["neurons"], dtype=np.int64)
        kicked = np.bincount(np.array([b for _, b in kicks], dtype=np.int64), minlength=net.count)
        allowed = np.zeros(net.count, dtype=bool)
        allowed[driven] = True
        allowed[j] = True
        stray = np.flatnonzero((counts > 0) & ~allowed)
        extra = int((counts[driven] != kicked[driven]).sum())
        own = int(counts[j])
        ok = own >= 1 and len(stray) == 0 and extra == 0
        as_told += ok
        three += own >= 3
        counts_all.append(own)
        if not ok:
            print(f"   output {j}: spikes of the output {own}; other neurons that spike {len(stray)}; driven sensory neurons with spikes other than their kicks {extra}: NOT as told")
    n = len(good)
    print(f"Q2  nothing silenced, {TRAIN // 10} ms of trains: as told for {as_told} of {n} sets; predicted every one: {'held' if as_told == n else 'FAILED'}")
    print(f"Q3  the output spikes three times or more for {three} of {n} ({three / n:.3f}); predicted 0.90 or more: {'held' if three / n >= 0.9 else 'FAILED'}; spikes of the output, quartiles {np.percentile(counts_all, [25, 50, 75]).tolist()}")
    print(f"{time.time() - started:.0f} s")


if __name__ == "__main__" and sys.argv[1] in ("find", "run"):
    {"find": find, "run": run}[sys.argv[1]]()


LEVELS = (66, 76, 88, 102, 120, 140)        # gaps in steps: a chosen sensory neuron fires at one of these rates (150 down to 71 a second)


def find_finer():
    """Beside the predictions: for the outputs with no set at one rate, the same programme with a choice of rates for each
    sensory neuron (never faster than 150 a second). The check with the exact figures is the same proof."""
    k = L.kernel()
    h, T = k["h"], k["T"]
    peak = h.max()
    T_, P66, Q66, sending = figures()
    PQ = []
    for gap in LEVELS:
        lattice = np.array([h[o::gap].sum() for o in range(gap)]) / peak
        PQ.append((float(lattice.max()), float(lattice.min())))
    g_top = sending(1.2)
    s = L.wiring()
    st = L.setting("design")
    m, mc, place = st["m"], st["mc"], st["place"]
    w = s["w"]
    stored = json.loads(OUT.read_text())
    todo = [r["neuron"] for r in stored if not r["checked"]]
    print(f"levels (gap in steps: peak, trough): {[(g, round(p, 3), round(q, 3)) for g, (p, q) in zip(LEVELS, PQ)]}; outputs with no set at one rate: {len(todo)}")
    started = time.time()
    found = 0
    for j_neuron in todo:
        j = int(place[j_neuron])
        row = m.getrow(j)
        excite = row.indices[row.data > 0]
        send_all = np.asarray(w[:, j_neuron].maximum(0).todense()).ravel()
        send_rows = send_all[st["rows"]] * g_top
        could = PQ[0][0] * np.asarray(mc[:, excite].maximum(0).sum(axis=1)).ravel() + send_rows
        could[j] = 0.0
        rows = np.flatnonzero(could >= 0.98 * T)
        shields = st["negative"][np.unique(st["m_negative"][rows].indices)] if len(rows) and len(st["negative"]) else np.empty(0, dtype=np.int64)
        cols = np.union1d(excite, shields)
        a = mc[:, cols].tocsr()
        plus, minus = a.maximum(0), (-a).maximum(0)
        n = len(cols)
        tj_plus, tj_minus = np.asarray(plus.getrow(j).todense()).ravel(), np.asarray(minus.getrow(j).todense()).ravel()
        rp, rm = (plus[rows].toarray(), minus[rows].toarray()) if len(rows) else (np.zeros((0, n)), np.zeros((0, n)))
        fire = np.concatenate([q * tj_plus - p * tj_minus for p, q in PQ])
        top = np.concatenate([p * tj_plus for p, q in PQ])
        others = np.hstack([p * rp - q * rm for p, q in PQ])
        once = np.hstack([np.eye(n)] * len(LEVELS))
        cons = [LinearConstraint(fire[None, :], lb=1.02 * T, ub=np.inf), LinearConstraint(top[None, :], lb=-np.inf, ub=1.2 * T), LinearConstraint(once, lb=-np.inf, ub=1.0)]
        if len(rows):
            cons.append(LinearConstraint(others, lb=-np.inf, ub=0.98 * T - send_rows[rows] - 1e-6))
        res = milp(c=np.ones(n * len(LEVELS)), constraints=cons, integrality=np.ones(n * len(LEVELS)), bounds=Bounds(0, 1), options=dict(time_limit=LIMIT))
        rec = next(r for r in stored if r["neuron"] == j_neuron)
        if res.x is None or res.status not in (0, 1):
            continue
        x = np.round(res.x).astype(np.int64).reshape(len(LEVELS), n)
        cp, cm_peak, cp_trough, cm_trough = np.zeros(m.shape[0]), np.zeros(m.shape[0]), np.zeros(m.shape[0]), np.zeros(m.shape[0])
        neurons, gaps = [], []
        for lv, (p, q) in enumerate(PQ):
            chosen = cols[x[lv] > 0]
            if not len(chosen):
                continue
            sub = mc[:, chosen]
            ex = np.asarray(sub.maximum(0).sum(axis=1)).ravel()
            ih = np.asarray((-sub).maximum(0).sum(axis=1)).ravel()
            cp += p * ex
            cp_trough += q * ex
            cm_peak += p * ih
            cm_trough += q * ih
            neurons += [int(v) for v in st["cols"][chosen]]
            gaps += [LEVELS[lv]] * len(chosen)
        fires = cp_trough[j] - cm_peak[j]
        drive = cp[j] / T
        g = sending(drive)
        load = cp - cm_trough + send_all[st["rows"]] * g
        load[j] = -np.inf
        ok = fires >= T * (1 + 1e-6) and drive < 2.0 and load.max() < T * (1 - 1e-6) and len(set(neurons)) == len(neurons)
        if ok:
            found += 1
            rec.update(found=True, checked=True, finer=True, neurons=neurons, gaps=gaps, least_reading=float(fires / T), drive=float(drive), sending=float(g), largest_load=float(load.max() / T))
    OUT.write_text(json.dumps(stored))
    good = [r for r in stored if r["checked"]]
    print(f"with a choice of rates: a set found and checked for {found} more outputs; in all {len(good)} of {len(stored)}; {time.time() - started:.0f} s")


def run_finer():
    from tln.spiking import run_trial
    s = L.wiring()
    net = s["net"]
    nobody, none = np.empty(0, dtype=np.int64), np.empty(0)
    good = [r for r in json.loads(OUT.read_text()) if r["checked"] and r.get("finer")]
    rng = np.random.default_rng(20261211)
    as_told, spikes_of = 0, []
    for r in good:
        j = r["neuron"]
        kicks = []
        for i, gap in zip(r["neurons"], r["gaps"]):
            phase = int(rng.integers(0, gap))
            kicks += [(FIRST + phase + t, int(i)) for t in range(0, TRAIN, gap)]
        kicks.sort()
        steps = FIRST + max(LEVELS) + TRAIN + TAIL
        spikes = np.array(run_trial(net, nobody, none, steps * net.parameters.step, np.random.default_rng(0), None, True, kicks).spikes, dtype=np.int64).reshape(-1, 2)
        counts = np.bincount(spikes[:, 1], minlength=net.count)
        driven = np.array(r["neurons"], dtype=np.int64)
        kicked = np.bincount(np.array([b for _, b in kicks], dtype=np.int64), minlength=net.count)
        allowed = np.zeros(net.count, dtype=bool)
        allowed[driven] = True
        allowed[j] = True
        stray = np.flatnonzero((counts > 0) & ~allowed)
        extra = int((counts[driven] != kicked[driven]).sum())
        ok = counts[j] >= 1 and len(stray) == 0 and extra == 0
        as_told += ok
        spikes_of.append(int(counts[j]))
        if not ok:
            print(f"   output {j}: spikes of the output {int(counts[j])}; other neurons that spike {len(stray)}; driven sensory neurons with spikes other than their kicks {extra}: NOT as told")
    print(f"the sets with a choice of rates, nothing silenced: as told for {as_told} of {len(good)}; spikes of the output, quartiles {np.percentile(spikes_of, [25, 50, 75]).tolist() if spikes_of else []}")


if __name__ == "__main__" and sys.argv[1] in ("find-finer", "run-finer"):
    {"find-finer": find_finer, "run-finer": run_finer}[sys.argv[1]]()


LEAD = 2000          # steps (200 ms) by which an inhibiting sensory neuron of a set begins before, and ends after, the exciting ones


def run_led():
    """Q4: every set, with its inhibiting sensory neurons leading and trailing the exciting ones by LEAD steps; nothing silenced."""
    from tln.spiking import run_trial
    s = L.wiring()
    net, w = s["net"], s["w"]
    wc = w.tocsc()
    nobody, none = np.empty(0, dtype=np.int64), np.empty(0)
    good = [r for r in json.loads(OUT.read_text()) if r["checked"]]
    rng = np.random.default_rng(20261212)
    as_told = with_shield = 0
    spikes_of = []
    started = time.time()
    for r in good:
        j = r["neuron"]
        gaps = r.get("gaps", [GAP] * len(r["neurons"]))
        kicks, shield_here = [], False
        for i, gap in zip(r["neurons"], gaps):
            phase = int(rng.integers(0, gap))
            inhibits = wc.data[wc.indptr[i]:wc.indptr[i + 1]].min() < 0
            if inhibits:
                shield_here = True
                kicks += [(FIRST + phase + t, int(i)) for t in range(0, TRAIN + 2 * LEAD, gap)]
            else:
                kicks += [(FIRST + LEAD + phase + t, int(i)) for t in range(0, TRAIN, gap)]
        kicks.sort()
        steps = FIRST + 2 * LEAD + TRAIN + max(LEVELS) + TAIL
        spikes = np.array(run_trial(net, nobody, none, steps * net.parameters.step, np.random.default_rng(0), None, True, kicks).spikes, dtype=np.int64).reshape(-1, 2)
        counts = np.bincount(spikes[:, 1], minlength=net.count)
        driven = np.array(r["neurons"], dtype=np.int64)
        kicked = np.bincount(np.array([b for _, b in kicks], dtype=np.int64), minlength=net.count)
        allowed = np.zeros(net.count, dtype=bool)
        allowed[driven] = True
        allowed[j] = True
        stray = np.flatnonzero((counts > 0) & ~allowed)
        extra = int((counts[driven] != kicked[driven]).sum())
        ok = counts[j] >= 1 and len(stray) == 0 and extra == 0
        as_told += ok
        with_shield += shield_here
        spikes_of.append(int(counts[j]))
        if not ok:
            print(f"   output {j}: spikes of the output {int(counts[j])}; other neurons that spike {len(stray)}; driven sensory neurons with spikes other than their kicks {extra}: NOT as told")
    print(f"Q4  {len(good)} sets ({with_shield} with an inhibiting sensory neuron, which leads and trails by {LEAD // 10} ms), nothing silenced: as told for {as_told}; predicted every one: {'held' if as_told == len(good) else 'FAILED'}; "
          f"spikes of the output, quartiles {np.percentile(spikes_of, [25, 50, 75]).tolist()}; {time.time() - started:.0f} s")


if __name__ == "__main__" and sys.argv[1] == "run-led":
    run_led()

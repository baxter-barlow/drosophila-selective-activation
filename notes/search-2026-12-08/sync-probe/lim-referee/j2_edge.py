"""Referee check J2: the stimuli of j_edge.py made again with a wider search, stored (j2_stimuli.json), and each
verified three ways: (a) the kicks are of the class (one kick each, or every neuron's kicks g steps or more apart),
checked from the kick list; (b) run_trial with nothing silenced: the first spike that is not a kick's own is the
target's, alone at its step; (c) run_trial with every neuron that is not sensory silenced gives the same first event.
For the class of one spike each, (d): the potentials of every neuron of the brain computed from the kernel by a formula
of my own (no simulator), step by step up to the target's spike.

usage: python -I j2_edge.py <seconds>
"""
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[4]
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(_REPO / "python"))
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

import ref_kernel as K
from ref_common import LIMIT
from ref_wiring import Wiring
from tln.spiking import run_trial
from j_edge import passages, table, kicks_of          # my own helpers (j_edge.py runs nothing on import)

W = Wiring()
n = W.n
started = time.time()
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 240.0
first_out = {r["neuron"]: r for r in json.loads((LIMIT / "lim-first-outputs.json").read_text())["results"]}
design = {r["neuron"]: r for r in json.loads((LIMIT / "lim-design-outputs.json").read_text())}
GAPMIN = {"one spike": None, "150 a second": 66, "gap of 23 steps": 23}
INH = set(W.inh_cols.tolist())
S_exc = W.S.maximum(0).tocsr()
muted = np.flatnonzero(~W.is_s)
nobody, none_r = np.empty(0, dtype=np.int64), np.empty(0)


def programme(j, top, limit, hold_sensory):
    """L2's programme (exciting carriers of j and every inhibiting sensory neuron). With hold_sensory, every sensory
    neuron is held too, by the EXCITING part of what it gets (its own spike clears inhibition)."""
    row = W.S_csr.getrow(j)
    exc = row.indices[row.data > 0]
    cols = np.union1d(exc, W.inh_cols)
    could = np.asarray(W.S[:, exc].sum(axis=1)).ravel() * top
    rows = np.flatnonzero((could > limit) & ~W.is_s)
    rows = rows[rows != j]
    sub = W.S[:, cols].tocsr()
    a = sub[rows]
    if hold_sensory:
        srows = np.flatnonzero((could > limit) & W.is_s)
        if len(srows):
            a = sparse.vstack([a, S_exc[srows][:, cols]], format="csr")
    gain = np.asarray(sub.getrow(j).todense()).ravel()
    res = linprog(-gain, A_ub=a, b_ub=np.full(a.shape[0], limit), bounds=(0.0, top), method="highs")
    if res.status != 0:
        return cols, None, np.nan
    return cols, np.clip(res.x, 0.0, top), -res.fun / K.T


def judge(j, kicks, steps, silenced=None):
    trial = run_trial(W.net, nobody, none_r, steps * 0.1, np.random.default_rng(0), silenced=silenced, record=True, forced=kicks)
    kset = set(kicks)
    own = [(s, i) for s, i in trial.spikes if (s, i) not in kset]
    first = min((s for s, _ in own), default=-1)
    who = sorted(i for s, i in own if s == first)
    return first, who


def of_class(kicks, g):
    by = {}
    for s, i in kicks:
        by.setdefault(i, []).append(s)
    if not all(W.is_s[i] for i in by):
        return False
    if g is None:
        return all(len(v) == 1 for v in by.values())
    return all(min(np.diff(sorted(v)), default=10 ** 9) >= g for v in by.values())


def search(j, cls, tables):
    g = GAPMIN[cls]
    for hold in (False, True):
        for shrink in (1e-9, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2, 5e-2):
            for name, (v, g_, m_, q_) in tables.items():
                top = float(v[-1])
                cols, x, lead = programme(j, top, K.T * (1 - shrink), hold)
                if x is None or not lead > 1.0:
                    continue
                for phase in ("down", "up"):
                    if time.time() - started > budget:
                        return None
                    used = []
                    for a, xa in zip(cols, x):
                        if xa <= 1e-9:
                            continue
                        if a in INH and phase == "up":
                            p = min(int(np.searchsorted(v, xa - 1e-13, side="left")), len(v) - 1)
                        else:
                            p = int(np.searchsorted(v, xa + 1e-13, side="right")) - 1
                        if p >= 0:
                            used.append((int(W.sensory[a]), int(max(g_[p], 1)), int(m_[p]), int(q_[p]), a in INH))
                    if not used:
                        continue
                    at = max(18 + q + (m - 1) * gg for _, gg, m, q, _ in used) + 2
                    kicks = [k for nn, gg, m, q, _ in used for k in kicks_of(nn, gg, m, q, at)]
                    first, who = judge(j, kicks, at + 3)
                    if who == [j]:
                        return dict(output=j, cls=cls, hold_sensory=hold, room=shrink, table=name, shields=phase, lead=float(lead), reading=at, fires_at=first,
                                    trains=[[nn, gg, m, q] for nn, gg, m, q, _ in used], shield_neurons=[nn for nn, _, _, _, s in used if s], kicks=len(kicks))
    return None


def potentials_check(rec):
    """(d) For one kick each: every neuron's potential from the kernel, step by step. A neuron that is not kicked reads
    all the spikes; a kicked one reads what arrives after its own kick (arrivals are 18 steps after the kicks)."""
    j = rec["output"]
    at = rec["reading"]
    kick = {nn: at - 18 - q for nn, gg, m, q in rec["trains"]}
    cols = W.col[np.array(list(kick))]
    kt = np.array([kick[nn] for nn in kick])
    sub = W.S[:, cols].tocsc()
    kicked_step = np.full(n, -10 ** 9)
    kicked_step[np.array(list(kick))] = kt
    first, who = None, None
    for step in range(int(kt.min()) + 19, at + 2):
        y = np.where(step - kt - 18 >= 1, K.H[np.clip(step - kt - 18, 0, K.NQ)], 0.0)
        v = 0.275 * np.asarray(sub @ y).ravel()
        # a kicked neuron: everything arrives after its reset unless the sender's kick was 18 or more steps before its own; here all senders' arrivals count if they arrive after its kick
        late = np.flatnonzero(kicked_step > -10 ** 8)
        for k in late:                                   # few neurons: recompute with only the arrivals after its own kick
            lo, hi = W.S_csr.indptr[k], W.S_csr.indptr[k + 1]
            senders, counts = W.S_csr.indices[lo:hi], W.S_csr.data[lo:hi]
            tot = 0.0
            for a, c in zip(senders, counts):
                nn = int(W.sensory[a])
                if nn in kick and kick[nn] + 18 > kicked_step[k] and step - kick[nn] - 18 >= 1:
                    tot += c * K.H[step - kick[nn] - 18]
            v[k] = 0.275 * tot
        over = np.flatnonzero(v > 7.0)
        if len(over):
            first, who = step, over.tolist()
            break
    return first, who


out = []
print("stimuli searched anew (L2's programme with shields; then the same with every sensory neuron held), each verified")
for cls in ("one spike", "150 a second", "gap of 23 steps"):
    g = GAPMIN[cls]
    tables = {"single": table(0, 0)} if g is None else {"gaps g to g+40": table(g, g + 40), "gap g only": table(g, g)}
    between = sorted(jj for jj, r in first_out.items() if r["lead"][cls] > 1.0 and not design[jj]["lead"][cls] > 1.0)
    extra = [105961] if cls == "gap of 23 steps" else []
    found = []
    for j in between + extra:
        if time.time() - started > budget:
            print("   (time is up)")
            break
        rec = search(j, cls, tables)
        if rec is None:
            print(f"   {cls:16s} output {j:6d} (L2 lead {first_out[j]['lead'][cls]:.5f}, L3 lead {design[j]['lead'][cls]:.5f}): NOT found")
            continue
        kicks = [k for nn, gg, m, q in rec["trains"] for k in kicks_of(nn, gg, m, q, rec["reading"])]
        a = of_class(kicks, g)
        f1, w1 = judge(j, kicks, rec["reading"] + 3)
        f2, w2 = judge(j, kicks, rec["reading"] + 3, silenced=muted)
        extra_txt = ""
        ok = a and w1 == [j] and (f2, w2) == (f1, w1)
        if g is None:
            f3, w3 = potentials_check(rec)
            ok = ok and (f3, w3) == (f1, [j])
            extra_txt = f"; (d) by the kernel alone the first neuron over threshold is {w3} at step {f3}"
        rec["verified"] = bool(ok)
        out.append(rec)
        found.append(j)
        print(f"   {cls:16s} output {j:6d} (L2 lead {first_out[j]['lead'][cls]:.5f}, L3 lead {design[j]['lead'][cls]:.5f}): found (sensory held in the programme: {rec['hold_sensory']}; room {rec['room']:g}; {rec['kicks']} kicks on {len(rec['trains'])} sensory neurons, {len(rec['shield_neurons'])} of them inhibiting);"
              f" (a) kicks of the class: {a}; (b) free run: first at {f1}, {w1}; (c) muted run: first at {f2}, {w2}{extra_txt}; VERIFIED: {ok}")
    print(f"   {cls:16s}: outputs between L2 and L3: {len(between)}{' (and 105961, whose L3 lead is 1.00004)' if extra else ''}; found and verified: {sum(1 for r in out if r['cls'] == cls and r['verified'])} {found}")
(Path(__file__).resolve().parent / "j2_stimuli.json").write_text(json.dumps(out))
print(f"seconds {time.time() - started:.0f}")

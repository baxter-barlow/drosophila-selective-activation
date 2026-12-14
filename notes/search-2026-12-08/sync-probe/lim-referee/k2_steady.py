"""Referee: output 15291 (gaps of 23 steps or more; L2 lead 1.712, no stimulus found with shields that rise).
Here the shields are steady: regular trains that start long before the exciting ones and run through the reading,
timed so that a shield is at the LOWEST point of its ripple at the reading step. Then a shield is never weaker before
the reading than at it, the exciting carriers are never stronger, and every neuron's potential is at most its value at
the reading. Verified as in j2_edge.py: (a) kicks of the class, (b) free run, (c) muted run, (d) the kernel alone.

usage: python -I k2_steady.py [output ...]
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
from scipy.optimize import linprog

import ref_kernel as K
from ref_common import LIMIT
from ref_wiring import Wiring
from tln.spiking import run_trial
from j_edge import passages

W = Wiring()
n = W.n
started = time.time()
INH = set(W.inh_cols.tolist())
first_out = {r["neuron"]: r for r in json.loads((LIMIT / "lim-first-outputs.json").read_text())["results"]}
muted = np.flatnonzero(~W.is_s)
nobody, none_r = np.empty(0, dtype=np.int64), np.empty(0)
EXC_SPIKES, LEAD_IN = 80, 2000          # spikes of an exciting train at most; steps a shield runs before the first exciting kick


def steady(g):
    """The steady activity of a regular train of gap g, by the steps since its last arrival: (lowest value, its phase)."""
    a = np.array([K.HN[phi::g][:4000].sum() for phi in range(g)])
    return float(a.min()), int(a.argmin())


def judge(j, kicks, steps, silenced=None):
    trial = run_trial(W.net, nobody, none_r, steps * 0.1, np.random.default_rng(0), silenced=silenced, record=True, forced=kicks)
    kset = set(kicks)
    own = [(s, i) for s, i in trial.spikes if (s, i) not in kset]
    first = min((s for s, _ in own), default=-1)
    return first, sorted(i for s, i in own if s == first)


def attempt(j, g, room):
    # first-passage values of exciting trains: gaps g to g + 40, at most EXC_SPIKES spikes
    v, g_, m_, q_ = [], [], [], []
    for gg in range(g, g + 41):
        a, b, c = passages(gg, EXC_SPIKES)
        v.append(a); g_.append(np.full(len(a), gg)); m_.append(b); q_.append(c)
    v, g_, m_, q_ = (np.concatenate(x) for x in (v, g_, m_, q_))
    order = np.argsort(v, kind="stable")
    v, g_, m_, q_ = v[order], g_[order], m_[order], q_[order]
    top = float(v[-1])
    low = {gg: steady(gg) for gg in range(g, 4 * g)}                    # a shield's lowest steady value, by its gap
    shield_top = low[g][0]
    row = W.S_csr.getrow(j)
    exc = row.indices[row.data > 0]
    cols = np.union1d(exc, W.inh_cols)
    is_inh = np.array([a in INH for a in cols])
    could = np.asarray(W.S[:, exc].sum(axis=1)).ravel() * top
    rows = np.flatnonzero(could > K.T * (1 - room))                      # every neuron of the brain, the sensory ones too
    rows = rows[rows != j]
    sub = W.S[:, cols].tocsr()
    gain = np.asarray(sub.getrow(j).todense()).ravel()
    bounds = [(0.0, shield_top if s else top) for s in is_inh]
    res = linprog(-gain, A_ub=sub[rows], b_ub=np.full(len(rows), K.T * (1 - room)), bounds=bounds, method="highs")
    if res.status != 0 or not -res.fun / K.T > 1.0:
        return None, -res.fun / K.T if res.status == 0 else np.nan
    x = res.x
    trains, shields = [], []
    for a, xa, s in zip(cols, x, is_inh):
        if xa <= 1e-9:
            continue
        if s:
            gs = max(gg for gg in low if low[gg][0] >= xa - 1e-12)     # the widest gap whose lowest value still gives what is asked
            shields.append((int(W.sensory[a]), gs, low[gs][1], low[gs][0], float(xa)))
        else:
            p = int(np.searchsorted(v, xa + 1e-13, side="right")) - 1
            if p >= 0:
                trains.append((int(W.sensory[a]), int(g_[p]), int(m_[p]), int(q_[p])))
    span = max(18 + q + (m - 1) * gg for _, gg, m, q in trains)
    at = span + LEAD_IN + 2
    kicks = [(at - 18 - q - gg * s, nn) for nn, gg, m, q in trains for s in range(m)]
    for nn, gs, phase, _, _ in shields:
        last = at - 18 - phase                                           # the shield's last arrival is `phase` steps before the reading
        kicks += [(t, nn) for t in range(last, -1, -gs)]
        kicks += [(t, nn) for t in range(last + gs, at + 3, gs)]
    return dict(trains=trains, shields=shields, at=at, kicks=sorted(set(kicks)), lead=-res.fun / K.T), -res.fun / K.T


targets = [int(a) for a in sys.argv[1:]] or [15291]
out = []
for j in targets:
    for cls, g in (("gap of 23 steps", 23), ("150 a second", 66)):
        if not first_out[j]["lead"][cls] > 1.0:
            continue
        found = None
        for room in (1e-6, 1e-3, 5e-3, 2e-2, 5e-2, 1e-1):
            made, lead = attempt(j, g, room)
            if made is None:
                continue
            f1, w1 = judge(j, made["kicks"], made["at"] + 3)
            if w1 == [j]:
                found = (room, made, f1)
                break
        if found is None:
            print(f"output {j}, {cls}: no stimulus found with steady shields (last programme's lead {lead:.4f})")
            continue
        room, made, f1 = found
        by = {}
        for s, i in made["kicks"]:
            by.setdefault(i, []).append(s)
        of_class = all(W.is_s[i] for i in by) and all(min(np.diff(sorted(vv)), default=10 ** 9) >= g for vv in by.values())
        f2, w2 = judge(j, made["kicks"], made["at"] + 3, silenced=muted)
        print(f"output {j}, {cls} (stored L2 lead {first_out[j]['lead'][cls]:.5f}): found with steady shields; programme's lead {made['lead']:.4f} with every other neuron of the brain held at T(1 - {room:g});"
              f" {len(made['kicks'])} kicks on {len(by)} sensory neurons, {len(made['shields'])} shields; (a) kicks of the class: {of_class}; (b) free run: first spike that is not a kick's own at step {f1}, {w1};"
              f" (c) muted run: at step {f2}, {w2}; VERIFIED: {of_class and w1 == [j] and (f2, w2) == (f1, w1)}")
        out.append(dict(output=j, cls=cls, reading=made["at"], fires_at=f1, exciting_trains=made["trains"], shield_trains=[list(sh[:3]) for sh in made["shields"]], kicks=len(made["kicks"]),
                        verified=bool(of_class and w1 == [j] and (f2, w2) == (f1, w1))))
(Path(__file__).resolve().parent / "k2_stimuli.json").write_text(json.dumps(out))
print(f"seconds {time.time() - started:.0f}")

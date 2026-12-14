"""Referee check J: the outputs at the edge, decided on the grid where I can.

  (1) output 105961, gaps of 23 steps or more, L3 lead 1.00004: a grid stimulus with trains of mixed gaps (every gap 23
      steps or more), first-passage values, checked in 60-digit arithmetic and run in run_trial;
  (2) the outputs BETWEEN L2 and L3 (a lead over 1 in L2's programme, none in L3's): the programme's own pattern, with its
      inhibiting sensory neurons (shields), put on the grid and run in run_trial with nothing silenced. A run counts
      only if the target is the first neuron to fire that is not kicked, alone at its step, and every spike of a
      sensory neuron up to then is a kick's own (so the stimulus is of the class by its kicks).

usage: python -I j_edge.py <seconds>
"""
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[4]
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(_REPO / "python"))
import mpmath as mp
import numpy as np
from scipy.optimize import linprog

import ref_kernel as K
from ref_common import LIMIT
from ref_wiring import Wiring
from tln.spiking import run_trial

W = Wiring()
n = W.n
started = time.time()
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 200.0
first_out = {r["neuron"]: r for r in json.loads((LIMIT / "lim-first-outputs.json").read_text())["results"]}
design = {r["neuron"]: r for r in json.loads((LIMIT / "lim-design-outputs.json").read_text())}
GAPMIN = {"one spike": None, "150 a second": 66, "gap of 23 steps": 23}


def passages(g, mmax, qmax=400):
    """First-passage values of M spikes g apart: arrays (value, M, q)."""
    q = np.arange(0, qmax + 1)
    a = np.zeros(qmax + 1)
    before = 0.0
    vals, ms, qs = [], [], []
    for m in range(1, mmax + 1):
        arg = q + (m - 1) * g
        a = a + np.where(arg <= K.NQ, K.HN[np.minimum(arg, K.NQ)], 0.0)
        run = np.maximum.accumulate(a)
        prev = np.concatenate([[before], np.maximum(run[:-1], before)])
        idx = np.flatnonzero((a >= prev) & (q >= 1) & (a > 0))
        vals.append(a[idx]); ms.append(np.full(len(idx), m)); qs.append(q[idx])
        before = max(before, float(a[:g].max()))
    return np.concatenate(vals), np.concatenate(ms), np.concatenate(qs)


def table(gmin, gmax):
    """Every first-passage value of a regular train with a gap from gmin to gmax: sorted (value, gap, M, q)."""
    v, g_, m_, q_ = [], [], [], []
    for g in range(gmin, gmax + 1):
        mmax = 1 if gmin == 0 else int(min(330, np.ceil(38.0 / (0.005 * g))))
        a, b, c = passages(max(g, 1), mmax)
        v.append(a); g_.append(np.full(len(a), g)); m_.append(b); q_.append(c)
    v, g_, m_, q_ = (np.concatenate(x) for x in (v, g_, m_, q_))
    order = np.argsort(v, kind="stable")
    return v[order], g_[order], m_[order], q_[order]


def exact_value(g, m, q):
    """The activity of M spikes g apart, q after the last arrival, in 60-digit arithmetic (in peaks)."""
    return sum(K.HM[q + s * g] for s in range(m) if q + s * g <= K.NQ) / K.PEAK_M


def run_and_judge(j, kicks, steps):
    trial = run_trial(W.net, np.empty(0, dtype=np.int64), np.empty(0), steps * 0.1, np.random.default_rng(0), record=True, forced=kicks)
    kset = set(kicks)
    own = [(s, i) for s, i in trial.spikes if (s, i) not in kset]
    first = min((s for s, _ in own), default=-1)
    who = sorted(i for s, i in own if s == first)
    return first, who


def kicks_of(neuron, g, m, q, at):
    return [(int(at - 18 - q - g * s), int(neuron)) for s in range(int(m))]


# ---------- (1) output 105961
def part1():
    j, cls = 105961, "gap of 23 steps"
    v, g_, m_, q_ = table(23, 140)
    top = float(v[-1])
    row = W.S_csr.getrow(j)
    exc = row.indices[row.data > 0]
    gain = row.data[row.data > 0]
    sub = W.S[:, exc].tocsr()
    could = np.asarray(sub.sum(axis=1)).ravel() * top
    rows = np.flatnonzero(could > K.T * (1 - 1e-7))
    rows = rows[rows != j]
    res = linprog(-gain, A_ub=sub[rows], b_ub=np.full(len(rows), K.T * (1 - 1e-9)), bounds=(0.0, top), method="highs")
    x = np.clip(res.x, 0.0, top)
    pos = np.searchsorted(v, x + 1e-13, side="right") - 1
    y = np.where(pos >= 0, v[np.maximum(pos, 0)], 0.0)
    print(f"(1) output {j}, {cls}: first-passage values of regular trains with gaps 23 to 140: {len(v)}; lead of L3's programme with the grid's top {-res.fun / K.T:.7f};"
          f" rounding every carrier down to a grid value costs the target {float(gain @ (x - y)):.2e} synapses at the peak (the lead leaves {(-res.fun / K.T - 1) * K.T:.2e})")
    # 60-digit check over every neuron of the brain
    exact = [exact_value(int(g_[p]), int(m_[p]), int(q_[p])) if p >= 0 and yy > 0 else mp.mpf(0) for p, yy in zip(pos, y)]
    sums = {}
    for a, e in zip(exc, exact):
        if e == 0:
            continue
        idx, cnt = W.column(int(a))
        for k, c in zip(idx.tolist(), cnt.tolist()):
            sums[k] = sums.get(k, mp.mpf(0)) + int(c) * e
    target = sums[j] / K.T_M
    other = max(val for k, val in sums.items() if k != j) / K.T_M
    print(f"    in 60-digit arithmetic at the reading step: the target at {mp.nstr(target, 12)} T; the highest other neuron of the brain (sensory ones included) at {mp.nstr(other, 12)} T; target over and every other under: {target > 1 and other < 1}")
    used = [(int(W.sensory[a]), int(g_[p]), int(m_[p]), int(q_[p])) for a, p, yy in zip(exc, pos, y) if p >= 0 and yy > 0]
    print(f"    the stimulus: {[(nn, 'gap %d' % g, '%d spikes' % m) for nn, g, m, _ in used]}")
    need = max(18 + q + (m - 1) * g for _, g, m, q in used)
    at = need + 2
    kicks = [k for nn, g, m, q in used for k in kicks_of(nn, g, m, q, at)]
    first, who = run_and_judge(j, kicks, at + 3)
    print(f"    run_trial, nothing silenced, {len(kicks)} kicks, reading at step {at}: the first spike that is not a kick's own is at step {first}, of {who[:5]} ({len(who)} neuron(s)); the target is the first alone: {who == [j]}")


# ---------- (2) between L2 and L3
def l2(j, cls, top, limit):
    row = W.S_csr.getrow(j)
    exc = row.indices[row.data > 0]
    cols = np.union1d(exc, W.inh_cols)
    could = np.asarray(W.S[:, exc].sum(axis=1)).ravel() * top
    rows = np.flatnonzero((could > limit) & ~W.is_s)
    rows = rows[rows != j]
    sub = W.S[:, cols].tocsr()
    gain = np.asarray(sub.getrow(j).todense()).ravel()
    res = linprog(-gain, A_ub=sub[rows], b_ub=np.full(len(rows), limit), bounds=(0.0, top), method="highs")
    return cols, np.clip(res.x, 0.0, top), -res.fun / K.T, gain


def part2():
    print("(2) outputs between L2 and L3: the pattern of L2's programme with its shields, on the grid, run in run_trial with nothing silenced")
    inh = set(W.inh_cols.tolist())
    for cls in ("one spike", "150 a second", "gap of 23 steps"):
        can = sorted(jj for jj, r in first_out.items() if r["lead"][cls] > 1.0 and not design[jj]["lead"][cls] > 1.0)
        g = GAPMIN[cls]
        if g is None:
            v, g_, m_, q_ = table(0, 0)
        else:
            v, g_, m_, q_ = table(g, g + 40)
        top = float(v[-1])
        found = []
        for j in can:
            if time.time() - started > budget:
                print("    (time is up)")
                break
            best = None
            for shrink in (1e-9, 2e-3, 5e-3, 1e-2, 2e-2):            # the room left to the other neurons
                cols, x, lead, gain = l2(j, cls, top, K.T * (1 - shrink))
                if not lead > 1.0:
                    continue
                for phase in ("first passage", "from above"):
                    used = []
                    for a, xa in zip(cols, x):
                        if xa <= 1e-9:
                            continue
                        if a in inh and phase == "from above":
                            p = min(np.searchsorted(v, xa - 1e-13, side="left"), len(v) - 1)     # a shield: the least grid value not under its own
                        else:
                            p = np.searchsorted(v, xa + 1e-13, side="right") - 1
                        if p < 0:
                            continue
                        used.append((int(W.sensory[a]), int(max(g_[p], 1)), int(m_[p]), int(q_[p]), a in inh))
                    if not used:
                        continue
                    need = max(18 + q + (m - 1) * gg for _, gg, m, q, _ in used)
                    at = need + 2
                    kicks = [k for nn, gg, m, q, _ in used for k in kicks_of(nn, gg, m, q, at)]
                    first, who = run_and_judge(j, kicks, at + 3)
                    ok = who == [j]
                    if ok:
                        best = (shrink, phase, len(kicks), sum(1 for u in used if u[4]), first, at, lead)
                        break
                if best:
                    break
            if best:
                found.append(j)
                print(f"    {cls:16s} output {j:6d} (stored L2 lead {first_out[j]['lead'][cls]:.5f}, L3 lead {design[j]['lead'][cls]:.5f}): FIRST ALONE in run_trial; {best[2]} kicks, {best[3]} shield(s), other neurons held at T(1 - {best[0]:g}), shields {best[1]};"
                      f" the target fires at step {best[4]} (reading at {best[5]}); every earlier spike is a kick's own")
            else:
                print(f"    {cls:16s} output {j:6d} (stored L2 lead {first_out[j]['lead'][cls]:.5f}, L3 lead {design[j]['lead'][cls]:.5f}): no stimulus found by this search")
        print(f"    {cls:16s}: between L2 and L3: {len(can)}; a stimulus found here and run: {len(found)} {found}")


if __name__ == "__main__":
    part1()
    part2()
    print(f"seconds {time.time() - started:.0f}")

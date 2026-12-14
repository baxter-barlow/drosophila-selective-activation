"""Referee check E: the other direction, on the stored wiring, with programmes formulated anew.

  part 1  Proposition L2's programme for a sample of outputs with a stored lead over 1 (all that lie between L2 and
          L3, the nearest above 1, and a random sample): my lead against the stored one, and the primal solution
          verified in whole numbers over EVERY neuron that is not sensory (so no certificate can exist).
  part 2  Proposition L3's programme for EVERY output with a stored design lead over 1 in four classes: my lead against
          the stored one; the hypothesis of L3 verified in whole numbers over every neuron of the brain; and a stimulus
          ON THE GRID (whole steps): each carrier given a first-passage value of the grid, then checked that at the
          reading step the target is over T and every other neuron of the brain under T (with first-passage values and
          exciting carriers only, every neuron's potential then rises up to the reading, so this decides the run).
  part 3  some of the grid stimuli run in the project's run_trial.

usage: python -I e_primal.py <part: 1|2|23> [seconds]
"""
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[4]
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(_REPO / "python"))
import numpy as np
from scipy.optimize import linprog

import ref_kernel as K
from ref_common import LIMIT
from ref_wiring import GAP, Wiring, kicks_for, ladder

CLASSES = ["one spike", "150 a second", "gap of 23 steps", "a spike at every step"]
W = Wiring()
n = W.n
started = time.time()
budget = float(sys.argv[2]) if len(sys.argv) > 2 else 400.0
first_out = {r["neuron"]: r for r in json.loads((LIMIT / "lim-first-outputs.json").read_text())["results"]}
design = {r["neuron"]: r for r in json.loads((LIMIT / "lim-design-outputs.json").read_text())}


def exact_sums(cols, y):
    """Whole-number sums: for every neuron k, 2^E * sum_a c_ka y_a, with y the exact dyadic values. Returns (dict, 2^E)."""
    fr = [Fraction(*float(v).as_integer_ratio()) for v in y]
    den = max((f.denominator for f in fr), default=1)
    acc = {}
    for a, f in zip(cols, fr):
        if f == 0:
            continue
        big = int(f * den)
        idx, cnt = W.column(int(a))
        for k, c in zip(idx.tolist(), cnt.tolist()):
            acc[k] = acc.get(k, 0) + int(c) * big
    return acc, den


def l2_programme(j, cls):
    """max c_j . y over the sensory neurons that excite j and ALL inhibiting sensory neurons, 0 <= y <= box,
    with c_k . y <= T for every neuron k that is not sensory and could pass T at all."""
    box = K.BOX[cls]
    row = W.S_csr.getrow(j)
    exc = row.indices[row.data > 0]
    cols = np.union1d(exc, W.inh_cols)
    could = np.asarray(W.S[:, exc].sum(axis=1)).ravel() * box            # carriers that excite j are exciting neurons: all their counts are >= 0
    rows = np.flatnonzero((could > K.T) & ~W.is_s)
    rows = rows[rows != j]
    sub = W.S[:, cols].tocsr()
    gain = np.asarray(sub.getrow(j).todense()).ravel()
    if not len(rows):
        y = np.where(gain > 0, box, 0.0)
        return cols, y, float(gain @ y) / K.T, 0
    res = linprog(-gain, A_ub=sub[rows], b_ub=np.full(len(rows), K.T), bounds=(0.0, box), method="highs")
    if res.status != 0:
        return cols, None, np.nan, len(rows)
    return cols, np.clip(res.x, 0.0, box), float(-res.fun) / K.T, len(rows)


def l3_programme(j, cls, box, limit):
    """max c_j . x over the sensory neurons that excite j, 0 <= x <= box, with c_k . x <= limit for EVERY other neuron
    of the brain that could pass it (the sensory ones included)."""
    row = W.S_csr.getrow(j)
    exc = row.indices[row.data > 0]
    gain = row.data[row.data > 0]
    sub = W.S[:, exc].tocsr()
    could = np.asarray(sub.sum(axis=1)).ravel() * box
    rows = np.flatnonzero(could > limit)
    rows = rows[rows != j]
    if not len(rows):
        return exc, np.full(len(exc), box), float(gain.sum() * box) / K.T
    res = linprog(-gain, A_ub=sub[rows], b_ub=np.full(len(rows), limit), bounds=(0.0, box), method="highs")
    if res.status != 0:
        return exc, None, np.nan
    return exc, np.clip(res.x, 0.0, box), float(-res.fun) / K.T


def part1():
    rng = np.random.default_rng([20261210, 51])
    print("PART 1: the programme of L2, formulated anew; the primal solution checked in whole numbers")
    for cls in CLASSES:
        can = sorted(j for j, r in first_out.items() if r["lead"][cls] > 1.0)
        between = [j for j in can if not design[j]["lead"][cls] > 1.0]
        nearest = sorted(can, key=lambda j: first_out[j]["lead"][cls])[:8]
        pick = list(dict.fromkeys(between[:24] + nearest + [int(x) for x in rng.choice(can, size=min(10, len(can)), replace=False)]))
        worst, proved, tried, uses_shield = 0.0, 0, 0, 0
        notes = []
        for j in pick:
            if time.time() - started > budget:
                break
            cols, y, lead, nrows = l2_programme(j, cls)
            tried += 1
            if y is None:
                notes.append((j, "not solved"))
                continue
            worst = max(worst, abs(lead - first_out[j]["lead"][cls]))
            y = y * (1.0 - 1e-8)                          # the solver's tolerance, given away
            acc, den = exact_sums(cols, y)
            t_lo, t_hi = K.T_LO * den, K.T_HI * den
            over = [k for k, v in acc.items() if (not W.is_s[k]) and k != j and v > t_lo]
            in_box = all(Fraction(*float(v).as_integer_ratio()) <= K.BOX_LO[cls] and v >= 0 for v in y)
            ok = acc.get(j, 0) > t_hi and not over and in_box
            proved += ok
            uses_shield += bool((y[np.isin(cols, W.inh_cols)] > 1e-9).any())
            if not ok:
                notes.append((j, round(lead, 6), "target over T: %s; others over T: %d; in the box: %s" % (acc.get(j, 0) > t_hi, len(over), in_box)))
        print(f"   {cls:22s}: stored lead over 1 for {len(can)} outputs, of them without a lead in L3's programme {len(between)}; tried {tried};"
              f" largest difference between my lead and the stored one {worst:.2e}; primal solution verified in whole numbers (target over T, every other neuron that is not sensory at T or under, in the box): {proved} of {tried};"
              f" solutions that use an inhibiting sensory neuron {uses_shield}; {notes[:4]}")


def grid_stimulus(j, cls, exc, x):
    """Each carrier gets the largest first-passage grid value not above x; then single carriers are raised while every
    other neuron stays under T(1 - 1e-9). Returns (values, picks (M, q), target's sum over T, highest other over T)."""
    vals, ms, qs = ladder(cls)
    pos = np.searchsorted(vals, x + 1e-12, side="right") - 1
    y = np.where(pos >= 0, vals[np.maximum(pos, 0)], 0.0)
    sub = W.S[:, exc]
    totals = np.asarray(sub @ y).ravel()
    limit = K.T * (1 - 1e-9)
    gain = np.asarray(W.S_csr.getrow(j)[:, exc].todense()).ravel()
    raised = 0
    if totals[j] <= K.T * (1 + 1e-9):
        for _ in range(60):
            moved = False
            for a in np.argsort(-gain):
                idx, cnt = W.column(int(exc[a]))
                keep = idx != j
                room = ((limit - totals[idx[keep]]) / cnt[keep]).min() if keep.any() else np.inf
                p = np.searchsorted(vals, y[a] + room, side="right") - 1
                if p >= 0 and vals[p] > y[a] + 1e-15:
                    totals[idx] += cnt * (vals[p] - y[a])
                    y[a], pos[a] = vals[p], p
                    moved, raised = True, raised + 1
            if not moved or totals[j] > K.T * (1 + 1e-9):
                break
    totals = np.asarray(sub @ y).ravel()                  # anew, not by increments
    target = totals[j] / K.T
    totals[j] = -np.inf
    picks = [(int(ms[p]), int(qs[p])) if p >= 0 and v > 0 else (0, 0) for p, v in zip(pos, y)]
    return y, picks, float(target), float(totals.max() / K.T), raised


def part2(run_some):
    print("PART 2: the programme of L3 for every output with a stored design lead over 1; the hypothesis in whole numbers; a stimulus on the grid")
    to_run = []
    for cls in CLASSES:
        tops = float(ladder(cls)[0][-1])
        targets = sorted(j for j, r in design.items() if r["lead"][cls] > 1.0)
        worst, hyp, on_grid, tried = 0.0, 0, 0, 0
        fails, margins, raised_needed = [], [], 0
        for j in targets:
            if time.time() - started > budget:
                break
            tried += 1
            exc, x, lead = l3_programme(j, cls, K.BOX[cls], K.T)
            if x is None:
                fails.append((j, "not solved"))
                continue
            worst = max(worst, abs(lead - design[j]["lead"][cls]))
            # the hypothesis of L3 in whole numbers: x a little smaller, strict inequalities over every neuron of the brain
            xs = x * (1.0 - 1e-8)
            acc, den = exact_sums(exc, xs)
            t_lo, t_hi = K.T_LO * den, K.T_HI * den
            ok = acc.get(j, 0) > t_hi and all(v < t_lo for k, v in acc.items() if k != j) and all(Fraction(*float(v).as_integer_ratio()) <= K.BOX_LO[cls] for v in xs)
            hyp += ok
            # on the grid
            exc2, x2, lead2 = l3_programme(j, cls, tops, K.T * (1 - 1e-7))
            y, picks, target, other, raised = grid_stimulus(j, cls, exc2, x2)
            good = target > 1.0 + 1e-9 and other < 1.0 - 1e-9
            on_grid += good
            raised_needed += good and raised > 0
            if good:
                margins.append((lead, target, other))
                spikes = sum(m for m, _ in picks)
                to_run.append((lead, cls, j, exc2, picks, spikes))
            else:
                fails.append((j, round(lead, 5), "on the grid the target reaches %.5f T, the highest other %.5f T" % (target, other)))
        low = sorted(margins)[:3]
        print(f"   {cls:22s}: outputs with a stored design lead over 1: {len(targets)}; tried {tried}; largest difference between my lead and the stored one {worst:.2e};"
              f" hypothesis of L3 verified in whole numbers over every neuron: {hyp};"
              f" a stimulus on the grid found and checked (target over T, every other neuron under T at the reading, every carrier's activity never higher before): {on_grid}, of these only after raising single carriers {raised_needed};"
              f" NOT found on the grid: {len(fails)} {fails[:6]}")
        print(f"      the three least leads with a grid stimulus (lead, target at the reading / T, highest other / T): {[(round(a, 5), round(b, 5), round(c, 5)) for a, b, c in low]}")
    if run_some:
        from tln.spiking import run_trial
        print("PART 3: grid stimuli of part 2 run in the project's run_trial (nothing silenced), the least leads of each class with at most 60,000 kicks")
        muted = None
        tally = {}
        rng = np.random.default_rng([20261210, 71])
        for cls in CLASSES:
            mine = sorted([t for t in to_run if t[1] == cls and t[5] <= 60000], key=lambda t: t[0])
            if run_some == "sample":                       # every stimulus of the class of one spike each; 20 by lot of each other class
                if cls != "one spike":
                    mine = [mine[i] for i in sorted(rng.choice(len(mine), size=min(20, len(mine)), replace=False))]
            elif run_some == "all":                        # every stimulus of the two train classes of the note's summary
                if cls not in ("150 a second", "gap of 23 steps"):
                    continue
            else:
                mine = mine[:3]
            for lead, _, j, exc, picks, spikes in mine:
                if time.time() - started > budget:
                    break
                g = GAP[cls] or 1
                need = max(18 + q + (m - 1) * g for m, q in picks if m)
                at = need + 2
                kicks = kicks_for(W.sensory[exc], picks, cls, at)
                kicks = [k for k in kicks]
                trial = run_trial(W.net, np.empty(0, dtype=np.int64), np.empty(0), (at + 3) * 0.1, np.random.default_rng(0), record=True, forced=kicks)
                kset = set(kicks)
                own = [(s, i) for s, i in trial.spikes if (s, i) not in kset]
                first = min((s for s, _ in own), default=-1)
                who = sorted(i for s, i in own if s == first)
                t_ = tally.setdefault(cls, [0, 0])
                t_[0] += 1; t_[1] += who == [j]
                if run_some not in ("sample", "all") or who != [j]:
                    print(f"      {cls:22s} output {j:6d} lead {lead:.5f}: {len(kicks)} kicks on {sum(1 for m, _ in picks if m)} sensory neurons, reading at step {at};"
                          f" spikes that are not a kick's own: first at step {first}, neurons {who[:4]} ({len(who)}); the target is the first alone: {who == [j]}")
        print(f"      run in run_trial, the target the first alone: {({c: '%d of %d' % (b, a) for c, (a, b) in tally.items()})}")
    print(f"seconds {time.time() - started:.0f}")


if __name__ == "__main__":
    part = sys.argv[1]
    if "1" in part:
        part1()
    if "2" in part:
        part2("all" if "5" in part else "sample" if "4" in part else ("3" in part))

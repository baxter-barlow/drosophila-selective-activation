"""Pattern and level, as one procedure: a stimulus under which a chosen output is the only output that fires.

The procedure, for a target output T (nothing here looks at any run of T made elsewhere):

  0. START. From the survey of whole calm channels at a ladder of regular rates (`levels.py`, `levels.npz`): the
     channel and rate at which T fires three times or more in the window with the fewest other outputs firing.
     If T is the only output there, the design is that channel at the middle of its widest window of rates.
  1. CARRIERS. Run the start. Trace back from T along connections that give 0.08 or more of a neuron's exciting
     drive, to the first-order carriers: neurons that the senses hold on mostly by themselves.
  2. PATTERN. A linear programme at the first synapse, where direct drive is linear in the sensory rates: relative
     rates in [0, 1] for the calm sensory neurons that give each chosen carrier a multiple (1, 1.5, 2.5) of the
     direct drive it had at the start, with the least direct drive onto every other neuron the senses can lift
     (two forms: least largest, least total). Carriers chosen: all, the strongest, the strongest two. One more
     pattern without a programme: the start channel's own neurons that give T's carriers more than they give the
     carriers of the other outputs of the start.
  3. LEVEL. Each pattern is run in the whole brain, from rest, at a ladder of 13 common strengths from full down.
     A level counts when T fires three times or more in the window and NO OTHER OUTPUT fires at all in the run.
  4. CHOICE. The pattern with the most levels that count; its design level is the middle of its widest run of
     levels in a row. No such level: no design.

A design is a list of sensory neurons with a regular rate each (150 a second or less). It is written to a file,
and `verify.py` runs it again in ways the procedure never ran.

usage:  python -I design.py PART [HOW_MANY]     PART: development | testA | testB     (PROCESSES in the environment)
"""
import json
import os
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import lit  # noqa: E402
from carve import labels, name  # noqa: E402
from carve3 import read_run, world  # noqa: E402
from lit import ABOUT, CHANNELS, OUTPUTS, PER, ROOT  # noqa: E402
from steer import direct_of, first_order, trace  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
FULL = 0.15
LEVELS = [1.0, 0.9, 0.8, 0.7, 0.62, 0.55, 0.48, 0.42, 0.36, 0.31, 0.27, 0.23, 0.2]
BOOSTS = (1.0, 1.5, 2.5)
DATA = ROOT / "data" / "fly-runs" / "method-2026-12-09"


def parts():
    """The cell types of the outputs in three parts: the design line's development half, and its test half cut in two
    by lot (A is used first; B is kept)."""
    c = labels()
    names = sorted(set(str(c["kind"][o]) for o in OUTPUTS))
    order = np.random.default_rng([20261209, 31]).permutation(len(names))
    half = len(names) // 2
    test = sorted(names[i] for i in order[half:])
    cut = np.random.default_rng([20261209, 51]).permutation(len(test))
    return dict(development=set(names[i] for i in order[:half]), testA=set(test[i] for i in cut[: len(test) // 2]),
                testB=set(test[i] for i in cut[len(test) // 2:]))


def pattern(want, form):
    g = first_order()
    F1, WF = g["F1"], g["WF"]
    if "WFpos" not in g:
        g["WFpos"] = WF.maximum(0).tocsr()
    nI, nF = WF.shape[1], len(F1)
    is_on = np.zeros(nF, dtype=bool)
    need = np.zeros(nF)
    for f, d in want.items():
        if g["place_F"][f] >= 0:
            is_on[g["place_F"][f]] = True
            need[g["place_F"][f]] = d
    if not is_on.any():
        return None
    off = ~is_on
    n_off, n_on = int(off.sum()), int(is_on.sum())
    A_on, b_on = -(WF[is_on] * FULL), -need[is_on]
    if form == "largest":
        A = sparse.vstack([sparse.hstack([A_on, sparse.csr_matrix((n_on, 1))]),
                           sparse.hstack([g["WFpos"][off] * FULL, -np.ones((n_off, 1))])]).tocsr()
        b = np.concatenate([b_on, np.zeros(n_off)])
        cost = np.concatenate([np.full(nI, 1e-4), [1.0]])
        bounds = [(0.0, 1.0)] * nI + [(0.0, None)]
    else:
        A, b = sparse.csr_matrix(A_on), b_on
        cost = 1e-4 + np.asarray(g["WFpos"][off].sum(axis=0)).ravel() * FULL
        bounds = [(0.0, 1.0)] * nI
    found = linprog(cost, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if found.status != 0:
        return None
    return np.clip(found.x[:nI], 0.0, 1.0)


def widest(levels_alone):
    """The widest run of levels in a row (by their place on the ladder), and its middle level."""
    if not levels_alone:
        return [], None
    places = sorted(LEVELS.index(v) for v in levels_alone)
    runs, cur = [], [places[0]]
    for q in places[1:]:
        if q == cur[-1] + 1:
            cur.append(q)
        else:
            runs.append(cur)
            cur = [q]
    runs.append(cur)
    best = max(runs, key=len)
    return [LEVELS[q] for q in best], LEVELS[best[len(best) // 2]]


def one(job):
    T, ch, hz, alone_rates = job
    s, g = lit.setup(), first_order()
    place = np.full(s["n"], -1, dtype=np.int64)
    place[g["I"]] = np.arange(len(g["I"]))
    out = dict(target=int(T), name=name(T), channel=ABOUT["channels"][ch]["name"], start_rate=float(hz), reach=float(g["most"][T]))
    outs = s["is_output"].copy()
    outs[T] = False

    def left_of(v):
        return [int(o) for o in np.flatnonzero(outs & (v["whole"] > 0))]

    def finish(p, level, about):
        r = level * FULL * p
        used = np.flatnonzero(r * 1000.0 >= 8.0)
        v = read_run(r)
        out.update(design=dict(neurons=[int(i) for i in g["I"][used]], hz=[float(1000.0 * r[i]) for i in used], level=float(level), **about),
                   on=int(len(v["lit"])), spikes=int(v["count"][T]), direct=float(direct_of(v)[T]), drive=float(v["drive"][T]),
                   ok=bool(v["count"][T] >= 3 and not left_of(v)))
        return out
    if alone_rates:                                              # a whole channel does it: the middle of its widest window
        p = np.zeros(len(g["I"]))
        p[place[CHANNELS[ch]]] = 1.0
        rate = alone_rates[len(alone_rates) // 2]
        return finish(p, rate / 150.0, dict(kind="channel", window=[float(alone_rates[0]), float(alone_rates[-1])], width=len(alone_rates)))
    r0 = np.zeros(len(g["I"]))
    r0[place[CHANNELS[ch]]] = hz / 1000.0
    x = read_run(r0)
    out["start_others"] = len(left_of(x))
    if x["count"][T] < 3:
        out["note"] = "not on at the start"
        return out
    d = direct_of(x)
    held = lambda f: d[f] >= 0.3 and d[f] >= 0.5 * x["drive"][f]      # noqa: E731
    back = [f for f in trace(x, T) if held(f)]
    if held(T):
        back.append(T)
    if not back:
        out["note"] = "no first-order carrier found"
        return out
    row = s["W"].getrow(T)
    give = dict(zip(row.indices.tolist(), (PER * row.data * x["rate"][row.indices]).tolist()))
    back = sorted(set(back), key=lambda f: -give.get(f, 0.0) - 1e-3 * d[f])
    out["carriers"] = [name(f) for f in back[:6]]
    choices = {"all": back}
    if len(back) > 1:
        choices["one"] = back[:1]
    if len(back) > 2:
        choices["two"] = back[:2]
    theirs = set()
    for b in left_of(x)[:12]:
        theirs |= {f for f in (trace(x, b) | {b}) if held(f)}
    theirs -= set(back)
    WFp = g["WF"].maximum(0)
    rows_of = lambda fs: [int(g["place_F"][f]) for f in fs if g["place_F"][f] >= 0]      # noqa: E731
    ours_g = np.asarray(WFp[rows_of(back)].sum(axis=0)).ravel()
    theirs_g = np.asarray(WFp[rows_of(theirs)].sum(axis=0)).ravel() if theirs else np.zeros(len(r0))
    favour = ((ours_g > theirs_g) & (r0 > 0)).astype(float)
    plans = [("all", "favour", 1.0, favour)] if favour.any() else []
    for label in choices:
        for form in ("largest", "total"):
            for boost in BOOSTS:
                plans.append((label, form, boost, None))
    best, least = None, 10**6
    for label, form, boost, given in plans:
        p = given if given is not None else pattern({f: boost * float(d[f]) for f in choices[label]}, form)
        if p is None:
            continue
        alone_at = []
        for lam in LEVELS:
            v = read_run(lam * FULL * p)
            if v["count"][T] < 3:
                if lam < 0.9:
                    break
                continue
            left = left_of(v)
            least = min(least, len(left))
            if not left:
                alone_at.append(lam)
        run_, level = widest(alone_at)
        if run_ and (best is None or len(run_) > best[0]):
            best = (len(run_), p, level, dict(kind="pattern", carriers=label, form=form, boost=boost, window=[run_[-1], run_[0]], width=len(run_)))
    out["least_others"] = int(least) if least < 10**6 else None
    if best is None:
        out["note"] = "no level at which the target is the only output"
        return out
    return finish(best[1], best[2], best[3])


def jobs_of(part):
    c = labels()
    z = np.load(DATA / "levels.npz", allow_pickle=False)
    calm, rates, fired, late, on = z["calm"], z["rates"], z["fired"], z["late"], z["on"]
    kind = np.array([str(c["kind"][o]) for o in OUTPUTS])
    mine = np.isin(kind, sorted(parts()[part]))
    n_fire = (fired > 0).sum(axis=2)
    jobs, never = [], 0
    for p in np.flatnonzero(mine):
        ok = (late[:, :, p] >= 3) & (on >= 0) & (on <= 1500)
        if not ok.any():
            never += 1
            continue
        others = np.where(ok, n_fire - 1, 10**6)
        a, k = np.unravel_index(np.argmin(others + 1e-3 * np.arange(len(rates))[None, :]), others.shape)
        alone_rates = []
        if others[a, k] == 0:                                    # the channel with the widest window of rates
            widths = [(int(((others[b] == 0)).sum()), b) for b in range(len(calm))]
            a = max(widths)[1]
            alone_rates = [float(rates[q]) for q in np.flatnonzero(others[a] == 0)]
            k = int(np.flatnonzero(others[a] == 0)[0])
        jobs.append((int(others[a, k]), int(OUTPUTS[p]), int(calm[a]), float(rates[k]), alone_rates))
    jobs.sort(key=lambda j: j[:2])
    return [(T, ch, hz, ar) for _, T, ch, hz, ar in jobs], int(mine.sum()), never


def main():
    part = sys.argv[1]
    many = int(sys.argv[2]) if len(sys.argv) > 2 else 10**6
    processes = int(os.environ.get("PROCESSES", "1"))
    target = HERE / f"designs-{part}.json"
    if target.exists() and part != "development":
        raise SystemExit(f"{target} exists already: a test part is designed once")
    jobs, total, never = jobs_of(part)
    jobs = jobs[:many]
    print(f"started {time.strftime('%H:%M:%S')}: part {part}: {total} outputs, {never} fire in no whole-channel run; {len(jobs)} taken; "
          f"{processes} processes", flush=True)
    if processes > 1:
        with Pool(processes) as pool:
            results = pool.map(one, jobs, chunksize=1)
    else:
        results = [one(j) for j in jobs]
    target.write_text(json.dumps(dict(part=part, outputs=total, never=never, results=results)))
    made = [o for o in results if o.get("design")]
    good = [o for o in made if o["ok"]]
    deep = [o for o in good if o["direct"] <= 1.0]
    far = [o for o in good if o["reach"] < 1.0]
    print(f"designs {len(made)} of {len(results)} tried ({total} outputs in the part); the design's own last run has the target alone among "
          f"the outputs in {len(good)}; of these the senses do not lift the target in {len(deep)}, and could not at any rate in {len(far)}", flush=True)
    print(f"   by a whole channel {sum(1 for o in good if o['design']['kind'] == 'channel')}, by a pattern "
          f"{sum(1 for o in good if o['design']['kind'] == 'pattern')}; width of the window in levels, quartiles "
          f"{np.percentile([o['design']['width'] for o in good], [25, 50, 75]).tolist() if good else []}; neurons on, quartiles "
          f"{np.percentile([o['on'] for o in good], [25, 50, 75]).tolist() if good else []}; sensory neurons used, quartiles "
          f"{np.percentile([len(o['design']['neurons']) for o in good], [25, 50, 75]).tolist() if good else []}", flush=True)
    no = [o.get("least_others") for o in results if not o.get("design") and o.get("least_others") is not None]
    print(f"   no design: {len(results) - len(made)}; fewest other outputs reached there, quartiles "
          f"{np.percentile(no, [25, 50, 75]).tolist() if no else []}", flush=True)
    print(f"done {time.strftime('%H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()

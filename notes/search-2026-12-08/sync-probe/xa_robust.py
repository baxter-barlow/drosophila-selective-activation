"""Do volleys of interneurons hold when the brain is not the exact one they were made for? (theory note, section 4i;
marks RB1 onward, marks-xa2.md). One procedure for a part of the output cell types, frozen with the marks.

marks-xa1.md showed that a volley of an output's own partners, made at 162 synapses on the output against 161 on every
other neuron, runs exactly. Such a volley has no room: a spike that comes a moment late leaves the output short. Here,
for every output X of the part, with its exciting partners that are not outputs and lie at most two synapses from the
senses as the actuators (nearly all of its partners, see marks-xa1.md), a volley in whole neurons is made at three
levels:

    exact      162 or more on X, 161 or fewer on every other neuron (the volley of marks-xa1.md)
    margin5    170 or more, 153 or fewer   (a twentieth of a threshold of room each way)
    margin10   178 or more, 145 or fewer   (a tenth)

and each volley is run in the whole brain from rest, X's own sending silenced, in these arms:

    plain      the chosen neurons spike once, together
    jitter05   every chosen neuron's spike moved by a normal draw of its own, 0.5 ms; three draws
    jitter10   the same with 1 ms; three draws
    delays     a delay of its own for every connection of the brain, 0.3 to 3.3 ms (tu_delays.py, as in marks-11.md)

"Holds" in an arm: X spikes, no neuron spikes that was not made to, and no chosen neuron spikes twice.

The second simulator: `brian` puts volleys drawn by lot one after another into one run of the whole brain in Brian2
(tb_brian.brian, the published equations) and into the project's simulator, nothing silenced, and compares every spike.

usage: python -I xa_robust.py run <part: development | testA> [processes]   -> contrast/xa-robust-<part>.json (once)
       python -I xa_robust.py read <part>
       python -I xa_robust.py brian <part> <how many volleys of each of exact and margin10>   -> contrast/xa-robust-brian-<part>.npz (once)
"""
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[3]
import json
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

ROOT = pathlib.Path(str(_REPO))
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "notes" / "method-2026-12-09"))
import xa_actuators as xa  # noqa: E402
import xa_test as first  # noqa: E402
import tu_delays as tu  # noqa: E402

lit = xa.lit
OUT = xa.OUT
LEVELS = (("exact", 162.0, 161.0), ("margin5", 170.0, 153.0), ("margin10", 178.0, 145.0))
STEPS, AT = 2000, 300
KEEP, LIMIT = first.KEEP, first.LIMIT
DRAWS, SPREADS = 3, (0.5, 1.0)
DEEP = 2
SEED, LOT, WINDOW = 457, 461, 1500
SHARED = {}


def volley(X, cols, over, under):
    """(the relaxed programme has a solution, the chosen actuators or None), at the levels over and under."""
    g = xa.setting()
    full = g["Wc"][:, cols].tocsr()
    gfull = np.asarray(full[int(X)].todense()).ravel()
    heavy = np.flatnonzero(np.asarray(full.maximum(0).sum(axis=1)).ravel() > under)
    heavy = heavy[heavy != X]
    relaxed = linprog(np.ones(len(cols)), A_ub=sparse.vstack([full[heavy], sparse.csr_matrix(-gfull[None, :])], format="csr"),
                      b_ub=np.concatenate([np.full(len(heavy), under), [-over]]), bounds=(0.0, 1.0), method="highs")
    if relaxed.status != 0:
        return False, None
    keep = np.union1d(np.flatnonzero(relaxed.x > 1e-6), np.argsort(-gfull)[:KEEP])
    kept = cols[keep]
    sub = g["Wc"][:, kept].tocsr()
    gx = np.asarray(sub[int(X)].todense()).ravel()
    binding = np.flatnonzero(np.asarray(sub.maximum(0).sum(axis=1)).ravel() > under)
    binding = binding[binding != X]
    rows = sparse.vstack([sub[binding], sparse.csr_matrix(gx[None, :])], format="csr")
    res = milp(np.ones(len(kept)), constraints=LinearConstraint(rows, np.concatenate([np.full(len(binding), -np.inf), [over]]),
                                                                np.concatenate([np.full(len(binding), under), [np.inf]])),
               integrality=np.ones(len(kept)), bounds=Bounds(0, 1), options=dict(time_limit=LIMIT))
    if res.status != 0 or res.x is None:
        return True, None
    return True, kept[np.round(res.x) > 0.5]


def holds(spikes, X, picked, n):
    counts = np.bincount(np.asarray(spikes, dtype=np.int64).reshape(-1, 2)[:, 1], minlength=n)
    made = np.zeros(n, dtype=bool)
    made[picked] = True
    others = int(((counts > 0) & ~made).sum()) - int(counts[X] > 0)
    return bool(counts[X] >= 1 and others == 0 and int((counts[picked] > 1).sum()) == 0), int(counts[X]), others


def one(X):
    from tln.compiled import run_trial_quick
    g = xa.setting()
    s = lit.setup()
    depth = xa.depths()
    if "delays" not in SHARED:
        SHARED["delays"] = tu.draw_delays(s["net"], 1.5, 0)
    X = int(X)
    row = g["W"].getrow(X)
    exciting = row.indices[row.data > 0]
    cols = exciting[~g["is_output"][exciting] & (depth[exciting] <= DEEP)]
    nobody, muted = np.empty(0, dtype=np.int64), np.array([X], dtype=np.int64)
    out = dict(output=X, levels={})
    for place, (name, over, under) in enumerate(LEVELS):
        rec = dict(relaxed=False, found=False)
        if len(cols):
            rec["relaxed"], picked = volley(X, cols, over, under)
            if picked is not None:
                total = np.asarray(g["Wc"][:, picked].sum(axis=1)).ravel()
                on_target = float(total[X])
                total[X] = -np.inf
                rec.update(found=True, picked=[int(i) for i in picked], on_target=on_target, most_elsewhere=float(total.max()))

                def run(kicks):
                    trial = run_trial_quick(s["net"], nobody, np.empty(0), STEPS * lit.STEP, np.random.default_rng(0), muted, True, kicks)
                    return holds(trial.spikes, X, picked, g["n"])
                rec["plain"] = run([(AT, int(i)) for i in picked])
                for spread in SPREADS:
                    arm = []
                    for draw in range(DRAWS):
                        rng = np.random.default_rng([20261210, SEED, X, place, int(spread * 10), draw])
                        moved = np.rint(rng.normal(0.0, spread / lit.STEP, size=len(picked))).astype(np.int64)
                        arm.append(run([(int(AT + m), int(i)) for m, i in zip(moved, picked)]))
                    rec[f"jitter{int(spread * 10):02d}"] = arm
                _, spikes = tu.run_delays(s["net"], nobody, np.empty(0), STEPS * lit.STEP, np.random.default_rng(0), SHARED["delays"],
                                          silenced=muted, record=True, forced=[(AT, int(i)) for i in picked])
                rec["delays"] = holds(spikes, X, picked, g["n"])
        out["levels"][name] = rec
    return out


def read(part):
    results = json.loads((OUT / f"xa-robust-{part}.json").read_text())
    n = len(results)
    lines = [f"{part}: {n} outputs; actuators: the output's exciting partners at most {DEEP} synapses from the senses, outputs left out"]
    base_count = None
    for name, over, under in LEVELS:
        level = [r["levels"][name] for r in results]
        found = [x for x in level if x["found"]]
        if base_count is None:
            base_count = len(found)
        plain = sum(1 for x in found if x["plain"][0])
        made = [len(x["picked"]) for x in found]
        line = (f"   {name} ({over:g} against {under:g}): the relaxed programme has a solution for {sum(x['relaxed'] for x in level)}; a volley in whole neurons for {len(found)} "
                f"({len(found) / n:.3f} of the outputs; {len(found) / max(base_count, 1):.3f} of the exact level's); plain run holds {plain}; neurons made to spike, quartiles "
                f"{np.quantile(made, [0.25, 0.5, 0.75]).tolist() if made else []}")
        lines.append(line)
        for arm in ("jitter05", "jitter10"):
            every = sum(1 for x in found if all(h[0] for h in x[arm]))
            some = sum(1 for x in found if any(h[0] for h in x[arm]))
            runs = sum(1 for x in found for h in x[arm] if h[0])
            silent = sum(1 for x in found for h in x[arm] if not h[0] and h[1] == 0)
            lines.append(f"      {arm}: holds in all {DRAWS} draws for {every} of {len(found)} ({every / max(len(found), 1):.3f}); in some draw {some}; of {DRAWS * len(found)} runs {runs} hold, "
                         f"and in {silent} of the others the output is silent")
        d = sum(1 for x in found if x["delays"][0])
        lines.append(f"      delays: holds for {d} of {len(found)} ({d / max(len(found), 1):.3f}); the output silent in {sum(1 for x in found if x['delays'][1] == 0)}, "
                     f"other neurons spike in {sum(1 for x in found if x['delays'][2] > 0)}")
        every_arm = sum(1 for x in found if x["plain"][0] and x["delays"][0] and all(h[0] for arm in ("jitter05", "jitter10") for h in x[arm]))
        lines.append(f"      holds in every arm (plain, all draws of both jitters, delays): {every_arm} of {len(found)}; that is {every_arm / n:.3f} of the {n} outputs")
    return lines


def brian(part, many):
    from tb_brian import brian as brian_run
    from tln.spiking import run_trial
    target = OUT / f"xa-robust-brian-{part}.npz"
    if target.exists():
        raise SystemExit(f"{target} exists already: run once")
    results = json.loads((OUT / f"xa-robust-{part}.json").read_text())
    windows = []
    for place, name in ((0, "exact"), (2, "margin10")):
        have = [r for r in results if r["levels"][name]["found"]]
        lot = np.random.default_rng([20261210, LOT, place]).permutation(len(have))[:many]
        for i in sorted(lot):
            windows.append((name, have[i]["output"], have[i]["levels"][name]["picked"]))
    kicks = sorted((k * WINDOW + AT, int(i)) for k, (_, _, picked) in enumerate(windows) for i in picked)
    steps = len(windows) * WINDOW
    s = lit.setup()
    began = time.time()
    trial = run_trial(s["net"], np.empty(0, dtype=np.int64), np.empty(0), steps * 0.1, np.random.default_rng(0), None, True, kicks)
    mine = np.array(sorted((int(a), int(b)) for a, b in trial.spikes), dtype=np.int64).reshape(-1, 2)
    took = time.time() - began
    began = time.time()
    at, who = brian_run(s["net"], [(a - 1, b) for a, b in kicks], steps)
    theirs = np.array(sorted(zip(at.tolist(), who.tolist())), dtype=np.int64).reshape(-1, 2)
    np.savez_compressed(target, project=mine, brian=theirs, kicks=np.array(kicks, dtype=np.int64))
    same = mine.shape == theirs.shape and bool((mine == theirs).all())
    fired = 0
    for k, (_, X, picked) in enumerate(windows):
        inside = theirs[(theirs[:, 0] >= k * WINDOW) & (theirs[:, 0] < (k + 1) * WINDOW)]
        fired += int((inside[:, 1] == X).any())
    print(f"{part}: {len(windows)} volleys ({many} of each of exact and margin10, by lot) one after another, {len(kicks)} forced spikes in {steps} steps, nothing silenced; "
          f"the project's simulator {took:.0f} s, {len(mine)} spikes; Brian2 {time.time() - began:.0f} s, {len(theirs)} spikes; every spike of every neuron at the same step in both: "
          f"{'yes' if same else 'NO'}; the output spikes in its window in Brian2 for {fired} of {len(windows)}", flush=True)


def main():
    what, part = sys.argv[1], sys.argv[2]
    if what == "brian":
        brian(part, int(sys.argv[3]))
        return
    if what == "run":
        target = OUT / f"xa-robust-{part}.json"
        if target.exists():
            raise SystemExit(f"{target} exists already: a part is run once")
        xa.setting()
        xa.depths()
        outputs = first.outputs_of(part)
        if len(sys.argv) > 4:
            outputs = outputs[:int(sys.argv[4])]
        began = time.time()
        with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 3) as pool:
            results = pool.map(one, outputs, chunksize=2)
        OUT.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(results))
        print(f"{part}: {len(outputs)} outputs, {time.time() - began:.0f} s", flush=True)
    print("\n".join(read(part)))


if __name__ == "__main__":
    main()

"""Controls B and C: the limits of sensory stimulation for an altered wiring.

Only the block of connections from the 5,791 sensory neurons onto the other neurons enters the limits. The linear
program is the project's own (`lim_cert.programme`), put to the altered block; no certificates are made, so the
counts are those of a floating-point solver. A lead within 1e-7 of one is counted apart.

    baseline            the published block; must give 79, 194, 273 and 370 and the stored leads
    null <kind> <draws> randomized blocks (control B)
                        degree   the sources of the connections permuted among all connections of the same sign
                        type     the same, within sensory neurons of one cell type, side and sign
    size                thresholds T (s / s_ref)^alpha for two measures of size (control C; needs sizes.npz)

usage: python -I census.py baseline | null <degree|type> <draws> [processes] | size [processes]
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import sparse

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common  # noqa: E402

SEED = 20261211
G: dict = {}


def base() -> dict:
    """The published block and the 747 targets, built once (before any pool is made)."""
    if not G:
        import lim_cert as L

        L.kernel()
        st = L.setting("first")
        s = L.wiring()
        touched = st["rows"][np.asarray(st["m"].maximum(0).sum(axis=1)).ravel() > 0]
        targets = touched[s["is_out"][touched]]
        coo = st["m"].tocoo()
        G.update(st=st, targets=targets, row=coo.row.astype(np.int64), col=coo.col.astype(np.int64), data=coo.data.copy(),
                 shape=st["m"].shape, count=s["net"].count, T=L.kernel()["T"])
    return G


def shuffled(kind: str, draw: int) -> tuple[sparse.csr_matrix, int, int]:
    """One randomized block: (matrix, duplicates met on the way, duplicates left and merged)."""
    g = base()
    rng = np.random.default_rng([SEED, {"degree": 1, "type": 2}[kind], draw])
    row, col, data = g["row"], g["col"], g["data"]
    n, ncols = len(col), g["shape"][1]
    group = (data < 0).astype(np.int64)
    if kind == "type":
        group = group + 2 * g["source_group"][col]
    by_group = np.argsort(group, kind="stable")
    mixed = np.lexsort((rng.random(n), group))
    new = np.empty(n, dtype=np.int64)
    new[by_group] = col[mixed]
    members: dict[int, np.ndarray] = {}
    met = 0
    for attempt in range(400):
        code = row * ncols + new
        order = np.argsort(code, kind="stable")
        twin = np.zeros(n, dtype=bool)
        twin[order[1:]] = code[order[1:]] == code[order[:-1]]
        bad = np.flatnonzero(twin)
        if attempt == 0:
            met = len(bad)
        if not len(bad):
            break
        if not members:
            starts = np.flatnonzero(np.diff(group[by_group], prepend=-1))
            for a, b in zip(starts, np.append(starts[1:], n)):
                members[int(group[by_group[a]])] = by_group[a:b]
        present = set(code.tolist())
        for e in bad.tolist():
            pool = members[int(group[e])]
            for f in pool[rng.integers(0, len(pool), size=40)].tolist():
                if new[f] == new[e] or f == e:
                    continue
                one, two = int(row[e]) * ncols + int(new[f]), int(row[f]) * ncols + int(new[e])
                if one in present or two in present:
                    continue
                new[e], new[f] = new[f], new[e]
                present.add(one)
                present.add(two)
                break
    code = row * ncols + new
    left = n - len(np.unique(code))
    matrix = sparse.coo_matrix((data, (row, new)), shape=g["shape"]).tocsr()      # duplicates, if any are left, are summed
    return matrix, met, left


def one_draw(job: tuple[str, int]) -> dict:
    kind, draw = job
    g = base()
    began = time.time()
    matrix, met, left = shuffled(kind, draw)
    values = common.leads(common.limits_setting(matrix, g["st"]["rows"], g["st"]["cols"], g["count"]), g["targets"])
    can, near = common.tally(values)
    return dict(kind=kind, draw=draw, can=can, near=near, duplicates_met=met, duplicates_left=left, first=(values > 1.0 + 1e-7).tolist(), seconds=round(time.time() - began, 1))


def baseline() -> None:
    g = base()
    began = time.time()
    values = common.leads(g["st"], g["targets"])
    can, near = common.tally(values)
    stored = {r["neuron"]: r for r in json.loads((common.STORED / "limit" / "lim-first-outputs.json").read_text())["results"]}
    worst = 0.0
    for a, neuron in enumerate(g["targets"]):
        for b, name in enumerate(common.CLASSES):
            x, y = values[a, b], stored[int(neuron)]["lead"][name]
            if np.isfinite(x) and np.isfinite(y):
                worst = max(worst, abs(x - y))
            else:
                assert np.isinf(x) and np.isinf(y), (neuron, name, x, y)
    print(f"baseline: {len(g['targets'])} targets, {time.time() - began:.0f} s; can fire first {dict(zip(common.CLASSES, can))} "
          f"(published {common.PUBLISHED}); leads within 1e-7 of one: {near}; largest difference from the stored leads {worst:.2e}")
    assert can == [common.PUBLISHED[name] for name in common.CLASSES]


def null(kind: str, draws: int, processes: int) -> None:
    g = base()
    if kind == "type":
        from carve import labels

        c = labels()
        sensory = g["st"]["cols"]
        names = [f"{c['kind'][i]}|{c['side'][i]}" for i in sensory]
        ids = {name: k for k, name in enumerate(sorted(set(names)))}
        g["source_group"] = np.array([ids[name] for name in names], dtype=np.int64)
        sizes = np.bincount(g["source_group"])
        print(f"sensory neurons {len(sensory)} in {len(ids)} groups of one cell type and side; groups of one neuron {int((sizes == 1).sum())}, "
              f"of two to five {int(((sizes >= 2) & (sizes <= 5)).sum())}, larger {int((sizes > 5).sum())}", flush=True)
    target = common.DATA / f"null-{kind}.json"
    began = time.time()
    results = []
    print(f"null {kind}: {draws} draws, {len(g['row'])} connections in the block, started {time.strftime('%H:%M:%S')}", flush=True)
    with Pool(processes) as pool:
        for k, r in enumerate(pool.imap_unordered(one_draw, [(kind, d) for d in range(draws)]), 1):
            results.append(r)
            if k <= 4 or k % 10 == 0 or k == draws:
                done = np.array([x["can"] for x in results])
                print(f"   {k} of {draws} draws, {time.time() - began:.0f} s; can fire first, mean so far {np.round(done.mean(axis=0), 1).tolist()} "
                      f"(least {done.min(axis=0).tolist()}, most {done.max(axis=0).tolist()}); duplicates met {r['duplicates_met']}, left {r['duplicates_left']}", flush=True)
    results.sort(key=lambda r: r["draw"])
    target.write_text(json.dumps(dict(kind=kind, classes=common.CLASSES, published=[common.PUBLISHED[n] for n in common.CLASSES], targets=[int(t) for t in g["targets"]], draws=results)))
    can = np.array([r["can"] for r in results])
    print(f"null {kind}, {draws} draws: can fire first, by class {common.CLASSES}")
    print(f"   mean {np.round(can.mean(axis=0), 1).tolist()}, s.d. {np.round(can.std(axis=0, ddof=1), 1).tolist()}, least {can.min(axis=0).tolist()}, most {can.max(axis=0).tolist()}; "
          f"published {[common.PUBLISHED[n] for n in common.CLASSES]}")
    print(f"   dominated (747 less the last class): mean {747 - can[:, -1].mean():.1f}, least {747 - can[:, -1].max()}, most {747 - can[:, -1].min()}; published 377")
    print(f"   draws with a lead within 1e-7 of one: {sum(1 for r in results if r['near'])}; duplicates left and merged, most in a draw: {max(r['duplicates_left'] for r in results)}")


def one_size(job: tuple[str, float, float]) -> dict:
    measure, alpha, floor = job
    g = base()
    relative = np.maximum((g["size"][measure] / g["reference"][measure]) ** alpha, floor)   # the relative threshold of each row
    matrix = sparse.diags(1.0 / relative) @ g["st"]["m"]
    values = common.leads(common.limits_setting(matrix.tocsr(), g["st"]["rows"], g["st"]["cols"], g["count"]), g["targets"])
    can, near = common.tally(values)
    return dict(measure=measure, alpha=alpha, floor=floor, can=can, near=near, first=(values > 1.0 + 1e-7).tolist(), leads=np.where(np.isfinite(values), values, -1.0).tolist())


def size(processes: int) -> None:
    g = base()
    stored = np.load(common.DATA / "sizes.npz")
    rows = g["st"]["rows"]
    place = g["st"]["place"]
    touched = np.asarray(g["st"]["m"].maximum(0).sum(axis=1)).ravel() > 0
    g["size"], g["reference"] = {}, {}
    for measure, key in (("input synapses", "input_synapses"), ("membrane area", "area_nm2")):
        s = stored[key][rows].astype(np.float64)
        good = s > 0
        reference = float(np.median(s[touched & good]))
        s = np.where(good, s, reference)                 # a neuron with no measure keeps the published threshold
        g["size"][measure], g["reference"][measure] = s, reference
        ratio = s[place[g["targets"]]] / reference
        print(f"{measure}: reference (median over the {int(touched.sum())} neurons with an excitatory sensory synapse) {reference:.4g}; without a measure {int((~good).sum())} rows, "
              f"{int((~good)[place[g['targets']]].sum())} of the 747 targets; size of the 747 output neurons relative to the reference, quartiles "
              f"{np.round(np.percentile(ratio, [25, 50, 75]), 2).tolist()}", flush=True)
    jobs = [(measure, alpha, 0.0) for measure in ("input synapses", "membrane area") for alpha in (0.25, 0.5, 1.0)]
    jobs += [(measure, 1.0, 0.5) for measure in ("input synapses", "membrane area")]      # no threshold below half the reference
    with Pool(processes) as pool:
        results = pool.map(one_size, jobs, chunksize=1)
    published = common.leads(g["st"], g["targets"]) > 1.0 + 1e-7
    (common.DATA / "size.json").write_text(json.dumps(dict(classes=common.CLASSES, targets=[int(t) for t in g["targets"]], published=published.tolist(), results=results)))
    print(f"published: can fire first {published.sum(axis=0).tolist()} by class {common.CLASSES}; dominated {747 - int(published[:, -1].sum())}")
    for r in results:
        first = np.array(r["first"])
        print(f"{r['measure']:15s} alpha {r['alpha']:<4}{' floor ' + str(r['floor']) if r['floor'] else ''}: can fire first {r['can']}; dominated {747 - r['can'][-1]}; of the 370 published neurons that can fire first at unbounded rates, "
              f"still can {int((first[:, -1] & published[:, -1]).sum())}; of the 377 dominated, still dominated {int((~first[:, -1] & ~published[:, -1]).sum())}; "
              f"of the 79 at one spike, still can {int((first[:, 0] & published[:, 0]).sum())}; leads within 1e-7 of one {r['near']}")
    for r in results:
        first = np.array(r["first"])
        moved = [int((first[:, b] != published[:, b]).sum()) for b in range(first.shape[1])]
        small = int((g["size"][r["measure"]] / g["reference"][r["measure"]] < 20.0 / g["T"]).sum()) if r["alpha"] == 1.0 else None
        print(f"{r['measure']:15s} alpha {r['alpha']:<4}{' floor ' + str(r['floor']) if r['floor'] else ''}: neurons whose answer differs from the published one, by class {moved}"
              + (f"; rows with a threshold under 20 synapses without the floor {small}" if small is not None else ""))
    by = {(r["measure"], r["alpha"]): np.array(r["first"]) for r in results if not r["floor"]}
    for alpha in (0.25, 0.5, 1.0):
        a, b = by[("input synapses", alpha)][:, -1], by[("membrane area", alpha)][:, -1]
        print(f"alpha {alpha}: the two measures agree on whether a neuron is dominated for {int((a == b).sum())} of 747")


def main() -> None:
    what = sys.argv[1]
    common.DATA.mkdir(parents=True, exist_ok=True)
    if what == "baseline":
        baseline()
    elif what == "null":
        null(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 4)
    elif what == "size":
        size(int(sys.argv[2]) if len(sys.argv) > 2 else 3)


if __name__ == "__main__":
    main()

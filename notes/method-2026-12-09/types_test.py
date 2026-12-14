"""Addresses in whole cell types: can an output cell type be fired alone by making whole cell types spike once, together?
(marks TC1 onward, marks-tc1.md). One procedure for a part of the output cell types, frozen with the marks.

The timing session showed that a few of an output's own partners, single neurons chosen by hand, fire it alone
(its marks AX1 to AX7 and RB1 to RB7). A genetic line drives a whole cell type, on both sides. For every output cell type T of
the part (its members: every output of that type):

    units       types     whole cell types that excite a member of T: every neuron of a chosen type is made to spike. A type
                          may be chosen if none of its neurons is an output and none inhibits.
                senses    the same, with only the types all of whose neurons are sensory
                neurons   single neurons that excite a member of T, never outputs, exciting (the timing session's unit)
    levels      exact     162 synapses or more on EVERY member of T, 161 or fewer on every other neuron of the brain, the
                          made neurons included
                room      178 or more, 145 or fewer (a tenth of a threshold of room each way)
    address     the fewest units, in whole numbers (each unit all or none), searched over EVERY unit offered (for neurons:
                every exciting partner of a member that is not an output), LIMIT seconds at most. The file keeps how the
                search ended: an address, proved that none exists in whole units, or out of time.
    run         the whole brain from rest, 200 ms; every made neuron spikes once, together, at step AT.
                plain     the members' own sending silenced. "Exact": every member spikes, no neuron spikes that was not
                          made to, and no made neuron spikes twice.
                sending   nothing silenced: which other neurons, and which other outputs, spike.
                moved     every made neuron's spike moved by a normal draw of its own, SPREAD ms; DRAWS draws; silenced
                delays    a delay of its own for every connection of the brain (the timing session's tu_delays); silenced
    controls    two simple rules in place of the programme, for the unit types at the level exact: the types in order of
                their synapses onto T (STRONGEST), or of the share of their exciting synapses that goes to T (PRIVATE),
                taken until every member has 162; judged by the same whole-number sums, and run plain if the sums are right.

usage: python -I types_test.py run <part: development | testA | testB> [processes] [first N types: development only]
                                                      -> data/fly-runs/method-2026-12-09/types-test-<part>.json (written once)
       python -I types_test.py read <part>            counts only; no cell type is printed
"""
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[2]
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
sys.path.insert(0, str(ROOT / "notes" / "search-2026-12-08" / "sync-probe"))
import lit  # noqa: E402
from carve import labels  # noqa: E402

DATA = ROOT / "data" / "fly-runs" / "method-2026-12-09"
LEVELS = (("exact", 162.0, 161.0), ("room", 178.0, 145.0))
UNITS = ("types", "senses", "neurons")
STEPS, AT = 2000, 300
LIMIT = 60.0
DRAWS, SPREAD = 3, 1.0
SEED = 733
G = {}


def parts():
    """The output cell types in three parts, as in design.py of this folder (the same two draws by lot)."""
    c = labels()
    names = sorted(set(str(c["kind"][o]) for o in lit.OUTPUTS))
    order = np.random.default_rng([20261209, 31]).permutation(len(names))
    half = len(names) // 2
    test = sorted(names[i] for i in order[half:])
    cut = np.random.default_rng([20261209, 51]).permutation(len(test))
    return dict(development=sorted(names[i] for i in order[:half]), testA=sorted(test[i] for i in cut[: len(test) // 2]),
                testB=sorted(test[i] for i in cut[len(test) // 2:]))


def setting():
    if not G:
        s = lit.setup()
        W = s["W"].tocsr().astype(np.float64)                  # W[post, pre], signed whole numbers of synapses
        n = W.shape[0]
        is_out = np.asarray(s["is_output"], bool)
        Wc = W.tocsc()
        neg = np.asarray(Wc.min(axis=0).todense()).ravel() < 0
        c = labels()
        kind = np.array([str(k) for k in c["kind"]], dtype=object)
        unl = np.array([k in ("", "nan", "None") for k in kind])
        names = sorted(set(kind[~unl]))
        tid = {k: t for t, k in enumerate(names)}
        t_of = np.array([-1 if u else tid[k] for k, u in zip(kind, unl)])
        nt = len(names)
        vals = lit.CHANNELS.values() if isinstance(lit.CHANNELS, dict) else lit.CHANNELS
        is_sens = np.zeros(n, bool)
        is_sens[np.unique(np.concatenate([np.asarray(v) for v in vals])).astype(int)] = True
        lab = t_of >= 0
        size = np.bincount(t_of[lab], minlength=nt)
        has_out = np.bincount(t_of[lab & is_out], minlength=nt) > 0
        has_neg = np.bincount(t_of[lab & neg], minlength=nt) > 0
        eligible = ~has_out & ~has_neg
        all_sens = eligible & (np.bincount(t_of[lab & is_sens], minlength=nt) == size) & (size > 0)
        ok = lab & eligible[np.maximum(t_of, 0)]
        ind = sparse.csr_matrix((np.ones(int(ok.sum())), (np.flatnonzero(ok), t_of[ok])), shape=(n, nt))
        A = (W @ ind).tocsc()                                  # A[post, type]: synapses from every neuron of the type
        sends = np.asarray(A.maximum(0).sum(axis=0)).ravel()
        G.update(s=s, W=W, Wc=Wc, n=n, is_out=is_out, neg=neg, kind=kind, names=names, t_of=t_of, size=size, eligible=eligible,
                 all_sens=all_sens, A=A, Ar=A.tocsr(), sends=sends, is_sens=is_sens)
    return G


def frame(sub, members, over, under):
    sub = sub.tocsr()
    heavy = np.flatnonzero(np.asarray(sub.maximum(0).sum(axis=1)).ravel() > under)
    heavy = np.setdiff1d(heavy, members)
    rows = sparse.vstack([sub[heavy], sub[members]], format="csr")
    lo = np.concatenate([np.full(len(heavy), -np.inf), np.full(len(members), over)])
    hi = np.concatenate([np.full(len(heavy), under), np.full(len(members), np.inf)])
    return sub, heavy, rows, lo, hi


def relaxed(sub, members, over, under):
    if sub.shape[1] == 0:
        return None
    sub, heavy, _, _, _ = frame(sub, members, over, under)
    a = sparse.vstack([sub[heavy], -sub[members]], format="csr")
    b = np.concatenate([np.full(len(heavy), under), np.full(len(members), -over)])
    r = linprog(np.ones(sub.shape[1]), A_ub=a, b_ub=b, bounds=(0.0, 1.0), method="highs", options={"time_limit": 120.0})
    return r.x if r.status == 0 else None


def whole(sub, members, over, under):
    """(the chosen columns or None, proved fewest, how the search ended: 0 the fewest found, 1 out of time, 2 proved that none exists)."""
    if sub.shape[1] == 0:
        return None, False, 2
    _, _, rows, lo, hi = frame(sub, members, over, under)
    m = sub.shape[1]
    r = milp(np.ones(m), constraints=LinearConstraint(rows, lo, hi), integrality=np.ones(m), bounds=Bounds(0, 1),
             options=dict(time_limit=LIMIT))
    if r.x is None or r.status not in (0, 1):
        return None, False, int(r.status)
    return np.flatnonzero(np.round(r.x) > 0.5), r.status == 0, int(r.status)


def sums(made, members, over, under):
    g = setting()
    total = np.asarray(g["Wc"][:, made].sum(axis=1)).ravel()
    on = total[members].copy()
    total[members] = -np.inf
    return bool(on.min() >= over and total.max() <= under), float(on.min()), float(total.max())


def outcome(spikes, members, made):
    g = setting()
    counts = np.bincount(np.asarray(spikes, dtype=np.int64).reshape(-1, 2)[:, 1], minlength=g["n"])
    mask = np.zeros(g["n"], bool)
    mask[made] = True
    mask[members] = True
    others = np.flatnonzero((counts > 0) & ~mask)
    twice = int((counts[made] > 1).sum())
    fired = int((counts[members] > 0).sum())
    return dict(exact=bool(fired == len(members) and len(others) == 0 and twice == 0), fired=fired, most=int(counts[members].max()),
                others=int(len(others)), other_outputs=int(g["is_out"][others].sum()), twice=twice)


def runs(place, members, made, level, plain_only=False):
    """Every arm for one volley: plain, sending, moved (DRAWS draws), delays (a control: the plain run only)."""
    from tln.compiled import run_trial_quick
    import tu_delays as tu  # the timing session's: a delay of its own for every connection (read only)
    g = setting()
    s = g["s"]
    if "delays" not in G:
        G["delays"] = tu.draw_delays(s["net"], 1.5, 0)
    nobody, muted = np.empty(0, dtype=np.int64), np.asarray(members, dtype=np.int64)

    def run(kicks, silenced):
        trial = run_trial_quick(s["net"], nobody, np.empty(0), STEPS * lit.STEP, np.random.default_rng(0), silenced, True, kicks)
        return outcome(trial.spikes, members, made)
    together = [(AT, int(i)) for i in made]
    if plain_only:
        return dict(plain=run(together, muted))
    rec = dict(plain=run(together, muted), sending=run(together, None), moved=[])
    for draw in range(DRAWS):
        rng = np.random.default_rng([20261210, SEED, place, level, draw])
        shift = np.rint(rng.normal(0.0, SPREAD / lit.STEP, size=len(made))).astype(np.int64)
        rec["moved"].append(run([(int(AT + m), int(i)) for m, i in zip(shift, made)], muted))
    _, spikes = tu.run_delays(s["net"], nobody, np.empty(0), STEPS * lit.STEP, np.random.default_rng(0), G["delays"],
                              silenced=muted, record=True, forced=together)
    rec["delays"] = outcome(spikes, members, made)
    return rec


def by_rule(members, cand, order, over, under):
    g = setting()
    onto = np.asarray(g["Ar"][members][:, cand].todense())           # members x candidate types
    taken, have = [], np.zeros(len(members))
    for i in order:
        taken.append(int(i))
        have = have + onto[:, i]
        if have.min() >= over:
            break
    if have.min() < over:
        return None
    return cand[np.array(taken)]


def one(job):
    place, name = job
    g = setting()
    members = np.flatnonzero(g["is_out"] & (g["kind"] == name))
    out = dict(type=name, place=place, members=[int(m) for m in members], units={}, controls={})
    part_t = g["Ar"][members]
    cand_t = np.unique(part_t.indices[part_t.data > 0])
    part_n = g["W"][members]
    cand_n = np.unique(part_n.indices[part_n.data > 0])
    cand_n = cand_n[~g["is_out"][cand_n] & ~g["neg"][cand_n]]
    offered = dict(types=cand_t, senses=cand_t[g["all_sens"][cand_t]], neurons=cand_n)
    for unit in UNITS:
        cand = offered[unit]
        out["units"][unit] = {}
        for level, (lname, over, under) in enumerate(LEVELS):
            rec = dict(offered=int(len(cand)), relaxed=False, found=False)
            sub = (g["A"] if unit != "neurons" else g["Wc"])[:, cand]
            x = relaxed(sub, members, over, under)
            if x is not None:
                rec["relaxed"] = True
                chosen, proved, ended = whole(sub, members, over, under)
                rec["ended"] = ended
                units_chosen = cand[chosen] if chosen is not None else None
                if unit == "neurons":
                    made = units_chosen
                else:
                    made = np.flatnonzero(np.isin(g["t_of"], units_chosen)) if chosen is not None else None
                if made is not None:
                    ok, on, most = sums(made, members, over, under)
                    rec.update(found=True, proved_fewest=bool(proved), units=int(len(units_chosen)), made=[int(i) for i in made],
                               names=([g["names"][t] for t in units_chosen] if unit != "neurons" else None),
                               sums_ok=ok, on_members=on, most_elsewhere=most, sensory_made=int(g["is_sens"][made].sum()),
                               runs=runs(place, members, made, level))
            out["units"][unit][lname] = rec
    over, under = LEVELS[0][1], LEVELS[0][2]
    onto = np.asarray(g["Ar"][members][:, cand_t].sum(axis=0)).ravel()
    orders = dict(strongest=np.argsort(-onto, kind="stable"),
                  private=np.argsort(-(onto / np.maximum(g["sends"][cand_t], 1.0)), kind="stable"))
    for rule, order in orders.items():
        rec = dict(reached=False, sums_ok=False)
        taken = by_rule(members, cand_t, order, over, under) if len(cand_t) else None
        if taken is not None:
            made = np.flatnonzero(np.isin(g["t_of"], taken))
            ok, on, most = sums(made, members, over, under)
            rec.update(reached=True, sums_ok=ok, units=int(len(taken)), made=int(len(made)), on_members=on, most_elsewhere=most)
            if ok:
                rec["plain"] = runs(place, members, made, 0, plain_only=True)["plain"]
        out["controls"][rule] = rec
    return out


def q(values):
    return [int(v) for v in np.quantile(values, [0.25, 0.5, 0.75])] if len(values) else []


def read(part):
    results = json.loads((DATA / f"types-test-{part}.json").read_text())
    n = len(results)
    sizes = np.array([len(r["members"]) for r in results])
    lines = [f"{part}: {n} output cell types ({int(sizes.sum())} outputs); with one member {int((sizes == 1).sum())}, with two "
             f"{int((sizes == 2).sum())}, with three or more {int((sizes >= 3).sum())}"]
    exact = {}
    for unit in UNITS:
        lines.append(f"unit {unit}:")
        for lname, over, under in LEVELS:
            level = [r["units"][unit][lname] for r in results]
            found = [x for x in level if x["found"]]
            ran = [x for x in found if x["runs"]["plain"]["exact"]]
            exact[(unit, lname)] = set(i for i, x in enumerate(level) if x["found"] and x["runs"]["plain"]["exact"])
            lines.append(f"   {lname} ({over:g} against {under:g}): a relaxed solution for {sum(x['relaxed'] for x in level)}; an address in whole "
                         f"numbers for {len(found)} ({len(found) / n:.3f}; the sums right for {sum(x['sums_ok'] for x in found)}; proved fewest "
                         f"{sum(x['proved_fewest'] for x in found)}); the run exact for {len(ran)} ({len(ran) / n:.3f} of the types, "
                         f"{len(ran) / max(len(found), 1):.3f} of the addresses)")
            lines.append(f"      without an address ({n - len(found)}): no relaxed solution {sum(1 for x in level if not x['relaxed'])} (no address of this unit can exist), "
                         f"a relaxed solution and proved that none exists in whole units {sum(1 for x in level if x['relaxed'] and not x['found'] and x['ended'] == 2)}, "
                         f"out of time {sum(1 for x in level if x['relaxed'] and not x['found'] and x['ended'] != 2)}")
            lines.append(f"      units in an address, quartiles {q([x['units'] for x in found])}; neurons made to spike {q([len(x['made']) for x in found])}; "
                         f"addresses with a sensory neuron among the made {sum(1 for x in found if x['sensory_made'] > 0)}, all sensory "
                         f"{sum(1 for x in found if x['sensory_made'] == len(x['made']))}")
            short = sum(1 for r, x in zip(results, level) if x["found"] and x["runs"]["plain"]["fired"] < len(r["members"]))
            lines.append(f"      where the address is found and the run is not exact ({len(found) - len(ran)}): not every member spikes "
                         f"{short}, another neuron spikes "
                         f"{sum(1 for x in found if x['runs']['plain']['others'] > 0)}, a made neuron spikes twice {sum(1 for x in found if x['runs']['plain']['twice'] > 0)}")
            lines.append(f"      with the type sending too, of the {len(ran)} exact: no other neuron in {sum(1 for x in ran if x['runs']['sending']['others'] == 0)}, "
                         f"no other OUTPUT in {sum(1 for x in ran if x['runs']['sending']['other_outputs'] == 0)}")
            holds = sum(1 for x in found if x["runs"]["plain"]["exact"] and all(d["exact"] for d in x["runs"]["moved"]) and x["runs"]["delays"]["exact"])
            lines.append(f"      of the {len(found)} addresses: HOLD (exact in the plain run, in all {DRAWS} moved draws and with unequal delays) {holds} "
                         f"({holds / n:.3f} of the types, {holds / max(len(found), 1):.3f} of the addresses)")
            lines.append(f"      of the {len(found)} addresses: spikes moved by {SPREAD:g} ms, exact in all {DRAWS} draws {sum(1 for x in found if all(d['exact'] for d in x['runs']['moved']))} "
                         f"(draws exact {sum(d['exact'] for x in found for d in x['runs']['moved'])} of {DRAWS * len(found)}); a delay of its own for every "
                         f"connection, exact {sum(1 for x in found if x['runs']['delays']['exact'])}")
    lines.append("controls, unit types at the level exact:")
    for rule in ("strongest", "private"):
        level = [r["controls"][rule] for r in results]
        lines.append(f"   {rule} first: every member reaches 162 for {sum(x['reached'] for x in level)}; alone by the whole-number sums {sum(x['sums_ok'] for x in level)}; "
                     f"of those the run exact {sum(1 for x in level if x['sums_ok'] and x['plain']['exact'])}")
    either = sum(1 for r in results if any(r["controls"][k]["sums_ok"] and r["controls"][k]["plain"]["exact"] for k in ("strongest", "private")))
    lines.append(f"   either rule, run exact: {either}; the programme (unit types, exact): {len(exact[('types', 'exact')])}")
    a, b, c = exact[("types", "exact")], exact[("neurons", "exact")], exact[("senses", "exact")]
    lines.append(f"run exact at the level exact: types {len(a)}, neurons {len(b)}, senses {len(c)}; types and neurons both {len(a & b)}, types only "
                 f"{len(a - b)}, neurons only {len(b - a)}; types but not senses {len(a - c)}")
    a, b, c = exact[("types", "room")], exact[("neurons", "room")], exact[("senses", "room")]
    lines.append(f"run exact at the level room: types {len(a)}, neurons {len(b)}, senses {len(c)}")
    for label, sel in (("one member", sizes == 1), ("two members", sizes == 2), ("three or more", sizes >= 3)):
        idx = set(np.flatnonzero(sel).tolist())
        lines.append(f"   target types with {label} ({len(idx)}): run exact, unit types {len(exact[('types', 'exact')] & idx)}, unit neurons "
                     f"{len(exact[('neurons', 'exact')] & idx)}, unit senses {len(exact[('senses', 'exact')] & idx)}")
    return lines


def main():
    what, part = sys.argv[1], sys.argv[2]
    if what == "run":
        names = parts()[part]
        first = int(sys.argv[4]) if len(sys.argv) > 4 else None
        if first is not None and part != "development":
            raise SystemExit("a first-N trial is for the development half only")
        tag = part if first is None else f"{part}-first{first}"
        target = DATA / f"types-test-{tag}.json"
        if target.exists():
            raise SystemExit(f"{target} exists already: a part is run once")
        jobs = list(enumerate(names))[: first if first is not None else len(names)]
        began = time.time()
        results = []
        with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 3) as pool:
            for k, r in enumerate(pool.imap(one, jobs, chunksize=1), 1):
                results.append(r)
                if k % 10 == 0 or k == len(jobs):
                    print(f"{tag}: {k} of {len(jobs)} types done, {time.time() - began:.0f} s", flush=True)
        DATA.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(results))
        part = tag
    print("\n".join(read(part)))


if __name__ == "__main__":
    main()

"""Published command circuits against the wiring's addresses (predictions CP1 onward, circuits.md). No marks: a comparison.

A list of published pairs (an upstream cell type that an experiment showed to drive a descending or motor neuron type) is
put to the model. For every pair (driver U, target D), with U's whole cell type as the unit (every neuron of the type, both sides):

    scope       D is an output cell type of the model; U is a cell type label of the model with an exciting synapse onto a
                member of D. Otherwise the pair is listed as out of scope, with the reason.
    sums        synapses from all of U onto each member of D (the wiring decides one volley exactly): does one volley of U
                bring every member to 162; do trains (up to 150 a second: 34 synapses or more on every member); which
                other neurons and outputs get 162 from that volley
    rank        U's place among the cell types that excite D, by synapses onto D's members
    address     D's fewest address in whole cell types (stored by types_test.py): is there one, is U in it; and does an
                address exist that contains U (the same programme with U made to be in)
    beside      the same two questions for D's ten strongest other partner types (what a strong partner does by chance)
    runs        the whole brain from rest, nothing silenced:
                volley   every neuron of U spikes once, together
                trains   every neuron of U spikes every GAP steps (150 a second) for DRIVE ms, each with a phase of its own
                         by lot; DRAWS draws. A neuron "fires" with FIRES spikes or more in the driven time; a type fires
                         if every member does, in most draws.

And for a list of descending neuron types X whose activation was published with a count of the other descending neurons it
recruits: the members of X made to spike (one volley; trains), and which other outputs fire.

usage: python -I circuits_check.py LIST.json OUT.json
"""
import json
import pathlib
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lit  # noqa: E402
import types_test as tt  # noqa: E402

OVER, UNDER = 162.0, 161.0
TRAIN_MIN = 34.0                       # 34 synapses at the activity 4.897 of trains 66 steps apart pass the threshold
AT, GAP, DRIVE, DRAWS, FIRES = 300, 66, 300.0, 3, 3
SEED = 811
BESIDE = 10


def stored():
    out = {}
    for part in ("development", "testA", "testB"):
        for r in json.loads((tt.DATA / f"types-test-{part}.json").read_text()):
            out[r["type"]] = (part, r)
    return out


def run(kicks, steps):
    from tln.compiled import run_trial_quick
    g = tt.setting()
    trial = run_trial_quick(g["s"]["net"], np.empty(0, dtype=np.int64), np.empty(0), steps * lit.STEP, np.random.default_rng(0), None, True, kicks)
    return np.asarray(trial.spikes, dtype=np.int64).reshape(-1, 2)


def who_fires(spikes, made, least):
    """(counts per neuron in the driven time, neurons that fire and were not made, output types whose every member fires, types with a member that fires)."""
    g = tt.setting()
    counts = np.bincount(spikes[:, 1], minlength=g["n"])
    on = counts >= least
    mask = np.zeros(g["n"], bool)
    mask[made] = True
    others = np.flatnonzero(on & ~mask)
    outs = np.flatnonzero(g["is_out"])
    kinds = g["kind"][outs]
    whole_types, any_types = set(), set()
    for k in set(kinds[on[outs]]):
        members = outs[kinds == k]
        any_types.add(str(k))
        if on[members].all():
            whole_types.add(str(k))
    return counts, others, whole_types, any_types


def drive(made):
    """One volley, and trains: the outputs that fire."""
    g = tt.setting()
    made = np.asarray(made, dtype=np.int64)
    spikes = run([(AT, int(i)) for i in made], 2000)
    _, others, whole_v, any_v = who_fires(spikes, made, 1)
    volley = dict(other_neurons=int(len(others)), types_whole=sorted(whole_v), types_any=sorted(any_v))
    n_spikes = int(DRIVE / lit.STEP) // GAP
    draws = []
    for d in range(DRAWS):
        rng = np.random.default_rng([20261210, SEED, int(made[0]), len(made), d])
        phase = rng.integers(0, GAP, size=len(made))
        kicks = [(int(AT + p + k * GAP), int(i)) for p, i in zip(phase, made) for k in range(n_spikes)]
        spikes = run(kicks, AT + int(DRIVE / lit.STEP) + 300)
        _, others, whole_t, any_t = who_fires(spikes, made, FIRES)
        draws.append(dict(other_neurons=int(len(others)), types_whole=sorted(whole_t), types_any=sorted(any_t)))
    most = lambda key: sorted(k for k in set().union(*[set(d[key]) for d in draws]) if sum(k in d[key] for d in draws) * 2 > DRAWS)
    trains = dict(other_neurons=[d["other_neurons"] for d in draws], types_whole=most("types_whole"), types_any=most("types_any"))
    return volley, trains


def with_unit(D_members, cand, forced_col, over, under):
    """Is there an address in whole cell types that contains the unit forced_col (an index into cand)?"""
    g = tt.setting()
    sub = g["A"][:, cand]
    _, _, rows, lo, hi = tt.frame(sub, D_members, over, under)
    m = len(cand)
    lb = np.zeros(m)
    lb[forced_col] = 1.0
    r = milp(np.ones(m), constraints=LinearConstraint(rows, lo, hi), integrality=np.ones(m), bounds=Bounds(lb, np.ones(m)), options=dict(time_limit=60.0))
    if r.x is None or r.status not in (0, 1):
        return False, int(r.status)
    return True, int(r.status)


def pair(U, D, book):
    g = tt.setting()
    rec = dict(driver=U, target=D, scope=True, why="")
    out_kinds = set(str(k) for k in g["kind"][g["is_out"]])
    if D not in out_kinds:
        rec.update(scope=False, why="the target is not an output cell type of the model")
        return rec
    labels_U = [U] if isinstance(U, str) else list(U)          # a family that the model splits is given as its labels
    rec["driver"] = "+".join(labels_U)
    missing = [u for u in labels_U if u not in g["names"]]
    if missing:
        rec.update(scope=False, why=f"not a cell type label of the model: {', '.join(missing)}")
        return rec
    tUs = [g["names"].index(u) for u in labels_U]
    neurons_U = np.flatnonzero(np.isin(g["kind"], labels_U))
    members = np.flatnonzero(g["is_out"] & (g["kind"] == D))
    total = np.asarray(g["Wc"][:, neurons_U].sum(axis=1)).ravel()
    onto = total[members]
    rec.update(driver_neurons=int(len(neurons_U)), members=int(len(members)), onto_members=[float(x) for x in onto],
               eligible=bool(all(g["eligible"][t] for t in tUs)), driver_sensory=int(g["is_sens"][neurons_U].sum()))
    if onto.max() <= 0:
        rec.update(scope=False, why="the driver has no exciting synapse onto a member of the target")
        return rec
    # the sums of one volley of the whole type
    over = total >= OVER
    mask = np.zeros(g["n"], bool)
    mask[neurons_U] = True
    outs = np.flatnonzero(g["is_out"])
    kinds = g["kind"][outs]
    whole_t = sorted(str(k) for k in set(kinds[over[outs]]) if over[outs[kinds == k]].all())
    rec["sums"] = dict(volley_reaches=bool(onto.min() >= OVER), trains_reach=bool(onto.min() >= TRAIN_MIN),
                       other_neurons_at_162=int((over & ~mask).sum()) - int(over[members].sum()),
                       output_types_at_162=whole_t, alone=bool(onto.min() >= OVER and (over & ~mask).sum() == over[members].sum() and over[members].all()))
    # rank among the types that excite D
    part_t = g["Ar"][members]
    cand = np.unique(part_t.indices[part_t.data > 0])
    weight = np.asarray(g["Ar"][members][:, cand].sum(axis=0)).ravel()
    order = cand[np.argsort(-weight, kind="stable")]
    places = [int(np.flatnonzero(order == t)[0]) + 1 for t in tUs if t in order]
    rec["rank"] = min(places) if places else None
    rec["partner_types"] = int(len(cand))
    # addresses
    part, st = book[D]
    fewest = st["units"]["types"]["exact"]
    rec["address"] = dict(part=part, exists=bool(fewest["found"]), units=fewest.get("units"),
                          in_fewest=bool(fewest["found"] and any(u in fewest["names"] for u in labels_U)))
    able = [t for t in tUs if g["eligible"][t] and t in cand]
    rec["address"]["one_with_driver"] = (any(with_unit(members, cand, int(np.flatnonzero(cand == t)[0]), OVER, UNDER)[0] for t in able)
                                         if able else None)
    beside = [t for t in order if t not in tUs][:BESIDE]
    b_in = sum(1 for t in beside if fewest["found"] and g["names"][t] in fewest["names"])
    b_with = sum(1 for t in beside if with_unit(members, cand, int(np.flatnonzero(cand == t)[0]), OVER, UNDER)[0])
    rec["beside"] = dict(types=len(beside), in_fewest=b_in, one_with=b_with)
    rec["volley"], rec["trains"] = drive(neurons_U)
    return rec


def recruits(X):
    g = tt.setting()
    out_kinds = set(str(k) for k in g["kind"][g["is_out"]])
    rec = dict(type=X, scope=X in out_kinds)
    if not rec["scope"]:
        return rec
    members = np.flatnonzero(g["is_out"] & (g["kind"] == X))
    rec["members"] = int(len(members))
    rec["volley"], rec["trains"] = drive(members)
    return rec


def main():
    listing = json.loads(pathlib.Path(sys.argv[1]).read_text())
    book = stored()
    began = time.time()
    pairs = []
    for k, p in enumerate(listing.get("pairs", []), 1):
        r = pair(p["driver"], p["target"], book)
        r.update(row=p.get("row"), grade=p.get("grade"), counted=p.get("counted", True))
        pairs.append(r)
        print(f"pair {k} of {len(listing['pairs'])} done, {time.time() - began:.0f} s", flush=True)
    dns = []
    for k, x in enumerate(listing.get("recruiters", []), 1):
        r = recruits(x["type"])
        r.update(row=x.get("row"), reported=x.get("reported"))
        dns.append(r)
        print(f"descending type {k} of {len(listing['recruiters'])} done, {time.time() - began:.0f} s", flush=True)
    pathlib.Path(sys.argv[2]).write_text(json.dumps(dict(pairs=pairs, recruiters=dns), indent=1))
    print()
    print("row | driver -> target | grade | driver neurons | synapses on each member | one volley reaches, trains reach | alone by the sums | rank among partner types | "
          "address of the target: exists, driver in the fewest, one with the driver exists | beside (ten strongest other partners): in the fewest, one with | "
          "RUN volley: target fires, other output types firing whole | RUN trains: target fires, other output types firing whole")
    for r in pairs:
        if not r["scope"]:
            print(f"{r['row']} | {r['driver']} -> {r['target']} | {r['grade']} | out of scope: {r['why']}")
            continue
        a, s, v, t = r["address"], r["sums"], r["volley"], r["trains"]
        D = r["target"]
        print(f"{r['row']} | {r['driver']} -> {D} | {r['grade']} | {r['driver_neurons']} | {[int(x) for x in r['onto_members']]} | {int(s['volley_reaches'])}, {int(s['trains_reach'])} | "
              f"{int(s['alone'])} | {r['rank']} of {r['partner_types']} | {int(a['exists'])}, {int(a['in_fewest'])}, {a['one_with_driver'] if a['one_with_driver'] is None else int(a['one_with_driver'])} | "
              f"{r['beside']['in_fewest']}, {r['beside']['one_with']} of {r['beside']['types']} | {int(D in v['types_whole'])}, {len([k for k in v['types_whole'] if k != D])} | "
              f"{int(D in t['types_whole'])}, {len([k for k in t['types_whole'] if k != D])}")
    print()
    for r in dns:
        if not r["scope"]:
            print(f"{r['row']} | {r['type']} | not an output cell type of the model")
            continue
        v, t = r["volley"], r["trains"]
        X = r["type"]
        print(f"{r['row']} | {X} ({r['members']}) | reported: {r['reported']} | RUN volley: other output types firing whole {len([k for k in v['types_whole'] if k != X])}, with a member firing "
              f"{len([k for k in v['types_any'] if k != X])} | RUN trains: {len([k for k in t['types_whole'] if k != X])}, {len([k for k in t['types_any'] if k != X])}")


if __name__ == "__main__":
    main()

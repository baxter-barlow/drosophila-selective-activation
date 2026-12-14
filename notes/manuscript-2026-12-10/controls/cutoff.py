"""Control A: the stored tests run again on the wiring without connections of fewer than five synapses.

Every stage replaces the model's wiring loader (see common.cut_wiring) and then calls the project's own script
unchanged, with its output folder redirected to data/fly-runs/manuscript-controls-2026-12-11/cut5/.

    limits     lim_cert.py first outputs            the limits of sensory stimulation, with certificates
    volleys    designs.py, then the volleys run      single volleys of sensory spikes for every neuron they can fire
    trains     lim_proved_senses.py                  train addresses: find, find-finer, and the runs
    partners   xa_test.py run testA                  volleys in presynaptic partners, first held-out set
    types      types_test.py run testB               volleys in whole cell types, second held-out set
    stored     the stored volleys and train sets of output neurons, checked by their sums against the cut wiring
    back       the stimuli found on the cut wiring, checked by their sums against the full wiring

usage: python -I cutoff.py <stage> [processes]
"""

from __future__ import annotations

import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common  # noqa: E402

LEAST = 5
OUT = common.DATA / f"cut{LEAST}"


def limits(processes: int) -> None:
    import lim_cert as L

    L.OUT = OUT
    sys.argv = ["lim_cert.py", "first", "outputs", str(processes)]
    L.main()
    stored = json.loads((OUT / "lim-first-outputs.json").read_text())
    boxes, T = stored["kernel"]["boxes"], stored["kernel"]["T"]
    results = stored["results"]
    print(f"A1  output neurons with an excitatory sensory synapse: {len(results)}")
    for name in common.CLASSES:
        enough = sum(1 for r in results if r["synapses"] * boxes[name] > T) if np.isfinite(boxes[name]) else len(results)
        can = sum(1 for r in results if r["lead"][name] > 1.0)
        print(f"    {name:16s}: enough synapses {enough}; can fire first {can} (published {common.PUBLISHED[name]}); "
              f"share of those with enough {can / max(enough, 1):.3f}")
    print(f"A2  dominated: {sum(1 for r in results if not r['lead']['no bound'] > 1.0)}")


def volleys(processes: int) -> None:
    from multiprocessing import Pool

    import designs as dz
    import runs

    dz.HERE = OUT
    runs.HERE = OUT
    if not (OUT / "designs.json").exists():
        sys.argv = ["designs.py", str(processes)]
        dz.main()
    listed = json.loads((OUT / "designs.json").read_text())
    kinds = {}
    for f in listed["designs"]:
        kinds.setdefault((f["kind"], bool(f["output"])), []).append(f)
    print("designs on the cut wiring (kind, output neuron): " + "; ".join(f"{k}: {len(v)}" for k, v in sorted(kinds.items())), flush=True)
    todo = [job for job in runs.jobs() if job[0] == "exact"]
    began = time.time()
    first = runs.one(todo[0])           # in this process, so that the wiring is built once and shared by the workers
    with Pool(processes) as pool:
        ran = [first] + pool.map(runs.one, todo[1:], chunksize=8)
    (OUT / "volley-runs.json").write_text(json.dumps(ran))
    by_target = {r["target"]: r for r in ran}
    as_told = {True: 0, False: 0}
    count = {True: 0, False: 0}
    for f in listed["designs"]:
        if f["kind"] != "alone":
            continue
        r = by_target[f["target"]]
        ok = r["count"] == 1 and r["spikes"][0][1] == f["target"] and r["set_wrong"] == 0
        count[bool(f["output"])] += 1
        as_told[bool(f["output"])] += ok
    print(f"volleys that meet both conditions, run for 250 ms with all synapses intact ({time.time() - began:.0f} s): "
          f"the target fires once and nothing else fires for {as_told[True]} of {count[True]} output neurons and {as_told[False]} of {count[False]} other neurons")
    print(f"A10 output neurons with a volley that meets both conditions: {count[True]}; that only isolates: {len(kinds.get(('first step', True), []))}; "
          f"no isolating volley (relaxation infeasible): {len(kinds.get(('impossible', True), []))}; relaxation feasible and no volley: {len(kinds.get(('undecided', True), []))}")


def trains(processes: int) -> None:
    import lim_proved_senses as lps

    lps.L.OUT = OUT
    lps.OUT = OUT / "lim-proved-senses.json"
    lps.find()
    lps.find_finer()
    good = [r for r in json.loads(lps.OUT.read_text()) if r["checked"]]
    print(f"A12 output neurons with a train set on the cut wiring: {len(good)} ({sum(1 for r in good if r.get('finer'))} with a choice of rates)", flush=True)
    lps.run_led()


def partners(processes: int) -> None:
    import xa_test as xt

    xt.OUT = OUT
    sys.argv = ["xa_test.py", "run", "testA", str(processes)]
    xt.main()
    results = json.loads((OUT / "xa-test-testA.json").read_text())
    level = [r["levels"][2] for r in results]
    found = [x for x in level if x["found"]]
    print(f"A13 held-out neurons with an isolating partner volley: {len(found)} of {len(results)} (run exact with the target's output removed: {sum(x['exact'] for x in found)})")
    print(f"A14 of these, no other neuron fires with all synapses intact: {sum(1 for x in found if x['exact'] and x['free_others'] == 0)}; "
          f"no other output neuron: {sum(1 for x in found if x['exact'] and x['free_other_outputs'] == 0)}; "
          f"relaxation feasible {sum(x['relaxed'] for x in level)}; neurons in a volley, quartiles {np.percentile([x['made'] for x in found], [25, 50, 75]).tolist()}")


def types(processes: int) -> None:
    import types_test as tt

    tt.DATA = OUT
    sys.argv = ["types_test.py", "run", "testB", str(processes)]
    tt.main()
    results = json.loads((OUT / "types-test-testB.json").read_text())
    exact = [r["units"]["types"]["exact"] for r in results]
    found = [x for x in exact if x["found"]]
    sending = [x["runs"]["sending"] for x in found]
    print(f"A15 held-out cell types with an isolating volley of whole cell types: {len(found)} of {len(results)} (relaxation feasible {sum(x['relaxed'] for x in exact)}; "
          f"run exact with the type's output removed: {sum(x['runs']['plain']['exact'] for x in found)})")
    print(f"A16 of these, with all synapses intact: no other neuron fires for {sum(1 for s in sending if s['others'] == 0)}; every member fires, nothing else does and no "
          f"stimulated neuron fires twice for {sum(1 for s in sending if s['exact'])}; no other output neuron fires for {sum(1 for s in sending if s['other_outputs'] == 0)}")


def stored(processes: int) -> None:
    """The stored designs of output neurons against the cut wiring, by their sums (no search, no run)."""
    import lim_cert as L
    import lim_proved_senses as lps

    s = L.wiring()                      # the cut wiring: W[k, i]
    w = s["w"].tocsc()
    T = L.kernel()["T"]
    # (a) single volleys: both conditions of the volley proposition, with positive parts
    full = json.loads((common.ROOT / "notes" / "control-polytope-2026-12-09" / "designs.json").read_text())
    sensory = np.array(full["sensory"])
    kept = on_target = 0
    total = 0
    for f in full["designs"]:
        if f["kind"] != "alone" or not f["output"]:
            continue
        total += 1
        j = f["target"]
        chosen = sensory[np.array(f["columns"])]
        onto = np.asarray(w[:, chosen].sum(axis=1)).ravel()
        own = np.asarray(w[:, j].todense()).ravel()
        load = np.maximum(onto, 0.0) + np.maximum(own, 0.0)
        load[j] = 0.0
        on_target += onto[j] >= 162
        kept += bool(onto[j] >= 162 and load.max() <= 161)
    print(f"A9  stored volley addresses of output neurons that still meet both conditions on the cut wiring: {kept} of {total} "
          f"(the target still receives 162 synapses in {on_target})")
    # (b) train sets: the conditions that the search checked, with each train at its own rate
    k = L.kernel()
    h, peak = k["h"], k["h"].max()
    _, _, _, sending = lps.figures()

    def peak_trough(gap):
        lattice = np.array([h[o::gap].sum() for o in range(gap)]) / peak
        return float(lattice.max()), float(lattice.min())

    sets = [r for r in json.loads((common.STORED / "limit" / "lim-proved-senses.json").read_text()) if r["checked"]]
    passed = fires_ok = 0
    for r in sets:
        j = r["neuron"]
        gaps = r.get("gaps", [lps.GAP] * len(r["neurons"]))
        cp = np.zeros(w.shape[0])
        cp_trough = np.zeros(w.shape[0])
        cm_peak = np.zeros(w.shape[0])
        cm_trough = np.zeros(w.shape[0])
        for i, gap in zip(r["neurons"], gaps):
            p, q = peak_trough(gap)
            column = np.asarray(w[:, i].todense()).ravel()
            ex, ih = np.maximum(column, 0.0), np.maximum(-column, 0.0)
            cp += p * ex
            cp_trough += q * ex
            cm_peak += p * ih
            cm_trough += q * ih
        fires = cp_trough[j] - cm_peak[j]
        drive = cp[j] / T
        g = sending(max(drive, 1.0))
        load = cp - cm_trough + np.maximum(np.asarray(w[:, j].todense()).ravel(), 0.0) * g
        load[j] = -np.inf
        fires_ok += fires >= T * (1 + 1e-6)
        passed += bool(fires >= T * (1 + 1e-6) and drive < 2.0 and load.max() < T * (1 - 1e-6))
    print(f"A11 stored train sets that still pass the search's check on the cut wiring: {passed} of {len(sets)} "
          f"(the target is still above threshold at the troughs in {fires_ok})")


def back(processes: int) -> None:
    """The stimuli found on the cut wiring against the FULL wiring, by their sums (no search, no run)."""
    import lim_cert as L
    import lim_proved_senses as lps

    w = L.wiring()["w"].tocsc()                        # the full wiring: this stage does not cut
    T = L.kernel()["T"]
    listed = json.loads((OUT / "designs.json").read_text())
    sensory = np.array(listed["sensory"])
    kept = total = 0
    for f in listed["designs"]:
        if f["kind"] != "alone" or not f["output"]:
            continue
        total += 1
        j = f["target"]
        chosen = sensory[np.array(f["columns"])]
        onto = np.asarray(w[:, chosen].sum(axis=1)).ravel()
        load = np.maximum(onto, 0.0) + np.maximum(np.asarray(w[:, j].todense()).ravel(), 0.0)
        load[j] = 0.0
        kept += bool(onto[j] >= 162 and load.max() <= 161)
    print(f"volleys for output neurons found on the cut wiring that meet both conditions on the full wiring: {kept} of {total}")
    k = L.kernel()
    h, peak = k["h"], k["h"].max()
    _, _, _, sending = lps.figures()

    def peak_trough(gap):
        lattice = np.array([h[o::gap].sum() for o in range(gap)]) / peak
        return float(lattice.max()), float(lattice.min())

    sets = [r for r in json.loads((OUT / "lim-proved-senses.json").read_text()) if r["checked"]]
    passed = 0
    for r in sets:
        j = r["neuron"]
        cp, cp_trough, cm_peak, cm_trough = (np.zeros(w.shape[0]) for _ in range(4))
        for i, gap in zip(r["neurons"], r.get("gaps", [lps.GAP] * len(r["neurons"]))):
            p, q = peak_trough(gap)
            column = np.asarray(w[:, i].todense()).ravel()
            ex, ih = np.maximum(column, 0.0), np.maximum(-column, 0.0)
            cp += p * ex
            cp_trough += q * ex
            cm_peak += p * ih
            cm_trough += q * ih
        fires = cp_trough[j] - cm_peak[j]
        drive = cp[j] / T
        load = cp - cm_trough + np.maximum(np.asarray(w[:, j].todense()).ravel(), 0.0) * sending(max(drive, 1.0))
        load[j] = -np.inf
        passed += bool(fires >= T * (1 + 1e-6) and drive < 2.0 and load.max() < T * (1 - 1e-6))
    print(f"train sets found on the cut wiring that pass the search's check on the full wiring: {passed} of {len(sets)}")
    results = json.loads((OUT / "types-test-testB.json").read_text())
    good = n = 0
    for r in results:
        x = r["units"]["types"]["exact"]
        if not x["found"]:
            continue
        n += 1
        made, members = np.array(x["made"]), np.array(r["members"])
        onto = np.asarray(w[:, made].sum(axis=1)).ravel()
        on = onto[members].min()
        onto[members] = -np.inf
        good += bool(on >= 162 and onto.max() <= 161)
    print(f"cell-type volleys found on the cut wiring that isolate their type by the sums on the full wiring: {good} of {n}")


def main() -> None:
    stage = sys.argv[1]
    processes = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"stage {stage}, started {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    if stage != "back":
        common.cut_wiring(LEAST)
    {"limits": limits, "volleys": volleys, "trains": trains, "partners": partners, "types": types, "stored": stored, "back": back}[stage](processes)
    print(f"stage {stage} done {time.strftime('%H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()

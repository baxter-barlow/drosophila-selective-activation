"""Coincidence addressing, step 2: the designs of designs.json run in the published model, and the reading of marks 94
to 97 (notes/pass-marks.md).

    exact      every volley of kind "alone" or "first step": its sensory neurons spike once, together, from rest
    robust     every "alone" volley whose target has a slack of 8 synapses or more: every spike moved by its own normal
               draw of 1 ms, every connection with a delay of its own (the timing folder's tu_delays.py, checked
               against Brian2)
    challenge  for every "impossible" target its five volleys, which lift the target to threshold by the arithmetic

A run is 10 ms of rest, the volley, and 240 ms. Every spike of every neuron outside the volley is kept.

What the sums alone tell (no run): a resting neuron that gets S >= 162 synapses in one arrival crosses threshold a
number of steps after the arrival that depends on S only (`crossing`). A sensory spike at step 100 arrives at step 118.
A spike made at step t arrives at t + 18 and can change another neuron's potential from step t + 19 on.

usage: python -I runs.py run [processes] | score
"""
import json
import pathlib
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import designs as dz  # noqa: E402

OUT = dz.ROOT / "data" / "fly-runs" / "control-polytope-2026-12-09"
START, AFTER, DELAY, STEP = 100, 2400, 18, 0.1
SLACK = 8.0
KEPT = 4000            # spikes kept of one run (a challenge volley may set off many)
SHARED = {}


def crossing(synapses):
    """Steps after the arrival at which a resting neuron of the published model crosses threshold; None if it does not."""
    keep, fade = float(np.exp(-STEP / 20.0)), float(np.exp(-STEP / 5.0))
    carry = (fade - keep) / (1.0 - 20.0 / 5.0)
    v, g = 0.0, 0.275 * synapses
    for k in range(1, 600):
        v = v * keep + g * carry
        g *= fade
        if v > 7.0:
            return k
    return None


def jobs():
    listed = json.loads((HERE / "designs.json").read_text())
    sensory = np.array(listed["sensory"])
    out = []
    for f in listed["designs"]:
        T = f["target"]
        if f["kind"] in ("alone", "first step"):
            neurons = sensory[np.array(f["columns"])].tolist()
            out.append(("exact", T, 0, neurons))
            if f["kind"] == "alone" and f["slack"] >= SLACK:
                out.append(("robust", T, 0, neurons))
        elif f["kind"] == "impossible":
            for k, volley in enumerate(f["challenges"]):
                out.append(("challenge", T, k, sensory[np.array(volley["columns"])].tolist()))
    return out


def one(job):
    from tln.spiking import run_trial
    kind, T, k, neurons = job
    if not SHARED:
        s = dz.setup()
        sys.path.insert(0, str(dz.ROOT / "notes" / "search-2026-12-08" / "sync-probe"))
        from tu_delays import draw_delays
        SHARED.update(net=s["net"], delays=draw_delays(s["net"], 1.5, 0))
    net = SHARED["net"]
    duration = (START + AFTER) * STEP
    nobody = np.empty(0, dtype=np.int64)
    if kind == "robust":
        from tu_delays import run_delays
        rng = np.random.default_rng([dz.SEED, 95, T])
        kicks = [(int(max(0, round(START + rng.normal(0.0, 1.0 / STEP)))), int(i)) for i in neurons]
        _, spikes = run_delays(net, nobody, np.empty(0), duration, np.random.default_rng(0), SHARED["delays"], record=True, forced=kicks)
    else:
        spikes = run_trial(net, nobody, np.empty(0), duration, np.random.default_rng(0), None, True, [(START, int(i)) for i in neurons]).spikes
    kicked = set(int(i) for i in neurons)
    others = sorted((int(step), int(neuron)) for step, neuron in spikes if int(neuron) not in kicked)
    own = {}
    for step, neuron in spikes:
        if int(neuron) in kicked:
            own[int(neuron)] = own.get(int(neuron), 0) + 1
    return dict(kind=kind, target=T, k=k, spikes=others[:KEPT], count=len(others), set_wrong=int(sum(1 for i in kicked if own.get(i, 0) != 1)))


def run(processes):
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "runs.json"
    if target.exists():
        raise SystemExit(f"{target} exists already: the designs are run once")
    todo = jobs()
    print(f"started {time.strftime('%H:%M:%S')}: {len(todo)} runs", flush=True)
    began = time.time()
    with Pool(processes) as pool:
        results = pool.map(one, todo, chunksize=8)
    target.write_text(json.dumps(results))
    print(f"done in {time.time() - began:.0f} s at {time.strftime('%H:%M:%S')}", flush=True)


def score():
    s = dz.setup()
    listed = json.loads((HERE / "designs.json").read_text())
    left_out = set(json.loads((HERE / "excluded.json").read_text())["neurons"])
    runs = {(r["kind"], r["target"], r["k"]): r for r in json.loads((OUT / "runs.json").read_text())}
    inhibiting = set(int(x) for x in s["inhibiting"])
    marked = lambda f: (not f["output"]) and f["target"] not in left_out   # noqa: E731
    groups = {"under the marks": [f for f in listed["designs"] if marked(f)], "beside the marks, outputs": [f for f in listed["designs"] if f["output"]],
              "beside the marks, the design line's pilot neurons": [f for f in listed["designs"] if not f["output"] and f["target"] in left_out]}
    readings = {}
    for name, group in groups.items():
        t = dict(alone=0, alone_right=0, first=0, first_right=0, robust=0, robust_right=0, robust_target=0, runs=0, must=0, must_right=0, second=0, second_seen=0, target_alone=0, target_spikes=0)
        for f in group:
            T = f["target"]
            if f["kind"] in ("alone", "first step"):
                columns = np.array(f["columns"])
                at = START + DELAY + crossing(dz.sums(columns)[T])
                r = runs[("exact", T, 0)]
                spikes = [tuple(x) for x in r["spikes"]]
                if f["kind"] == "alone":
                    t["alone"] += 1
                    t["alone_right"] += bool(spikes == [(at, T)] and r["count"] == 1 and r["set_wrong"] == 0)
                    if f["slack"] >= SLACK and not (inhibiting & set(f["columns"])):
                        q = runs[("robust", T, 0)]
                        t["robust"] += 1
                        t["robust_target"] += any(neuron == T for _, neuron in q["spikes"])
                        t["robust_right"] += bool(q["count"] == 1 and q["spikes"][0][1] == T)
                else:
                    t["first"] += 1
                    t["first_right"] += bool((at, T) in spikes and not any(neuron != T and step <= at + DELAY for step, neuron in spikes))
            elif f["kind"] == "impossible":
                for k, volley in enumerate(f["challenges"]):
                    total = dz.sums(np.array(volley["columns"]))
                    lifted = np.flatnonzero(total >= dz.FIRES)
                    steps = {int(i): START + DELAY + crossing(total[i]) for i in lifted}
                    first = min(steps.values())
                    must = {i: at for i, at in steps.items() if at <= first + DELAY}
                    r = runs[("challenge", T, k)]
                    spikes = set(tuple(x) for x in r["spikes"])
                    t["runs"] += 1
                    t["must"] += len(must)
                    t["must_right"] += sum((at, i) in spikes for i, at in must.items())
                    t["all_right"] = t.get("all_right", 0) + all((at, i) in spikes for i, at in must.items())
                    if any(i != T for i in must):
                        t["second"] += 1
                        t["second_seen"] += any(neuron != T for _, neuron in r["spikes"])
                    t["target_spikes"] += any(neuron == T for _, neuron in r["spikes"])
                    t["target_alone"] += bool(r["count"] >= 1 and all(neuron == T for _, neuron in r["spikes"]))
        readings[name] = t
        print(f"\n{name}: {len(group)} targets")
        print(f"   'alone' volleys: the run is one spike of the target at the step told and nothing else: {t['alone_right']} of {t['alone']}")
        print(f"   'first step' volleys: the target spikes at the step told and no other neuron outside the set at or before 18 steps after it: {t['first_right']} of {t['first']}")
        print(f"   robust arm (slack of {SLACK:g} or more, no inhibiting sensory neuron in the set): the target spikes and nothing else does: {t['robust_right']} of {t['robust']}; the target spikes at all: {t['robust_target']}")
        if t["runs"]:
            print(f"   challenge volleys: {t['runs']}; neurons that the sums say must cross within 1.8 ms of the first crossing: {t['must']}, spiking at the step told: {t['must_right']}; "
                  f"runs in which all of them do: {t.get('all_right', 0)}")
            print(f"   challenge volleys in which the sums say a neuron other than the target must spike: {t['second']}; another neuron does spike there: {t['second_seen']}; "
                  f"over all challenge runs, the target spikes in {t['target_spikes']} and is the only neuron outside the set to spike in {t['target_alone']}")
    t = readings["under the marks"]
    print()
    print(f"mark 94  'alone' volleys, the whole run told: {t['alone_right']} of {t['alone']} (mark: all): {'PASS' if t['alone'] and t['alone_right'] == t['alone'] else 'FAIL'}")
    print(f"mark 95  'first step' volleys: {t['first_right']} of {t['first']} (mark: all): {'PASS' if t['first'] and t['first_right'] == t['first'] else 'FAIL'}")
    share = t["robust_right"] / max(t["robust"], 1)
    print(f"mark 96  robust arm: {t['robust_right']} of {t['robust']} ({share:.3f}; pass at 0.95 or more, caution at 0.85 or more): {'PASS' if share >= 0.95 else 'CAUTION' if share >= 0.85 else 'FAIL'}")
    print(f"mark 97  the certificates' challenge volleys: runs in which every neuron that must spike does, at the step told: {t.get('all_right', 0)} of {t['runs']} (mark: all): "
          f"{'PASS' if t['runs'] and t.get('all_right', 0) == t['runs'] else 'FAIL'}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    else:
        score()

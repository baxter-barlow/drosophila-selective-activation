"""The test of Propositions L1 to L3 in the model (marks-lim1.md): do the certificates hold in runs, and is the edge sharp?

A certificate of lim_cert.py says that a neuron is never the first to fire, in a class of stimuli. Here stimuli are
built to make such a neuron the first all the same, and the model is run. And for neurons that have no certificate a
timed stimulus is built from the programme's own pattern, which should make them the first (Proposition L3). A
stimulus is a list of spikes forced at chosen steps: on sensory neurons (first demand), or on neurons that are not
outputs (output demand).

    first demand     Every neuron that is not sensory is muted: it sends nothing. Up to and at the step of the first
                     spike of a neuron that is not sensory, a muted run and a free run are the same run, because what
                     a neuron sends arrives 18 steps later. The kind `free` makes runs both ways and compares.
    output demand    Free runs: nothing is muted.

Kinds of run
    all, programme, greedy      against a neuron with a certificate that the stimulus could lift over threshold:
                                every exciting carrier at its most; the programme's own best pattern, pushed until the
                                target would be at 1.15 thresholds; the most selective carriers until the same
    timed                       for a neuron with a lead over 1: the programme's pattern without inhibiting carriers,
                                scaled to put the target half-way between threshold and its lead, every last spike
                                arriving on the kernel's rise
    random-*                    stimuli made without looking at any neuron: a volley, a timed volley, trains, fast trains
    delays                      the three kinds above again in a brain in which every connection has a delay of its own
                                (tu_delays.py); the propositions do not cover that brain
    output-all, output-programme   the output demand, with trains forced on neurons that are not outputs

    python -I lim_test.py plan <development|test>              -> limit/lim-test-<part>-plan.json (no run of the brain)
    python -I lim_test.py run <development|test> [processes]   -> limit/lim-test-<part>-runs.json
    python -I lim_test.py read <development|test>
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lim_cert as L  # noqa: E402
from tu_delays import draw_delays, run_delays  # noqa: E402

from tln.spiking import run_trial  # noqa: E402

CLASSES = ("one spike", "150 a second", "gap of 23 steps")
ORDER = ("one spike", "150 a second", "gap of 23 steps", "a spike at every step")
GAP = {"one spike": 0, "150 a second": 66, "gap of 23 steps": 23}
MOST = {"one spike": 1, "150 a second": 14, "gap of 23 steps": 40}     # spikes a carrier is given at most
AT, AFTER = 1100, 150           # the step of the reading, and the steps run after it
OUT_AT, OUT_AFTER, OUT_MOST = 320, 80, 3
PUSH = 1.15                     # an adversary pushes its pattern until the target would be at this many thresholds
NEVER_CAP, CAN_CAP, RANDOM, OUT_CAP, DELAYS, FREE_EVERY = 120, 160, 60, 60, 40, 6
ROOM = 1e-9
SHARED = {}


def lot(part):
    """The halves, by lot: of the neurons the senses touch (first demand) and of the outputs (output demand)."""
    first = json.loads((L.OUT / "lim-first-all.json").read_text())["results"]
    touched = np.array(sorted(r["neuron"] for r in first), dtype=np.int64)
    order = np.random.default_rng([20261210, 401]).permutation(len(touched))
    half = len(touched) // 2
    outputs = np.sort(L.OUTPUTS)
    order_out = np.random.default_rng([20261210, 402]).permutation(len(outputs))
    half_out = len(outputs) // 2
    if part == "development":
        return touched[order[:half]], outputs[order_out[:half_out]]
    return touched[order[half:]], outputs[order_out[half_out:]]


def ladder(cls, most=None):
    """For M = 1, 2, ... spikes of one carrier, the class's gap apart: the values the carrier has at the reading, in
    peaks, when the last spike arrives q steps before it, for the q at which that value is the largest the carrier
    has had so far. Proposition L3 builds its stimulus from these: a carrier's value then only rises up to the reading.

    Returns for each M the list of (q, value) allowed: value above the top of M - 1 spikes, and no earlier q higher."""
    key = ("ladder", cls, most or MOST[cls])
    if key not in SHARED:
        k = L.kernel()
        h = np.concatenate([[0.0], k["h"]]) / k["peak"]
        q = np.arange(1, 400)
        steps, below, total = [], 0.0, np.zeros(len(q))
        for m in range(most or MOST[cls]):
            total = total + h[q + GAP[cls] * m]
            top = int(total.argmax())
            running = np.maximum.accumulate(total[: top + 1])
            ok = (total[: top + 1] >= running) & (total[: top + 1] > below)
            steps.append((q[: top + 1][ok], total[: top + 1][ok]))
            below = float(total[top])
        SHARED[key] = steps
    return SHARED[key]


def realise(carriers, values, cls, at, most=None):
    """Forced spikes that give each carrier its value at step `at`, as nearly as whole steps allow, each carrier's own
    value rising up to `at` (the construction of Proposition L3). Returns the list of (step, neuron)."""
    k = L.kernel()
    steps = ladder(cls, most)
    top = float(steps[-1][1][-1])
    least = float(steps[0][1][0])
    forced = []
    for neuron, value in zip(carriers, values):
        if value < 0.5 * least:
            continue
        value = min(float(value), top)
        m = next(i for i, (_, v) in enumerate(steps) if v[-1] >= value - 1e-12)
        qs, vs = steps[m]
        q = int(qs[np.abs(vs - value).argmin()])
        for spike in range(m + 1):
            forced.append((int(at - k["delay"] - q - GAP[cls] * spike), int(neuron)))
    return forced


def top_of(cls, most=None):
    return float(ladder(cls, most)[-1][1][-1])


def tables():
    if "first" not in SHARED:
        SHARED["first"] = {r["neuron"]: r for r in json.loads((L.OUT / "lim-first-all.json").read_text())["results"]}
        SHARED["output"] = {r["neuron"]: r for r in json.loads((L.OUT / "lim-output.json").read_text())["results"]}
    return SHARED["first"], SHARED["output"]


def plan(part):
    first, output = tables()
    k = L.kernel()
    T = k["T"]
    touched, outputs = lot(part)
    st = L.setting("first")
    s = L.wiring()
    tasks = []
    counts = {}
    for cls in CLASSES:
        top = top_of(cls)
        never = [int(j) for j in touched if first[int(j)]["bound"][cls] <= 1.0 - ROOM and first[int(j)]["synapses"] * top >= PUSH * T][:NEVER_CAP]
        can = [int(j) for j in touched if first[int(j)]["lead"][cls] > 1.0 + ROOM][:CAN_CAP]
        counts[cls] = dict(never=len(never), can=len(can))
        for j in never:
            row = st["m"].getrow(int(st["place"][j]))
            excite, gain = st["cols"][row.indices[row.data > 0]], row.data[row.data > 0]
            tasks.append(dict(kind="all", demand="first", cls=cls, target=j, forced=realise(excite, np.full(len(excite), top), cls, AT)))
            cols, y, lead = L.programme("first", j, cls)
            tasks.append(dict(kind="programme", demand="first", cls=cls, target=j, forced=realise(cols, np.minimum(y * PUSH / max(lead, 1e-9), top), cls, AT)))
            # the most selective carriers: synapses onto the target over the most they put on any other neuron
            sub = st["mc"][:, row.indices[row.data > 0]].tocsc(copy=True)
            sub.data[sub.indices == int(st["place"][j])] = 0.0            # the target's own line does not count
            others = np.asarray(sub.maximum(0).max(axis=0).todense()).ravel()
            rank = np.argsort(-gain / (1.0 + others), kind="stable")
            need = np.searchsorted(np.cumsum(gain[rank]) * top, PUSH * T) + 1
            tasks.append(dict(kind="greedy", demand="first", cls=cls, target=j, forced=realise(excite[rank[:need]], np.full(min(need, len(rank)), top), cls, AT)))
        for j in can:
            cols, y, lead = L.programme("design", j, cls, shields=False)      # every neuron held, the sensory ones too
            if not lead > 1.0 + ROOM:
                counts[cls]["can_needs_shields"] = counts[cls].get("can_needs_shields", 0) + 1
                continue
            scale = (1.0 + (min(lead, 3.0) - 1.0) / 2.0) / lead
            tasks.append(dict(kind="timed", demand="first", cls=cls, target=j, lead=float(lead), forced=realise(cols, y * scale, cls, AT)))
    rng = np.random.default_rng([20261210, 403, 0 if part == "development" else 1])
    channels = [np.array(c["neurons"], dtype=np.int64) for c in L.DESCRIPTION["channels"]]
    delay, peak_at = k["delay"], k["at"]
    for kind in ("random-volley", "random-timed", "random-trains", "random-fast"):
        for _ in range(RANDOM):
            chosen = np.unique(np.concatenate([channels[c] for c in rng.choice(len(channels), size=int(rng.integers(1, 7)), replace=False)]))
            chosen = chosen[rng.random(len(chosen)) < rng.uniform(0.2, 1.0)]
            most = 2000 if kind in ("random-volley", "random-timed") else 400
            if len(chosen) > most:
                chosen = np.sort(rng.choice(chosen, size=most, replace=False))
            forced = []
            if kind == "random-volley":
                forced = [(AT - delay - peak_at, int(n)) for n in chosen]
            elif kind == "random-timed":
                forced = [(int(AT - delay - q), int(n)) for n, q in zip(chosen, rng.integers(1, peak_at + 1, len(chosen)))]
            else:
                low, high = (66, 180) if kind == "random-trains" else (23, 66)
                for n in chosen:
                    gap = int(rng.integers(low, high + 1))
                    forced += [(int(step), int(n)) for step in range(int(rng.integers(100, 100 + gap)), AT, gap)]
            tasks.append(dict(kind=kind, demand="first", cls="", target=-1, forced=forced))
    # the kind `programme` again with a delay of its own for every connection
    for cls in ("one spike", "150 a second"):
        for kind in ("all", "programme", "greedy"):
            again = [t for t in tasks if t["kind"] == kind and t["cls"] == cls][:DELAYS]
            tasks += [dict(t, kind="delays", was=kind) for t in again]
    # the output demand: trains forced on neurons that are not outputs
    so = L.setting("output")
    cls = "150 a second"
    top = top_of(cls, OUT_MOST)
    chosen = [int(j) for j in outputs if output[int(j)]["bound"][cls] <= 1.0 - ROOM and output[int(j)]["synapses"] > 0][:OUT_CAP]
    counts["output"] = dict(never=len(chosen))
    for j in chosen:
        row = so["m"].getrow(int(so["place"][j]))
        excite = so["cols"][row.indices[row.data > 0]]
        tasks.append(dict(kind="output-all", demand="output", cls=cls, target=j, forced=realise(excite, np.full(len(excite), top), cls, OUT_AT, OUT_MOST)))
        cols, y, lead = L.programme("output", j, cls)
        tasks.append(dict(kind="output-programme", demand="output", cls=cls, target=j, forced=realise(cols, np.minimum(y * 1.3 / max(lead, 1e-9), top), cls, OUT_AT, OUT_MOST)))
    for number, task in enumerate(tasks):
        task["number"] = number
    (L.OUT / f"lim-test-{part}-plan.json").write_text(json.dumps(dict(part=part, counts=counts, tasks=tasks)))
    kinds = {}
    for t in tasks:
        kinds[t["kind"]] = kinds.get(t["kind"], 0) + 1
    print(f"{part}: {len(tasks)} runs planned; {kinds}; populations {counts}")


def observed(steps, neurons):
    """The class a set of carrier spikes belongs to: the narrowest of ORDER that holds for every carrier."""
    if not len(steps):
        return "one spike"
    order = np.lexsort((steps, neurons))
    n, s = neurons[order], steps[order]
    same = n[1:] == n[:-1]
    if not same.any():
        return "one spike"
    least = int((s[1:] - s[:-1])[same].min())
    return "150 a second" if least >= 66 else "gap of 23 steps" if least >= 23 else "a spike at every step"


def setup():
    if "net" not in SHARED:
        s = L.wiring()
        SHARED.update(net=s["net"], is_sensory=s["is_sensory"], is_out=s["is_out"], muted=np.flatnonzero(~s["is_sensory"]),
                      nobody=np.empty(0, dtype=np.int64), no_rates=np.empty(0))
    return SHARED


def event(spikes, watched, carriers):
    """The first spike of a watched neuron: its step, who fired at that step, and the class of the carriers' spikes before it."""
    if not len(spikes):
        return -1, [], "one spike"
    steps, neurons = spikes[:, 0], spikes[:, 1]
    w = watched[neurons]
    at = int(steps[w].min()) if w.any() else -1
    who = sorted(int(x) for x in np.unique(neurons[w & (steps == at)])) if at >= 0 else []
    before = carriers[neurons] & ((steps < at) if at >= 0 else np.ones(len(steps), dtype=bool))
    return at, who, observed(steps[before], neurons[before])


def one(task):
    d = setup()
    net, rng = d["net"], np.random.default_rng(0)
    forced = [(int(a), int(b)) for a, b in task["forced"]]
    out = dict(number=task["number"], kind=task["kind"], demand=task["demand"], cls=task["cls"], target=task["target"], forced=len(forced))
    if "was" in task:
        out["was"] = task["was"]
    if "lead" in task:
        out["lead"] = task["lead"]
    started = time.time()
    if task["demand"] == "output":
        trial = run_trial(net, d["nobody"], d["no_rates"], (OUT_AT + OUT_AFTER) * net.parameters.step, rng, record=True, forced=forced)
        spikes = np.array(trial.spikes, dtype=np.int64).reshape(-1, 2)
        at, who, cls = event(spikes, d["is_out"], ~d["is_out"])
    else:
        length = (AT + AFTER) * net.parameters.step
        if task["kind"] == "delays":
            _, listed = run_delays(net, d["nobody"], d["no_rates"], length, rng, draw_delays(net, 1.5, 0), silenced=d["muted"], record=True, forced=forced)
        else:
            listed = run_trial(net, d["nobody"], d["no_rates"], length, rng, silenced=d["muted"], record=True, forced=forced).spikes
        spikes = np.array(listed, dtype=np.int64).reshape(-1, 2)
        at, who, cls = event(spikes, ~d["is_sensory"], d["is_sensory"])
        if task["kind"] != "delays" and at >= 0 and task["number"] % FREE_EVERY == 0:
            free = run_trial(net, d["nobody"], d["no_rates"], (at + 2) * net.parameters.step, rng, record=True, forced=forced).spikes
            free_at, free_who, _ = event(np.array(free, dtype=np.int64).reshape(-1, 2), ~d["is_sensory"], d["is_sensory"])
            out["free"] = [free_at, free_who[:20], len(free_who)]
    out.update(at=at, who=who[:20], many=len(who), seen=cls, spikes=int(len(spikes)),
               target_fired=bool(task["target"] >= 0 and len(spikes) and (spikes[:, 1] == task["target"]).any()), seconds=round(time.time() - started, 2))
    return out


def run(part, processes):
    stored = json.loads((L.OUT / f"lim-test-{part}-plan.json").read_text())
    target = L.OUT / f"lim-test-{part}-runs.json"
    if part == "test" and target.exists():
        raise SystemExit("the test part has been run; it is run once")
    setup()
    started = time.time()
    if processes > 1:
        with Pool(processes) as pool:
            results = pool.map(one, stored["tasks"], chunksize=4)
    else:
        results = [one(t) for t in stored["tasks"]]
    target.write_text(json.dumps(dict(part=part, counts=stored["counts"], runs=results)))
    print(f"{part}: {len(results)} runs, {time.time() - started:.0f} s")


def read(part):
    first, output = tables()
    stored = json.loads((L.OUT / f"lim-test-{part}-runs.json").read_text())
    runs = stored["runs"]
    print(f"{part}: {len(runs)} runs; populations {stored['counts']}")

    def never(table, neuron, cls):
        return neuron not in table or table[neuron]["bound"][cls] <= 1.0 - ROOM

    print("the first demand (muted runs): the first neuron to fire that is not sensory")
    judged = refuted = 0
    firsts = set()
    for kind in ("all", "programme", "greedy", "timed", "random-volley", "random-timed", "random-trains", "random-fast"):
        mine = [r for r in runs if r["kind"] == kind]
        one_first = [r for r in mine if r["many"] == 1]
        bad = [r for r in one_first if never(first, r["who"][0], r["seen"])]
        judged += len(one_first)
        refuted += len(bad)
        firsts |= {r["who"][0] for r in one_first}
        by_class = {c: sum(r["seen"] == c for r in one_first) for c in ORDER}
        line = f"   {kind:14s}: runs {len(mine)}; one neuron first {len(one_first)}; several at once {sum(r['many'] > 1 for r in mine)}; none {sum(r['many'] == 0 for r in mine)};" \
               f" FIRST NEURON HAS A CERTIFICATE: {len(bad)}; by the class the run was in {by_class}"
        if kind in ("all", "programme", "greedy"):
            line += f"; the target itself fired in {sum(r['target_fired'] for r in mine)}, and was the one first in {sum(r['many'] == 1 and r['who'][0] == r['target'] for r in mine)}"
        print(line)
    print(f"   in all: judged {judged}; refuted {refuted}; different first neurons {len(firsts)}")
    print("the edge from the other side (kind timed): is a neuron with a lead over 1 made the first?")
    for cls in CLASSES:
        mine = [r for r in runs if r["kind"] == "timed" and r["cls"] == cls]
        for low, high in ((1.0, 1.05), (1.05, 1.1), (1.1, 1.25), (1.25, 1e9)):
            part_ = [r for r in mine if low < r["lead"] <= high]
            won = sum(r["many"] == 1 and r["who"][0] == r["target"] for r in part_)
            tied = sum(r["many"] > 1 and r["target"] in r["who"] for r in part_)
            print(f"   {cls:16s} lead {low:g} to {high if high < 1e8 else 'any'}: runs {len(part_)}; the target alone first {won}; first with others {tied}; in the class asked {sum(r['seen'] == cls for r in part_)}")
        skipped = stored["counts"][cls].get("can_needs_shields", 0)
        print(f"   {cls:16s} left out because no lead is left when sensory neurons are held too and no carrier inhibits: {skipped}")
    pairs = [r for r in runs if "free" in r]
    same = sum(r["free"][0] == r["at"] and r["free"][1] == r["who"] for r in pairs)
    print(f"muted against free, the same stimulus: {len(pairs)} pairs; the same first step and the same neurons at it: {same}")
    mine = [r for r in runs if r["kind"] == "delays"]
    for cls in ("one spike", "150 a second"):
        for was in ("all", "programme", "greedy"):
            part_ = [r for r in mine if r["cls"] == cls and r.get("was") == was]
            won = [r for r in part_ if r["many"] == 1 and r["who"][0] == r["target"]]
            other = [r for r in part_ if r["many"] == 1 and r["who"][0] != r["target"] and never(first, r["who"][0], r["seen"])]
            bounds = sorted(first[r["target"]]["bound"][cls] for r in won)
            print(f"a delay of its own for every connection, kind {was}, {cls}: runs {len(part_)}; the target fired in {sum(r['target_fired'] for r in part_)};"
                  f" the target, which has a certificate, was the one first in {len(won)} (their certificates' values {np.round(bounds, 3).tolist()[:12]}); another neuron with a certificate was the one first in {len(other)}")
    print("the output demand (free runs, trains forced on neurons that are not outputs): the first output to fire")
    for kind in ("output-all", "output-programme"):
        mine = [r for r in runs if r["kind"] == kind]
        one_first = [r for r in mine if r["many"] == 1]
        bad = [r for r in one_first if never(output, r["who"][0], r["seen"])]
        print(f"   {kind:17s}: runs {len(mine)}; one output first {len(one_first)}; several at once {sum(r['many'] > 1 for r in mine)}; none {sum(r['many'] == 0 for r in mine)};"
              f" FIRST OUTPUT HAS A CERTIFICATE: {len(bad)}; by the class the run was in {({c: sum(r['seen'] == c for r in one_first) for c in ORDER})};"
              f" the target itself fired in {sum(r['target_fired'] for r in mine)}, and was the one first in {sum(r['many'] == 1 and r['who'][0] == r['target'] for r in mine)}")
    print(f"seconds of all runs: {sum(r['seconds'] for r in runs):.0f}")


def main():
    what, part = sys.argv[1], sys.argv[2]
    if what == "plan":
        plan(part)
    elif what == "run":
        run(part, int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    else:
        read(part)


if __name__ == "__main__":
    main()

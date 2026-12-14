"""Writes the source tables of the three figures of the main text that the older tables do not hold.

Reads stored results and the wiring only; nothing is solved or simulated. The examples are chosen by
stated rules, never by eye:

  Fig. 1  the single-spike sensory address nearest the medians of the 72 (synapses on the target, most
          on any other neuron, number of sensory neurons), each scaled by its interquartile range.
  Fig. 2  the dominated output neuron that the text names: the neuron of cell type CB0762 on the left
          side with the most excitatory sensory synapses, and its stored certificate at unbounded rates.
  Fig. 3  per-neuron values behind the means of Fig. 3(b) and the comparison of Fig. 3(d), read by the rules of
          ../antenna/extract.py; the synapse counts of the wiring diagram of Fig. 3(a).

usage: python -I extract_main_figures.py        (the project's .venv; needs pandas, pyarrow, scipy)
"""

from __future__ import annotations
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[3]

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
OUT = HERE / "source-data"
MAIN = Path(str(_REPO))
RUNS = MAIN / "data" / "fly-runs"
PROBE = RUNS / "search-2026-12-08" / "sync-probe"
THRESHOLD = 161.6277169204011


def write(name: str, rows: list[dict]) -> None:
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def main() -> None:
    ids = pd.read_csv(MAIN / "data/shiu-model/Completeness_783.csv", index_col=0).index.to_numpy()
    notes = pd.read_csv(MAIN / "data/flywire-annotations/Supplemental_file1_neuron_annotations.tsv", sep="\t", low_memory=False)
    notes = notes.drop_duplicates("root_id").set_index("root_id").reindex(ids)
    kind = notes["cell_type"].fillna(notes["hemibrain_type"]).fillna("").to_numpy().astype(str)
    side = notes["side"].fillna("").to_numpy().astype(str)
    superclass = notes["super_class"].fillna("").to_numpy().astype(str)
    nerve = notes["nerve"].fillna("").to_numpy().astype(str)
    count = len(ids)

    description = json.loads((RUNS / "stimuli_783.json").read_text())
    names = [c["name"] for c in description["channels"]]
    channels = [np.array(c["neurons"], dtype=np.int64) for c in description["channels"]]
    outputs = np.array(description["outputs"], dtype=np.int64)
    sensory = np.unique(np.concatenate(channels))
    assert len(outputs) == 1409 and len(sensory) == 5791 and count == 138639
    channel_of = np.full(count, -1)
    for place, members in enumerate(channels):
        channel_of[members] = place

    table = pd.read_parquet(MAIN / "data/shiu-model/Connectivity_783.parquet", columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    w = sparse.csr_matrix(
        (table["Excitatory x Connectivity"].to_numpy(float), (table["Postsynaptic_Index"].to_numpy(), table["Presynaptic_Index"].to_numpy())),
        shape=(count, count),
    )
    wc = w.tocsc()

    # ------------------------------------------------------------------ Fig. 1: the example address
    stored = json.loads((MAIN / "notes/control-polytope-2026-12-09/designs.json").read_text())
    order = np.array(stored["sensory"], dtype=np.int64)
    assert np.array_equal(order, sensory)
    is_output = np.zeros(count, dtype=bool)
    is_output[outputs] = True
    alone = [d for d in stored["designs"] if d["kind"] == "alone" and is_output[d["target"]]]
    assert len(alone) == 72
    measures = []
    for design in alone:
        members = order[np.array(design["columns"])]
        total = np.asarray(wc[:, members].sum(axis=1)).ravel()
        elsewhere = total.copy()
        elsewhere[design["target"]] = -np.inf
        elsewhere[members] = -np.inf
        measures.append((total[design["target"]], elsewhere.max(), len(members)))
    measures = np.array(measures, dtype=float)
    spread = np.percentile(measures, 75, axis=0) - np.percentile(measures, 25, axis=0)
    distance = (np.abs(measures - np.median(measures, axis=0)) / spread).sum(axis=1)
    chosen = alone[int(np.argmin(distance))]
    target = int(chosen["target"])
    members = order[np.array(chosen["columns"])]
    total = np.asarray(wc[:, members].sum(axis=1)).ravel()
    assert not (np.asarray(wc[:, members].sum(axis=0)).ravel() < 0).any(), "an inhibitory sensory neuron in the example"
    assert (total >= 0).all()
    from_target = np.asarray(wc[:, target].todense()).ravel()
    receiving = np.flatnonzero((total > 0) | (from_target != 0))
    receiving = receiving[np.argsort(-total[receiving], kind="stable")]
    assert receiving[0] == target and from_target[target] == 0
    runner = int(receiving[1])
    with_spike = total + np.maximum(from_target, 0)
    with_spike[target] = 0
    assert with_spike.max() < THRESHOLD, "the spike of the target could lift another neuron to threshold"
    print(f"Fig. 1 example: target {target} ({kind[target]}, {side[target]}), {len(members)} sensory neurons, "
          f"{total[target]:.0f} synapses on the target, {total[runner]:.0f} on the next neuron ({kind[runner]}), {int((total > 0).sum())} neurons receive any from the volley, "
          f"{int((from_target != 0).sum())} from the target (most with the volley added: {with_spike.max():.0f}); "
          f"medians of the 72: {np.median(measures, axis=0)}")
    write("volley_example.csv", [
        dict(neuron=int(i), root_id=int(ids[i]), cell_type=kind[i], side=side[i], super_class=superclass[i], synapses=int(total[i]), synapses_from_target=int(from_target[i]), is_target=int(i == target))
        for i in receiving
    ])
    write("volley_members.csv", [
        dict(neuron=int(i), root_id=int(ids[i]), sensory_class=names[channel_of[i]], nerve=nerve[i], side=side[i],
             synapses_on_target=int(w[target, i]), synapses_on_next=int(w[runner, i]))
        for i in members
    ])

    # ------------------------------------------------------------------ Fig. 2: status of every output neuron
    ceilings = {int(r["neuron"]): r for r in csv.DictReader((OUT / "outputs_ceilings.csv").open())}
    by_lead = {int(r["neuron"]): r for r in csv.DictReader((OUT / "certified_by_lead.csv").open())}
    volley_address = {int(d["target"]) for d in alone}
    train_address = {n for n, r in by_lead.items() if r["whole_run"] == "1"}
    assert len(train_address) == 154 and len(volley_address | train_address) == 159
    write("outputs_status.csv", [
        dict(neuron=int(i), root_id=int(ids[i]), cell_type=kind[i], side=side[i], super_class=superclass[i],
             sensory_synapses=float(ceilings[int(i)]["senses_supply"]), ceiling=float(ceilings[int(i)]["senses_ceiling"]),
             volley_address=int(int(i) in volley_address), train_address=int(int(i) in train_address))
        for i in outputs
    ])

    null = json.loads((HERE.parent / "controls/results/null-degree-summary.json").read_text())
    assert null["classes"] == ["one spike", "150 a second", "gap of 23 steps", "no bound"] and len(null["can_fire_first_by_draw"]) == 100
    write("limits_random_wiring.csv", [
        dict(draw=k + 1, **{c: v for c, v in zip(null["classes"], row)}) for k, row in enumerate(null["can_fire_first_by_draw"])
    ])
    reduced = json.loads((HERE.parent / "controls/results/cut5/lim-first-outputs.json").read_text())["results"]
    reduced_counts = {c: int(sum(r["lead"][c] > 1.0 for r in reduced)) for c in null["classes"]}
    write("limits_by_wiring.csv", [
        dict(rate_class=c, measured=m, reduced=reduced_counts[c]) for c, m in zip(null["classes"], null["published"])
    ])

    # ------------------------------------------------------------------ Fig. 2: the certificate of one dominated neuron
    limits = {r["neuron"]: r for r in json.loads((PROBE / "limit/lim-first-outputs.json").read_text())["results"]}
    left = [int(i) for i in np.flatnonzero((kind == "CB0762") & (side == "left") & is_output)]
    supply = {i: float(np.maximum(w[i, sensory].toarray(), 0).sum()) for i in left}
    j = max(left, key=supply.get)
    record = limits[j]
    rows_k, weights = record["lam"]["no bound"]
    assert record["lead"]["no bound"] <= 1.0 and supply[j] > 2 * THRESHOLD
    block = np.asarray(w[[j] + list(rows_k)][:, sensory].todense())
    cover = (np.array(weights)[:, None] * block[1:]).sum(axis=0)
    touched = np.flatnonzero((block != 0).any(axis=0))
    sign = np.sign(np.asarray(wc[:, sensory].sum(axis=0)).ravel())
    # Proposition 1 on signed counts: from every presynaptic neuron the combination receives at least as much
    # (for an inhibitory neuron: at most as many synapses, which is at least as much signed input)
    assert (cover[touched] >= block[0, touched] - 1e-6).all(), "the stored weights do not cover the neuron"
    print(f"Fig. 2 certificate: neuron {j} ({kind[j]}, {side[j]}), {supply[j]:.0f} excitatory sensory synapses; "
          + "; ".join(f"{kind[k]} {side[k]} weight {v:.4f}" for k, v in zip(rows_k, weights)) + f"; total weight {sum(weights):.4f}")
    write("certificate_example.csv", [
        dict(sensory_neuron=int(sensory[c]), sensory_class=names[channel_of[sensory[c]]], sign=int(sign[c]),
             onto_dominated=int(block[0, c]), **{f"onto_{kind[k]}": int(block[1 + m, c]) for m, k in enumerate(rows_k)}, cover=round(float(cover[c]), 6))
        for c in touched
    ])
    (OUT / "certificate_example.json").write_text(json.dumps(dict(
        dominated=dict(neuron=j, cell_type=kind[j], side=side[j], excitatory_sensory_synapses=supply[j]),
        others=[dict(neuron=int(k), cell_type=kind[k], side=side[k], weight=float(v)) for k, v in zip(rows_k, weights)],
        total_weight=float(sum(weights)),
    ), indent=1))

    # ------------------------------------------------------------------ Fig. 3: every output behind the mean
    sys.path.insert(0, str(HERE.parent / "antenna"))
    touch = json.loads((RUNS / "mechanism-2026-12-10/stroke-F-touch.json").read_text())

    def one(arm: str, lag: int) -> np.ndarray:
        parts = []
        for carrier in ("sound", "wind"):
            off = np.array([np.inf if v is None else v for v in touch["res"][f"{arm}|{carrier}|off"]], float)
            on = np.array([np.inf if v is None else v for v in touch["res"][f"{arm}|{carrier}|{lag}"]], float)
            with np.errstate(divide="ignore", invalid="ignore"):
                factor = np.log(np.where(np.isfinite(on), on, 1.165) / off)
            factor[~np.isfinite(off) | (off > 0.5)] = np.nan
            parts.append(factor)
        parts = np.array(parts)
        known = np.isfinite(parts)
        return np.where(known.any(0), np.nansum(np.where(known, parts, 0), 0) / np.maximum(known.sum(0), 1), np.nan)

    with np.errstate(invalid="ignore"):
        peak = np.nanmean([one("all", lag) for lag in (10, 20, 30)], 0)
    measured = np.isfinite(peak)
    raised = measured & (peak >= np.log(1.1))
    assert int(measured.sum()) == 19 and int(raised.sum()) == 15
    rows = []
    for arm, label in (("all", "intact"), ("two", "the two cells silenced"), ("others2", "the two strongest other inhibitors silenced")):
        for lag in touch["lags"]:
            values = one(arm, lag)
            for place in np.flatnonzero(measured):
                if np.isfinite(values[place]):
                    rows.append(dict(arm=label, lag_ms=lag, output=touch["outputs"][place], place=int(place), raised=int(raised[place]),
                                     factor=round(float(np.exp(values[place])), 4)))
    write("antenna_timecourse_outputs.csv", rows)

    # ------------------------------------------------------------------ Fig. 3: synapse counts of the circuit drawn
    bristles = channels[names.index("BM_Ant")]
    organ = np.unique(np.concatenate([channels[c] for c in range(len(names)) if names[c].startswith("JO")]))
    two = np.array([82551, 124165])
    assert list(kind[two]) == ["CB1231b", "CB1231b"] and list(side[two]) == ["left", "right"] and len(bristles) == 41
    closed = {"DNp19_L": 28018, "DNp55_R": 30134, "DNg106_R (a)": 57436, "DNg106_R (b)": 93554, "DNpe017_L": 95682}
    for label, neuron in closed.items():
        assert f"{kind[neuron]}_{side[neuron][0].upper()}" == label.split(" ")[0]
        assert abs(limits[neuron]["lead"]["150 a second"] - {"DNp19_L": 1.32, "DNp55_R": 1.10, "DNg106_R (a)": 1.32, "DNg106_R (b)": 1.27, "DNpe017_L": 1.13}[label]) < 0.006
    excite = lambda row, cols: int(np.maximum(w[row][:, cols].toarray(), 0).sum())
    rows = [dict(source="antennal bristles (excitatory)", target=f"CB1231b {side[c]}", synapses=excite(c, bristles)) for c in two]
    rows += [dict(source="Johnston's organ (excitatory)", target=f"CB1231b {side[c]}", synapses=excite(c, organ)) for c in two]
    organ_sign = np.sign(np.asarray(wc[:, organ].sum(axis=0)).ravel())
    print(f"Johnston's organ: {len(organ)} neurons, {int((organ_sign > 0).sum())} excitatory, {int((organ_sign < 0).sum())} inhibitory in the model, "
          f"{int((organ_sign == 0).sum())} with no synapse")
    for label, neuron in closed.items():
        rows.append(dict(source="the two CB1231b neurons", target=label, synapses=int(w[neuron][:, two].sum())))
        rows.append(dict(source="Johnston's organ (excitatory)", target=label, synapses=int(np.maximum(w[neuron, organ].toarray(), 0).sum())))
        rows.append(dict(source="all sensory neurons (excitatory)", target=label, synapses=int(np.maximum(w[neuron, sensory].toarray(), 0).sum())))
    write("antenna_circuit.csv", rows)

    (OUT / "anatomy_neurons.json").write_text(json.dumps(dict(
        fig1=dict(target=target, volley=[int(i) for i in members]),
        fig2=dict(dominated=j, others=[int(k) for k in rows_k]),
        fig3=dict(bristles=[int(i) for i in bristles], organ=[int(i) for i in organ], two=[int(i) for i in two], closed={k: int(v) for k, v in closed.items()}),
    )))
    print("anatomy_neurons.json written")


if __name__ == "__main__":
    main()

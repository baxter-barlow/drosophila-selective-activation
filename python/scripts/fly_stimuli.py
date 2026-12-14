"""Writes the stimulus sets for the comparison of the rate model with the spiking model.

Two files are written to the output folder:

- `stimuli_783.json`: the 212 sensory channels of FlyWire version 783 (non-visual sensory
  neurons grouped by cell type), every channel alone, and 100 pairs and 100 triples drawn
  with a fixed seed. 100 of the single channels, with the pairs and triples, are the 300
  stimuli of notes/pass-marks.md; 20 of each kind are set aside for fitting.
- `published_630.json`: the experiments of Shiu et al. 2024 used as positive controls, on
  version 630, with the neuron lists of the published notebook.

With `--pairs-draw N` it writes only `stimuli_783_pairsN.json`, a test set of new pairs.

Usage, from python/:
    ../.venv/bin/python -I scripts/fly_stimuli.py ../data/shiu-model ../data/flywire-annotations/Supplemental_file1_neuron_annotations.tsv ../data/fly-runs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RATE = 150.0
SEED = 783
SENSORY = ("sensory", "sensory_ascending")
OUTPUT = ("descending", "motor")


def version_783(model: Path, annotations: Path) -> dict[str, object]:
    neurons = pd.read_csv(model / "Completeness_783.csv", index_col=0).index
    position = pd.Series(np.arange(len(neurons)), index=neurons)
    table = pd.read_csv(annotations, sep="\t", low_memory=False).drop_duplicates("root_id")
    table = table[table["root_id"].isin(position.index)]
    sensory = table[table["super_class"].isin(SENSORY) & (table["cell_class"].astype("string").fillna("") != "visual") & table["cell_type"].notna()]
    channels = [
        {"name": str(name), "neurons": sorted(position.loc[group["root_id"]].tolist())}
        for name, group in sorted(sensory.groupby("cell_type"), key=lambda item: str(item[0]))
    ]
    outputs = sorted(position.loc[table[table["super_class"].isin(OUTPUT)]["root_id"]].tolist())

    rng = np.random.default_rng(SEED)
    count = len(channels)
    singles = [[int(c)] for c in rng.permutation(count)]
    pairs = [sorted(int(c) for c in rng.choice(count, size=2, replace=False)) for _ in range(100)]
    triples = [sorted(int(c) for c in rng.choice(count, size=3, replace=False)) for _ in range(100)]
    stimuli = []
    fit, test, extra = [], [], []
    for kind, groups in (("single", singles), ("pair", pairs), ("triple", triples)):
        for index, members in enumerate(groups):
            name = f"{kind}-{index:03d}"
            stimuli.append({"name": name, "kind": kind, "channels": members})
            if kind == "single" and index >= 100:
                extra.append(name)  # needed only as the parts of pairs
            elif index < 20:
                fit.append(name)
            else:
                test.append(name)
    return {
        "version": "783",
        "rate": RATE,
        "neurons": len(neurons),
        "channels": channels,
        "outputs": outputs,
        "stimuli": stimuli,
        "fit": fit,
        "test": test,
        "extra_singles": extra,
    }


def fresh_draw(full: dict[str, object], draw: int) -> dict[str, object]:
    """A new test set for trying a refinement: 80 of the single channels, 80 new pairs and 80 new triples.

    The single channels keep their names, so their spiking results are reused.
    """
    channels, stimuli = full["channels"], full["stimuli"]
    assert isinstance(channels, list) and isinstance(stimuli, list)
    rng = np.random.default_rng([SEED, draw])
    singles = [stimulus for stimulus in stimuli if stimulus["kind"] == "single"]
    chosen = [singles[int(i)]["name"] for i in rng.choice(len(singles), size=80, replace=False)]
    count = len(channels)
    new = []
    for kind, size in (("pair", 2), ("triple", 3)):
        for index in range(80):
            members = sorted(int(c) for c in rng.choice(count, size=size, replace=False))
            new.append({"name": f"{kind}-d{draw}-{index:03d}", "kind": kind, "channels": members})
    return {
        "version": full["version"],
        "rate": full["rate"],
        "neurons": full["neurons"],
        "channels": channels,
        "outputs": full["outputs"],
        "stimuli": singles + new,
        "fit": [],
        "test": chosen + [stimulus["name"] for stimulus in new],
        "extra_singles": [],
    }


def pairs_only(full: dict[str, object], draw: int, pairs: int) -> dict[str, object]:
    """A test set of new pairs only, for the confirming test of notes/pass-marks.md (mark 3c).

    No pair is repeated, and none is a pair of the main set or of the fresh draws 1 to 3.
    """
    channels, stimuli = full["channels"], full["stimuli"]
    assert isinstance(channels, list) and isinstance(stimuli, list)
    used = {tuple(stimulus["channels"]) for stimulus in stimuli if stimulus["kind"] == "pair"}
    for earlier in (1, 2, 3):
        drawn = fresh_draw(full, earlier)["stimuli"]
        assert isinstance(drawn, list)
        used |= {tuple(stimulus["channels"]) for stimulus in drawn if stimulus["kind"] == "pair"}
    rng = np.random.default_rng([SEED, draw])
    singles = [stimulus for stimulus in stimuli if stimulus["kind"] == "single"]
    new: list[dict[str, object]] = []
    while len(new) < pairs:
        members = tuple(sorted(int(c) for c in rng.choice(len(channels), size=2, replace=False)))
        if members in used:
            continue
        used.add(members)
        new.append({"name": f"pair-p{draw}-{len(new):03d}", "kind": "pair", "channels": list(members)})
    return {
        "version": full["version"],
        "rate": full["rate"],
        "neurons": full["neurons"],
        "channels": channels,
        "outputs": full["outputs"],
        "stimuli": singles + new,
        "fit": [],
        "test": [stimulus["name"] for stimulus in new],
        "extra_singles": [],
    }


def published_630(model: Path, ids_file: Path) -> dict[str, object]:
    neurons = pd.read_csv(model / "2023_03_23_completeness_630_final.csv", index_col=0).index
    position = pd.Series(np.arange(len(neurons)), index=neurons)
    ids = json.loads(ids_file.read_text())["ids"]

    def where(name: str) -> list[int]:
        return [int(i) for i in position.loc[ids[name]].tolist()]

    def stimulus(name: str, groups: list[tuple[str, float]], silenced: str | None = None) -> dict[str, object]:
        return {
            "name": name,
            "groups": [{"neurons": where(group), "rate": rate} for group, rate in groups],
            "silenced": where(silenced) if silenced else [],
        }

    return {
        "version": "630",
        "neurons": len(neurons),
        "readouts": {"MN9": where("id_mn9")[0], "aDN1": where("id_DN1_1")[0], "aBN1": where("id_aBN1")[0]},
        "stimuli": [
            stimulus("sugar-050", [("neu_sugar", 50.0)]),
            stimulus("sugar-100", [("neu_sugar", 100.0)]),
            stimulus("sugar-200", [("neu_sugar", 200.0)]),
            stimulus("sugar-100-bitter-100", [("neu_sugar", 100.0), ("neu_bitter", 100.0)]),
            stimulus("sugar-100-ir94e-100", [("neu_sugar", 100.0), ("neu_ir94e", 100.0)]),
            stimulus("water-200", [("neu_water", 200.0)]),
            stimulus("jon-all-150", [("neu_JON_all", 150.0)]),
            stimulus("jon-ce-150", [("neu_JON_CE", 150.0)]),
            stimulus("jon-f-150", [("neu_JON_F", 150.0)]),
            stimulus("jon-f-150-silenced", [("neu_JON_F", 150.0)], silenced="three_inhibitory"),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--draws", type=int, default=3, help="how many fresh test sets to write for refinements")
    parser.add_argument("--pairs-draw", type=int, default=0, help="write only a test set of new pairs, with this draw number")
    parser.add_argument("--pairs", type=int, default=240, help="how many pairs that test set has")
    arguments = parser.parse_args()
    arguments.out.mkdir(parents=True, exist_ok=True)

    full = version_783(arguments.model, arguments.annotations)
    if arguments.pairs_draw:
        target = arguments.out / f"stimuli_783_pairs{arguments.pairs_draw}.json"
        target.write_text(json.dumps(pairs_only(full, arguments.pairs_draw, arguments.pairs)) + "\n")
        print(f"{arguments.pairs} new pairs written to {target}")
        return
    (arguments.out / "stimuli_783.json").write_text(json.dumps(full) + "\n")
    channels = full["channels"]
    assert isinstance(channels, list)
    sizes = sorted(len(channel["neurons"]) for channel in channels)
    stimuli, fit, test, extra, outputs = full["stimuli"], full["fit"], full["test"], full["extra_singles"], full["outputs"]
    assert isinstance(stimuli, list) and isinstance(fit, list) and isinstance(test, list) and isinstance(extra, list) and isinstance(outputs, list)
    print(f"version 783: {len(channels)} channels (sizes {sizes[0]} to {sizes[-1]}, median {sizes[len(sizes) // 2]}), {len(outputs)} outputs")
    print(f"  stimuli {len(stimuli)}: fit {len(fit)}, test {len(test)}, extra singles {len(extra)}")

    for draw in range(1, arguments.draws + 1):
        (arguments.out / f"stimuli_783_draw{draw}.json").write_text(json.dumps(fresh_draw(full, draw)) + "\n")
    print(f"  {arguments.draws} fresh test sets of 240 written")

    published = published_630(arguments.model, Path(__file__).with_name("published_ids.json"))
    (arguments.out / "published_630.json").write_text(json.dumps(published) + "\n")
    listed = published["stimuli"]
    assert isinstance(listed, list)
    print(f"version 630: {len(listed)} published experiments; readouts {published['readouts']}")


if __name__ == "__main__":
    main()

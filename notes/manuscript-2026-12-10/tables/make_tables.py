"""Writes tables that attach FlyWire names to results that are already stored.

Nothing is simulated, optimized or solved here. The script reads stored result files,
the FlyWire annotation table and the neuron list of the published model, joins them on
the model's neuron index, and writes CSV files beside itself:

    sensory_volleys.csv        T1  every neuron with a designed single volley of sensory spikes
    outputs_census.csv         T2  the 1,409 output neurons under sensory stimulation
    dominated_pairs.csv        T3  the 135 output neurons dominated by one neuron
    train_sets.csv             T4  the 154 output neurons with a guaranteed spike-train stimulus
    celltype_addresses.csv     T5  the 518 output cell types and their addresses in whole cell types
    partner_volleys.csv        T6  the 362 output neurons of the first held-out set
    summary_modality_by_group.csv, summary_named_neurons.csv, checks.csv

It prints the summaries and the checks of the paper's totals. A total that does not
come out is printed as a MISMATCH and written to checks.csv; no table is changed to fit.

    python -I make_tables.py [path/to/data] [--examples]

The data folder is `data` of the main checkout (not in git). With --examples the three
worked examples are printed as well; only for these are rows of the connectome read,
and only the rows of the neurons that an example names.

The one pass over the model's connection file that every call makes reads two columns
(sender, sign) to learn each neuron's sign as the model assigns it; no matrix is built.
"""

from __future__ import annotations
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[3]

import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEFAULT_DATA = Path(str(_REPO / "data"))

PROBE_NOTES = REPO / "notes/search-2026-12-08/sync-probe"
DESIGNS = REPO / "notes/control-polytope-2026-12-09/designs.json"

LABELS = ("cell_type", "hemibrain_type", "super_class", "cell_class", "cell_sub_class", "side", "nerve", "top_nt", "synonyms")
SIGN_NAME = {1: "excitatory", -1: "inhibitory", 0: "none"}
THRESHOLD_SYNAPSES = 162
STEP_MS = 0.1

# The stimulus classes of the paper and the names the stored files give them.
CLASSES = (("one_spike", "one spike"), ("150hz", "150 a second"), ("2.3ms", "gap of 23 steps"), ("unrestricted", "no bound"))
PARTS = (("development", "development"), ("testA", "held-out A"), ("testB", "held-out B"))

CHECKS: list[dict[str, Any]] = []


def load(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def write(name: str, rows: list[dict[str, Any]]) -> None:
    header = list(rows[0])
    for row in rows:
        assert list(row) == header, f"{name}: rows with different columns"
    with (HERE / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{name}: {len(rows)} rows, {len(header)} columns")


def check(what: str, found: Any, expected: Any) -> None:
    ok = found == expected
    CHECKS.append({"check": what, "paper_or_record": expected, "from_tables": found, "agrees": "yes" if ok else "NO"})
    print(f"   {'ok      ' if ok else 'MISMATCH'}  {what}: {found} (expected {expected})")


def note(what: str, found: Any, remark: str) -> None:
    """A count that is recorded beside the checks because it must not be mistaken for one of the paper's totals."""
    CHECKS.append({"check": what, "paper_or_record": remark, "from_tables": found, "agrees": "note"})
    print(f"   note      {what}: {found} ({remark})")


def yes(flag: Any) -> str:
    return "yes" if flag else "no"


def tally(values: Iterable[str]) -> str:
    """'name:count; name:count', the most frequent first; an empty label is written '(none)'."""
    counts = Counter(value if value else "(none)" for value in values)
    return "; ".join(f"{name}:{count}" for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def untally(text: str) -> dict[str, int]:
    if not text:
        return {}
    pairs = (part.rsplit(":", 1) for part in text.split("; "))
    return {name: int(count) for name, count in pairs}


def whole(number: float) -> int:
    assert float(number) == int(number), number
    return int(number)


class Brain:
    """The model's neurons in the model's order, with what the annotation table says of each."""

    def __init__(self, data: Path) -> None:
        ids = pd.read_csv(data / "shiu-model/Completeness_783.csv", index_col=0).index
        table = pd.read_csv(data / "flywire-annotations/Supplemental_file1_neuron_annotations.tsv", sep="\t", low_memory=False)
        table = table.drop_duplicates("root_id").set_index("root_id").reindex(ids)
        self.count = len(ids)
        self.root_id = [str(identifier) for identifier in ids]
        self.label = {column: table[column].astype("string").fillna("").tolist() for column in LABELS}
        self.confidence = ["" if pd.isna(value) else f"{value:.3f}" for value in table["top_nt_conf"]]
        about = load(data / "fly-runs/stimuli_783.json")
        self.outputs = sorted(int(i) for i in about["outputs"])
        self.sensory = sorted({int(i) for channel in about["channels"] for i in channel["neurons"]})
        self.is_output = np.zeros(self.count, dtype=bool)
        self.is_output[self.outputs] = True
        self.is_sensory = np.zeros(self.count, dtype=bool)
        self.is_sensory[self.sensory] = True
        self.sign = self.model_signs(data / "shiu-model/Connectivity_783.parquet")

    def model_signs(self, connections: Path) -> np.ndarray:
        """+1, -1, or 0 for a neuron that sends nothing in the model: the sign column of the published model's file."""
        low = np.full(self.count, 2, dtype=np.int64)
        high = np.full(self.count, -2, dtype=np.int64)
        stored = pq.ParquetFile(connections)
        for group in range(stored.metadata.num_row_groups):
            part = stored.read_row_group(group, columns=["Presynaptic_Index", "Excitatory"])
            sender, sign = part.column(0).to_numpy(), part.column(1).to_numpy()
            np.minimum.at(low, sender, sign)
            np.maximum.at(high, sender, sign)
        sends = high >= low
        assert not (sends & (low != high)).any(), "a neuron with synapses of both signs"
        return np.where(sends, low, 0)

    def name(self, i: int, prefix: str = "", more: tuple[str, ...] = ()) -> dict[str, Any]:
        row = {f"{prefix}root_id": self.root_id[i], f"{prefix}model_index": i, f"{prefix}cell_type": self.label["cell_type"][i],
               f"{prefix}super_class": self.label["super_class"][i], f"{prefix}side": self.label["side"][i]}
        for column in more:
            row[f"{prefix}{column}"] = self.label[column][i]
        return row

    def sign_name(self, i: int) -> str:
        return SIGN_NAME[int(self.sign[i])]

    def stimulated(self, neurons: Iterable[int], prefix: str) -> dict[str, Any]:
        """Counts of a set of stimulated sensory neurons by what the annotation table gives: type, class, sub class, nerve."""
        neurons = [int(i) for i in neurons]
        return {
            f"{prefix}n_neurons": len(neurons),
            f"{prefix}n_cell_types": len({self.label["cell_type"][i] for i in neurons}),
            f"{prefix}n_inhibitory": sum(1 for i in neurons if self.sign[i] < 0),
            f"{prefix}cell_types": tally(self.label["cell_type"][i] for i in neurons),
            f"{prefix}cell_classes": tally(self.label["cell_class"][i] for i in neurons),
            f"{prefix}cell_sub_classes": tally(self.label["cell_sub_class"][i] for i in neurons),
            f"{prefix}nerves": tally(self.label["nerve"][i] for i in neurons),
            f"{prefix}super_classes": tally(self.label["super_class"][i] for i in neurons),
        }

    def typed(self, neurons: Iterable[int]) -> str:
        """'type(super class):count; ...' for a set of neurons; a neuron without a cell type is '(no cell type)'."""
        return tally(f"{self.label['cell_type'][i] or '(no cell type)'}({self.label['super_class'][i] or 'no super class'})" for i in neurons)

    def ids(self, neurons: Iterable[int]) -> str:
        return ";".join(self.root_id[int(i)] for i in neurons)


def output_group(cell_type: str, super_class: str, sub_class: str) -> str:
    """Descending neurons by the letters of the type name before its first digit; motor neurons by annotation sub class."""
    if super_class == "motor":
        return f"motor: {sub_class or '(no sub class)'}"
    if cell_type.startswith("oviDN"):
        return "oviDN"
    return re.split(r"\d", cell_type, maxsplit=1)[0] or "(no cell type)"


def ceiling_of(record: dict[str, Any]) -> float:
    """The ceiling as the record defines it (xw_ceiling.py): the program's value where a strict lead exists, else 0."""
    return float(record["weak"]) if record["strict"] > 0.5 * record["weak"] and record["weak"] > 0 else 0.0


# ---------------------------------------------------------------------------------------
# Stored results
# ---------------------------------------------------------------------------------------


class Stored:
    def __init__(self, data: Path, brain: Brain) -> None:
        runs = data / "fly-runs"
        probe = runs / "search-2026-12-08/sync-probe"
        self.runs = runs
        ceilings = load(probe / "frame/xw-ceiling.json")
        self.threshold = float(ceilings["T"])
        self.boxes = ceilings["boxes"]
        self.senses = {r["neuron"]: r for r in ceilings["senses"]}
        self.partners = {r["neuron"]: r for r in ceilings["partners"]}
        self.first = {r["neuron"]: r for r in load(probe / "limit/lim-first-outputs.json")["results"]}
        self.first_all = {r["neuron"]: r for r in load(probe / "limit/lim-first-all.json")["results"]}
        self.built = {r["neuron"]: r["lead"] for r in load(probe / "limit/lim-design-outputs.json")}
        self.train_sets = {r["neuron"]: r for r in load(probe / "limit/lim-proved-senses.json")}
        self.train_checked = {r["neuron"]: r for r in load(probe / "limit/lim-proved-senses-exact.json")}
        tolerant = load(probe / "limit/lim-robust.json")
        self.tolerant = {level: {r["neuron"]: r for r in tolerant[level] if r["found"]} for level in ("0.10", "0.20")}
        self.partner_test = {r["output"]: r for r in load(probe / "contrast/xa-test-testA.json")}
        self.partner_sets = {r["output"]: r for r in load(probe / "contrast/xa-robust-testA.json")}
        self.types = {part: load(runs / f"method-2026-12-09/types-test-{part}.json") for part, _ in PARTS}
        designs = load(DESIGNS)
        assert [int(i) for i in designs["sensory"]] == brain.sensory, "the designs' list of sensory neurons is not the model's"
        self.designs = {d["target"]: d for d in designs["designs"]}
        self.design_runs = {(r["kind"], r["target"], r["k"]): r for r in load(runs / "control-polytope-2026-12-09/runs.json")}
        # Stimuli that were built on the simulation grid and run by the referee of section 4f (its folder is in the repository).
        referee = PROBE_NOTES / "lim-referee"
        self.shielded: dict[str, set[int]] = {}
        for name in ("j2_stimuli.json", "k2_stimuli.json"):
            for entry in load(referee / name):
                assert entry["verified"]
                self.shielded.setdefault(entry["cls"], set()).add(int(entry["output"]))
        self.not_on_grid: dict[str, set[int]] = {}
        self.referee_runs: dict[str, str] = {}
        for log in ("e_primal-24.log", "e_primal-25.log"):
            for line in (referee / log).read_text().splitlines():
                found = re.match(r"\s+(one spike|150 a second|gap of 23 steps|a spike at every step)\s*: outputs with a stored design lead over 1.*NOT found on the grid: \d+ \[(.*)\]\s*$", line)
                if found:
                    self.not_on_grid[found.group(1)] = {int(x) for x in re.findall(r"\((\d+),", found.group(2))}
                if "run in run_trial, the target the first alone" in line:
                    for stored_class, reading in re.findall(r"'([^']+)': '(\d+ of \d+)'", line):
                        if reading.split(" of ")[1] != "20":          # 20 of 20 is a sample by lot, not the whole class
                            self.referee_runs[stored_class] = reading

    def dominated(self, neuron: int) -> bool:
        record = self.first.get(neuron)
        return record is not None and record["bound"]["no bound"] <= 1.0

    def mixture(self, neuron: int) -> tuple[list[int], list[float]]:
        members, weights = self.first[neuron]["lam"]["no bound"]
        return [int(k) for k in members], [float(x) for x in weights]

    def can_first(self, neuron: int, stored_class: str) -> bool:
        record = self.first.get(neuron)
        return record is not None and record["lead"][stored_class] > 1.0

    def train_level(self, neuron: int) -> str:
        checked = self.train_checked.get(neuron)
        if not (checked and checked["ok"]):
            return "none"
        if neuron in self.tolerant["0.20"]:
            return "within 20%"
        if neuron in self.tolerant["0.10"]:
            return "within 10%"
        return "measured connectome only"

    def first_stimulus(self, neuron: int, stored_class: str) -> str:
        """Was a stimulus built on the simulation grid and run, with the neuron the first to fire? From the stored
        leads of the construction and the referee's files; '' if the neuron cannot fire first in the class."""
        if not self.can_first(neuron, stored_class):
            return ""
        if self.built.get(neuron, {}).get(stored_class, 0.0) > 1.0 and neuron not in self.not_on_grid.get(stored_class, set()):
            return "simulated (excitatory sensory neurons only)"
        if neuron in self.shielded.get(stored_class, set()):
            return "simulated (with inhibitory sensory neurons)"
        if stored_class == "gap of 23 steps" and self.first_stimulus(neuron, "150 a second").startswith("simulated"):
            return "simulated (its 150 Hz stimulus, which is of this class)"
        return "not built"

    def type_status(self, entry: dict[str, Any]) -> str:
        exact = entry["units"]["types"]["exact"]
        if exact["found"]:
            if not exact["runs"]["plain"]["exact"]:
                return "address found, not selective in simulation"
            if exact["runs"]["sending"]["others"] == 0:
                return "address, selective with all synapses intact"
            return "address, selective only with the target type's output synapses removed"
        if exact["relaxed"]:
            return "relaxation feasible, no address exists" if exact.get("ended") == 2 else "relaxation feasible, search out of time"
        return "relaxation infeasible"

    def partner_status(self, output: int) -> str:
        level = self.partner_test[output]["levels"][2]
        if level["found"]:
            if not level["exact"]:
                return "volley found, not selective in simulation"
            if level["free_others"] == 0:
                return "selective with all synapses intact"
            return "selective only with the target's output synapses removed"
        return "relaxation feasible, no volley found" if level["relaxed"] else "relaxation infeasible"


# ---------------------------------------------------------------------------------------
# The tables
# ---------------------------------------------------------------------------------------


def sensory_volleys(brain: Brain, stored: Stored) -> list[dict[str, Any]]:
    """T1. Every neuron for which the single-volley program gave a volley (designs.json: 'alone' and 'first step')."""
    rows = []
    for target, design in stored.designs.items():
        if design["kind"] not in ("alone", "first step"):
            continue
        stronger = design["kind"] == "alone"
        members = [brain.sensory[column] for column in design["columns"]]
        assert len(members) == design["spikes"] and not brain.is_sensory[target]
        run = stored.design_runs[("exact", target, 0)]
        spikes = [(int(step), int(neuron)) for step, neuron in run["spikes"]]
        kept_all = run["count"] == len(spikes)
        own = [step for step, neuron in spikes if neuron == target]
        first_alone = bool(own) and not any(neuron != target and step <= own[0] + 18 for step, neuron in spikes)
        row = brain.name(target, more=("top_nt",))
        row.update({
            "model_sign": brain.sign_name(target),
            "is_output_neuron": yes(brain.is_output[target]),
            "volley_condition": "stronger (bounds the target's own spike)" if stronger else "first only",
            "output_with_address": yes(stronger and brain.is_output[target]),
            "output_first_only": yes(not stronger and brain.is_output[target]),
            "sensory_supply": whole(stored.first_all[target]["synapses"]),
            "n_excitatory_sensory_partners": stored.first_all[target]["carriers"],
        })
        row.update(brain.stimulated(members, "volley_"))
        assert row["volley_n_cell_types"] == design["channels"]
        row.update({
            "volley_synapses_on_target": THRESHOLD_SYNAPSES + whole(design["slack"]),
            "design_margin": whole(design["margin"]),
            "sim_target_spikes": len(own) if kept_all else "",
            "sim_other_neurons_spiking": len({neuron for _, neuron in spikes if neuron != target}) if kept_all else "more than kept",
            "sim_target_first": yes(first_alone),
            "sim_only_the_target_spikes": yes(run["count"] == 1 and len(own) == 1 and run["set_wrong"] == 0),
            "volley_root_ids": brain.ids(members),
        })
        rows.append(row)
    rows.sort(key=lambda r: (r["is_output_neuron"] != "yes", r["volley_condition"] != "stronger (bounds the target's own spike)", r["cell_type"], r["side"], r["root_id"]))
    return rows


def type_table(brain: Brain, stored: Stored) -> list[dict[str, Any]]:
    """T5. All 518 output cell types: the address in whole cell types, or why there is none (types-test-*.json)."""
    rows = []
    for part, part_name in PARTS:
        for entry in stored.types[part]:
            members = [int(m) for m in entry["members"]]
            exact, margin = entry["units"]["types"]["exact"], entry["units"]["types"]["room"]
            found = bool(exact["found"])
            made = [int(i) for i in exact["made"]] if found else []
            if found:
                assert sorted({brain.label["cell_type"][i] for i in made}) == sorted(exact["names"])
            sending = exact["runs"]["sending"] if found else {}
            by_type: dict[str, list[int]] = {}
            for i in made:
                by_type.setdefault(brain.label["cell_type"][i], []).append(i)
            type_classes = {name: "/".join(sorted({brain.label["super_class"][i] or "no super class" for i in group})) for name, group in by_type.items()}
            rows.append({
                "cell_type": entry["type"],
                "n_neurons": len(members),
                "split": part_name,
                "super_class": "/".join(sorted({brain.label["super_class"][m] for m in members})),
                "sides": tally(brain.label["side"][m] for m in members),
                "model_signs": tally(brain.sign_name(m) for m in members),
                "top_nt": tally(brain.label["top_nt"][m] for m in members),
                "status": stored.type_status(entry),
                "has_address": yes(found),
                "address_n_cell_types": exact["units"] if found else "",
                "address_n_neurons": len(made) if found else "",
                "address_cell_types": "; ".join(f"{name}({type_classes[name]}):{len(by_type[name])}" for name in sorted(by_type)) if found else "",
                "address_super_classes_by_type": tally(type_classes.values()) if found else "",
                "address_super_classes_by_neuron": tally(brain.label["super_class"][i] for i in made) if found else "",
                "address_includes_ascending_type": yes(any("ascending" in value.split("/") for value in type_classes.values())) if found else "",
                "address_includes_sensory_neuron": yes(exact["sensory_made"] > 0) if found else "",
                "least_synapses_on_a_target_neuron": whole(exact["on_members"]) if found else "",
                "most_synapses_on_any_other_neuron": whole(exact["most_elsewhere"]) if found else "",
                "selective_with_output_synapses_removed": yes(exact["runs"]["plain"]["exact"]) if found else "",
                "intact_other_neurons_spiking": sending.get("others", ""),
                "intact_other_output_neurons_spiking": sending.get("other_outputs", ""),
                "intact_target_neurons_spiking": sending.get("fired", ""),
                "intact_all_targets_spike_and_nothing_else": yes(sending["exact"]) if found else "",
                "address_with_margin_exists": yes(margin["found"]),
                "address_in_single_neurons_exists": yes(entry["units"]["neurons"]["exact"]["found"]),
                "address_in_sensory_types_exists": yes(entry["units"]["senses"]["exact"]["found"]),
                "target_root_ids": brain.ids(members),
            })
    rows.sort(key=lambda r: r["cell_type"])
    return rows


def partner_table(brain: Brain, stored: Stored) -> list[dict[str, Any]]:
    """T6. The 362 output neurons of the first held-out set: a volley in the neuron's own presynaptic partners."""
    rows = []
    for output, tested in stored.partner_test.items():
        level = tested["levels"][2]
        again = stored.partner_sets[output]["levels"]
        found = bool(level["found"])
        picked = [int(i) for i in again["exact"]["picked"]] if again["exact"]["found"] else []
        same = found and again["exact"]["found"] and (
            len(picked) == level["made"] and again["exact"]["on_target"] == level["on_target"] and again["exact"]["most_elsewhere"] == level["most_elsewhere"]
            and int(brain.is_sensory[picked].sum()) == level["sensory_made"])
        row = brain.name(output, more=("top_nt",))
        row.update({
            "model_sign": brain.sign_name(output),
            "status": stored.partner_status(output),
            "partners_offered": level["actuators_offered"],
            "volley_n_neurons": level["made"] if found else "",
            "volley_n_sensory_neurons": level["sensory_made"] if found else "",
            "volley_synapses_on_target": whole(level["on_target"]) if found else "",
            "most_synapses_on_any_other_neuron": whole(level["most_elsewhere"]) if found else "",
            "intact_other_neurons_spiking": level["free_others"] if found else "",
            "intact_other_output_neurons_spiking": level["free_other_outputs"] if found else "",
            "partner_cell_types": brain.typed(picked) if found else "",
            "partner_super_classes": tally(brain.label["super_class"][i] or "no super class" for i in picked) if found else "",
            "partner_identities_match_tested_volley": yes(same) if found else "",
            "selective_from_sensory_partners_only": yes(tested["levels"][0]["exact"]),
            "volley_with_margin_of_one_tenth_n_neurons": len(again["margin10"]["picked"]) if again["margin10"]["found"] else "",
            "partner_root_ids": brain.ids(picked) if found else "",
        })
        rows.append(row)
    rows.sort(key=lambda r: (r["cell_type"], r["side"], r["root_id"]))
    return rows


def census(brain: Brain, stored: Stored, types: list[dict[str, Any]], partners: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """T2. One row for each output neuron."""
    of_type = {row["cell_type"]: row for row in types}
    of_partner = {int(row["model_index"]): row for row in partners}
    design_words = {"alone": "address (bounds the target's own spike)", "first step": "first only", "impossible": "none exists (certificate)",
                    "undecided": "none found (relaxation feasible, integer program infeasible)"}
    rows = []
    for neuron in brain.outputs:
        senses, partner = stored.senses[neuron], stored.partners[neuron]
        first = stored.first.get(neuron)
        supply = whole(senses["supply"])
        assert (first is None) == (supply == 0) and (first is None or first["synapses"] == senses["supply"])
        ceiling = ceiling_of(senses)
        dominated = stored.dominated(neuron)
        assert dominated == (supply > 0 and ceiling == 0.0)
        members = stored.mixture(neuron)[0] if dominated else []
        design = stored.designs.get(neuron)
        row = brain.name(neuron, more=("hemibrain_type", "cell_class", "cell_sub_class", "nerve", "top_nt"))
        cell_type = row["cell_type"]
        row.update({
            "top_nt_conf": brain.confidence[neuron],
            "model_sign": brain.sign_name(neuron),
            "output_group": output_group(cell_type, row["super_class"], row["cell_sub_class"]),
            "cell_type_n_neurons": of_type[cell_type]["n_neurons"],
            "split": of_type[cell_type]["split"],
            "sensory_supply": supply,
            "n_excitatory_sensory_partners": senses["carriers"],
            "supply_at_least_162": yes(supply >= THRESHOLD_SYNAPSES),
            "ceiling": round(ceiling, 6),
            "dominated": "yes" if dominated else ("no" if supply > 0 else "no sensory input"),
            "dominating_mixture_size": len(members) if dominated else "",
            "dominated_by_one_neuron": yes(len(members) == 1) if dominated else "",
            "ceiling_dual_mixture_size": senses["mixture"] if supply > 0 else "",
        })
        for short, stored_class in CLASSES:
            if short != "unrestricted":
                row[f"lead_{short}"] = round(first["lead"][stored_class], 4) if first else 0.0
        for short, stored_class in CLASSES:
            row[f"can_fire_first_{short}"] = yes(stored.can_first(neuron, stored_class))
        for short, stored_class in CLASSES:
            if short != "unrestricted":
                row[f"first_stimulus_{short}"] = stored.first_stimulus(neuron, stored_class)
        row.update({
            "single_volley_design": design_words[design["kind"]] if design else "",
            "has_single_volley_address": yes(design is not None and design["kind"] == "alone"),
            "train_guarantee": stored.train_level(neuron),
            "n_partners": partner["partners"],
            "partner_supply": whole(partner["supply"]),
            "partner_ceiling": round(ceiling_of(partner), 6),
            "celltype_address_status": of_type[cell_type]["status"],
            "partner_volley_status": of_partner[neuron]["status"] if neuron in of_partner else "",
        })
        rows.append(row)
    rows.sort(key=lambda r: (r["cell_type"], r["side"], r["root_id"]))
    return rows


def dominated_pairs(brain: Brain, stored: Stored) -> list[dict[str, Any]]:
    """T3. Output neurons whose stored certificate for unrestricted stimulation names one neuron."""
    rows = []
    for neuron in brain.outputs:
        if not stored.dominated(neuron):
            continue
        members, weights = stored.mixture(neuron)
        if len(members) != 1:
            continue
        other, weight = members[0], weights[0]
        tie = "no bound" in stored.first[neuron]["exact"]
        assert tie == (weight == 1.0) and other != neuron and not brain.is_sensory[other]
        same_type = bool(brain.label["cell_type"][neuron]) and brain.label["cell_type"][neuron] == brain.label["cell_type"][other]
        sides = (brain.label["side"][neuron], brain.label["side"][other])
        if same_type and sides[0] == sides[1]:
            relation = "same cell type, same side"
        elif same_type and set(sides) == {"left", "right"}:
            relation = "contralateral homolog"
        elif same_type:
            relation = "same cell type, side not left or right"
        elif brain.is_output[other]:
            relation = "another output neuron of a different type"
        else:
            relation = "not an output neuron"
        row = brain.name(neuron, "target_")
        row["target_sensory_supply"] = whole(stored.first[neuron]["synapses"])
        row.update(brain.name(other, "dominating_"))
        row.update({
            "dominating_is_output_neuron": yes(brain.is_output[other]),
            "dominating_sensory_supply": whole(stored.first_all[other]["synapses"]),
            "dominating_is_itself_dominated": yes(stored.first_all[other]["bound"]["no bound"] <= 1.0),
            "relation": relation,
            "certificate_weight": round(weight, 6),
            "certificate": "equality in at least one sensory neuron (weight 1)" if tie else "slack in every sensory neuron (weight below 1)",
        })
        rows.append(row)
    rows.sort(key=lambda r: (-r["target_sensory_supply"], r["target_cell_type"], r["target_root_id"]))
    return rows


def rates(gaps: list[int]) -> str:
    """'6.6 ms (151.5 Hz):4; ...' for the intervals of regular trains given in steps of 0.1 ms."""
    counts = Counter(gaps)
    return "; ".join(f"{gap * STEP_MS:.1f} ms ({1000.0 / (gap * STEP_MS):.1f} Hz):{counts[gap]}" for gap in sorted(counts))


def train_sets(brain: Brain, stored: Stored) -> list[dict[str, Any]]:
    """T4. The output neurons with a set of regular sensory trains whose conditions hold in 50-digit arithmetic."""
    rows = []
    for neuron, checked in stored.train_checked.items():
        if not checked["ok"]:
            continue
        found = stored.train_sets[neuron]
        members = [int(i) for i in found["neurons"]]
        gaps = [int(g) for g in found.get("gaps", [66] * len(members))]
        inhibitory = sum(1 for i in members if brain.sign[i] < 0)
        assert brain.is_output[neuron] and all(brain.is_sensory[i] for i in members)
        assert inhibitory == checked["shield"] and len(members) == checked["size"] and checked["out_sign"] == (brain.sign[neuron] or 1)
        row = brain.name(neuron, more=("top_nt",))
        row.update({
            "model_sign": brain.sign_name(neuron),
            "output_group": output_group(row["cell_type"], row["super_class"], brain.label["cell_sub_class"][neuron]),
            "guarantee": stored.train_level(neuron),
            "lead_150hz": round(found["lead"], 4),
        })
        row.update(brain.stimulated(members, "set_"))
        row.update({
            "set_includes_inhibitory_sensory_neuron": yes(inhibitory > 0),
            "set_rates": rates(gaps),
            "all_trains_at_6.6_ms": yes(all(gap == 66 for gap in gaps)),
            "spikes_per_train_until_target_is_guaranteed_above_threshold": checked["need"],
            "least_input_to_target_in_thresholds": round(checked["reading"], 4),
            "largest_excitatory_input_to_target_in_thresholds": round(checked["drive"], 4),
            "largest_input_to_another_neuron_in_thresholds": round(checked["load"], 4),
            "most_loaded_other_neuron_cell_type": brain.label["cell_type"][checked["load_neuron"]] if checked["load_neuron"] is not None else "",
        })
        for level, word in (("0.10", "10pct"), ("0.20", "20pct")):
            tolerant = stored.tolerant[level].get(neuron)
            row[f"set_within_{word}_n_neurons"] = len(tolerant["neurons"]) if tolerant else ""
            row[f"set_within_{word}_cell_types"] = tally(brain.label["cell_type"][i] for i in tolerant["neurons"]) if tolerant else ""
        row["set_root_ids"] = brain.ids(members)
        rows.append(row)
    rows.sort(key=lambda r: (r["cell_type"], r["side"], r["root_id"]))
    return rows


# ---------------------------------------------------------------------------------------
# Summaries, computed from the tables
# ---------------------------------------------------------------------------------------


def modality_by_group(brain: Brain, volleys: list[dict[str, Any]], trains: list[dict[str, Any]], outputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    group_of = {row["root_id"]: row["output_group"] for row in outputs}
    sources = (
        ("single volley, address (72)", [(group_of[r["root_id"]], untally(r["volley_cell_classes"])) for r in volleys if r["output_with_address"] == "yes"]),
        ("single volley, first only (5)", [(group_of[r["root_id"]], untally(r["volley_cell_classes"])) for r in volleys if r["output_first_only"] == "yes"]),
        ("guaranteed trains (154)", [(r["output_group"], untally(r["set_cell_classes"])) for r in trains]),
    )
    rows = []
    for source, sets in sources:
        classes = sorted({name for _, counts in sets for name in counts})
        for group in sorted({g for g, _ in sets}) + ["all"]:
            mine = [counts for g, counts in sets if group in (g, "all")]
            for name in classes:
                largest = sum(1 for counts in mine if counts and sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0] == name)
                rows.append({"stimulus": source, "output_group": group, "n_targets": len(mine), "sensory_cell_class": name,
                             "targets_with_a_neuron_of_the_class": sum(1 for counts in mine if counts.get(name)),
                             "targets_where_the_class_has_most_neurons": largest,
                             "stimulated_neurons_of_the_class": sum(counts.get(name, 0) for counts in mine)})
    return rows


def print_modalities(rows: list[dict[str, Any]]) -> None:
    for source in dict.fromkeys(row["stimulus"] for row in rows):
        mine = [row for row in rows if row["stimulus"] == source]
        classes = list(dict.fromkeys(row["sensory_cell_class"] for row in mine))
        print(f"\n{source}: targets whose stimulus holds a neuron of each sensory cell class / targets where that class has the most neurons / stimulated neurons")
        print("   " + f"{'output group':38s} {'n':>4s}  " + "  ".join(f"{name[:15]:>15s}" for name in classes))
        for group in dict.fromkeys(row["output_group"] for row in mine):
            cells = {row["sensory_cell_class"]: row for row in mine if row["output_group"] == group}
            n = next(iter(cells.values()))["n_targets"]
            print("   " + f"{group:38s} {n:4d}  " + "  ".join(
                f"{cells[name]['targets_with_a_neuron_of_the_class']:>4d}/{cells[name]['targets_where_the_class_has_most_neurons']:>3d}/{cells[name]['stimulated_neurons_of_the_class']:>5d}" for name in classes))


NAMED = (
    ("giant fiber", ("DNp01", "Giant Fiber", "GF")),
    ("DNp09", ("DNp09",)),
    ("moonwalker descending neuron", ("MDN", "moonwalker")),
    ("antennal grooming descending neuron", ("aDN", "aDN1", "aDN2")),
    ("oviposition descending neuron", ("oviDN", "oviDNa", "oviDNb", "oviDNa_a", "oviDNa_b")),
    ("DNa01", ("DNa01",)),
    ("DNa02", ("DNa02",)),
    ("DNp07", ("DNp07",)),
    ("DNp10", ("DNp10",)),
    ("proboscis motor neuron MN9", ("MN9",)),
)


def named_neurons(brain: Brain, outputs: list[dict[str, Any]], trains: list[dict[str, Any]], volleys: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Where named output neurons fall. A name is matched only if it is exactly the cell_type or the hemibrain_type of an
    output neuron; nothing is matched by resemblance. For each searched name the neurons of the whole model whose
    `synonyms` entry holds it as a word are noted as well, whatever they are. The proboscis motor neurons are the
    output neurons whose annotation sub class is proboscis_motor_neuron. One row for each neuron found, and one row
    for each question that lists the names that matched nothing."""
    train_of = {row["root_id"]: row for row in trains}
    volley_of = {row["root_id"]: row for row in volleys}
    by_root = {row["root_id"]: row for row in outputs}
    blank = {"cell_type": "", "hemibrain_type": "", "side": "", "root_id": "", "super_class": "", "top_nt": "", "model_sign": "", "sensory_supply": "",
             "ceiling": "", "dominated": "", "dominating_mixture_size": "", "can_fire_first_in": "", "single_volley": "", "single_volley_cell_types": "",
             "train_guarantee": "", "train_set_cell_types": "", "celltype_address_status": "", "split": "", "partner_volley_status": ""}

    def found(asked: str, searched: str, matched: str, row: dict[str, Any]) -> dict[str, Any]:
        classes = [short for short, _ in CLASSES if row[f"can_fire_first_{short}"] == "yes"]
        train, volley = train_of.get(row["root_id"]), volley_of.get(row["root_id"])
        return {
            "asked_for": asked, "names_searched": searched, "matched_by": matched,
            "cell_type": row["cell_type"], "hemibrain_type": row["hemibrain_type"], "side": row["side"], "root_id": row["root_id"],
            "super_class": row["super_class"], "top_nt": row["top_nt"], "model_sign": row["model_sign"],
            "sensory_supply": row["sensory_supply"], "ceiling": row["ceiling"], "dominated": row["dominated"],
            "dominating_mixture_size": row["dominating_mixture_size"],
            "can_fire_first_in": ", ".join(classes) if classes else "no class",
            "single_volley": row["single_volley_design"] or "none (fewer than 162 sensory synapses)",
            "single_volley_cell_types": volley["volley_cell_types"] if volley else "",
            "train_guarantee": row["train_guarantee"],
            "train_set_cell_types": train["set_cell_types"] if train else "",
            "celltype_address_status": row["celltype_address_status"],
            "split": row["split"],
            "partner_volley_status": row["partner_volley_status"],
            "names_without_match": "", "name_in_synonyms_of": "",
        }

    rows = []
    for asked, names in NAMED:
        ways: dict[str, list[str]] = {}
        unmatched, in_synonyms = [], []
        for searched in names:
            hits = [(row["root_id"], f"{column} = {searched}") for column in ("cell_type", "hemibrain_type") for row in outputs if row[column] == searched]
            for root, way in hits:
                ways.setdefault(root, []).append(way)
            if not hits:
                unmatched.append(searched)
            word = re.compile(rf"(?<![A-Za-z0-9]){re.escape(searched)}(?![A-Za-z0-9])", re.IGNORECASE)
            holders = [i for i in range(brain.count) if brain.label["synonyms"][i] and word.search(brain.label["synonyms"][i])]
            if holders:
                in_synonyms.append(f"{searched}: " + tally(
                    f"{brain.label['cell_type'][i] or '(no cell type)'} ({brain.label['super_class'][i]}, {'output' if brain.is_output[i] else 'not an output'}; synonyms: {brain.label['synonyms'][i]})" for i in holders))
        mine = [found(asked, ", ".join(names), "; ".join(way), by_root[root]) for root, way in ways.items()]
        rows += sorted(mine, key=lambda r: (r["cell_type"], r["side"], r["root_id"]))
        if unmatched or in_synonyms:
            rows.append({"asked_for": asked, "names_searched": ", ".join(names), "matched_by": "no output neuron has these as cell_type or hemibrain_type" if unmatched else "", **blank,
                         "names_without_match": ", ".join(unmatched), "name_in_synonyms_of": " | ".join(in_synonyms)})
    rows += [found("other proboscis motor neurons", "proboscis_motor_neuron", "cell_sub_class = proboscis_motor_neuron", row) for row in outputs if row["cell_sub_class"] == "proboscis_motor_neuron"]
    return rows


def summaries(brain: Brain, stored: Stored, tables: dict[str, list[dict[str, Any]]]) -> None:
    volleys, outputs, pairs, trains, types, partners = (tables[k] for k in ("T1", "T2", "T3", "T4", "T5", "T6"))

    print("\n=== T3: the 135 single-neuron dominations ===")
    print("   relation:", dict(Counter(r["relation"] for r in pairs).most_common()))
    print("   super class of the dominating neuron:", dict(Counter(r["dominating_super_class"] or "(none)" for r in pairs).most_common()))
    print("   relation by super class:", dict(Counter((r["relation"], r["dominating_super_class"]) for r in pairs).most_common()))
    print("   certificate:", dict(Counter(r["certificate"] for r in pairs)))
    print("   dominating neuron is itself dominated:", sum(r["dominating_is_itself_dominated"] == "yes" for r in pairs),
          "; distinct dominating neurons:", len({r["dominating_root_id"] for r in pairs}))
    print("   dominating cell types named most often:", Counter(r["dominating_cell_type"] or "(no cell type)" for r in pairs).most_common(8))
    print("   sensory supply of the dominated neurons: largest", pairs[0]["target_sensory_supply"], "; median", float(np.median([r["target_sensory_supply"] for r in pairs])),
          "; number of pairs by supply:", dict(sorted(Counter(r["target_sensory_supply"] for r in pairs).items())))
    print("   dominated neurons by super class:", dict(Counter(r["target_super_class"] for r in pairs)), "; pairs on the same side:", sum(r["target_side"] == r["dominating_side"] for r in pairs))

    print("\n=== T5: what the addresses are made of ===")
    for label, chosen in (("all 251 addresses", [r for r in types if r["has_address"] == "yes"]),
                          ("held-out B, 63 addresses", [r for r in types if r["has_address"] == "yes" and r["split"] == "held-out B"]),
                          ("held-out B, the 49 selective with all synapses intact", [r for r in types if r["status"] == "address, selective with all synapses intact" and r["split"] == "held-out B"])):
        by_type: Counter[str] = Counter()
        by_neuron: Counter[str] = Counter()
        distinct: dict[str, str] = {}
        for r in chosen:
            for part in r["address_cell_types"].split("; "):
                parsed = re.match(r"^(.*)\(([^()]*)\):\d+$", part)
                assert parsed is not None, part
                name, klass = parsed.groups()
                distinct[name] = klass
            by_type.update(untally(r["address_super_classes_by_type"]))
            by_neuron.update(untally(r["address_super_classes_by_neuron"]))
        n = len(chosen)
        ascending = sum(r["address_includes_ascending_type"] == "yes" for r in chosen)
        sensory = sum(r["address_includes_sensory_neuron"] == "yes" for r in chosen)
        only_central = sum(set(untally(r["address_super_classes_by_type"])) == {"central"} for r in chosen)
        sizes = [r["address_n_cell_types"] for r in chosen]
        print(f"   {label}: cell types per address, quartiles {np.quantile(sizes, [0.25, 0.5, 0.75]).tolist()}; neurons {np.quantile([r['address_n_neurons'] for r in chosen], [0.25, 0.5, 0.75]).tolist()}")
        print(f"      member types by super class (a type counted once per address): {dict(by_type.most_common())}")
        print(f"      distinct member types {len(distinct)}, by super class: {dict(Counter(distinct.values()).most_common())}")
        print(f"      stimulated neurons by super class: {dict(by_neuron.most_common())}")
        print(f"      addresses with a type of super class 'ascending': {ascending} of {n} ({ascending / n:.3f}); with a sensory neuron: {sensory}; of central types only: {only_central}")

    print("\n=== Predicted signs ===")
    signs = Counter(r["model_sign"] for r in outputs)
    by_nt = Counter(r["top_nt"] or "(none)" for r in outputs)
    print(f"   the 1,409 output neurons by the model's sign: {dict(signs)}; by annotation top_nt: {dict(by_nt.most_common())}")
    print(f"   inhibitory in the model: {signs['inhibitory']}; annotation top_nt gaba or glutamate: {by_nt['gaba'] + by_nt['glutamate']}; "
          f"both: {sum(r['model_sign'] == 'inhibitory' and r['top_nt'] in ('gaba', 'glutamate') for r in outputs)}")
    print("   model sign by super class:", dict(Counter((r["super_class"], r["model_sign"]) for r in outputs)))
    for status in dict.fromkeys(r["status"] for r in partners):
        mine = [r for r in partners if r["status"] == status]
        print(f"   held-out A neurons, {status} ({len(mine)}): model sign {dict(Counter(r['model_sign'] for r in mine))}; top_nt gaba or glutamate {sum(r['top_nt'] in ('gaba', 'glutamate') for r in mine)}")
    for split in ("held-out B", "all"):
        for has in ("no", "yes"):
            mine = [r for r in types if r["has_address"] == has and split in (r["split"], "all")]
            kinds = Counter("all inhibitory" if set(untally(r["model_signs"])) == {"inhibitory"} else "some inhibitory" if "inhibitory" in untally(r["model_signs"]) else "none inhibitory" for r in mine)
            print(f"   cell types ({split}), address {has} ({len(mine)}): {dict(kinds)}; neurons {dict(sum((Counter(untally(r['model_signs'])) for r in mine), Counter()))}")
    for status in ("relaxation infeasible", "relaxation feasible, no address exists"):
        mine = [r for r in types if r["status"] == status and r["split"] == "held-out B"]
        kinds = Counter("all inhibitory" if set(untally(r["model_signs"])) == {"inhibitory"} else "some inhibitory" if "inhibitory" in untally(r["model_signs"]) else "none inhibitory" for r in mine)
        print(f"   held-out B cell types, {status} ({len(mine)}): {dict(kinds)}")
    inhibitory = [i for i in brain.sensory if brain.sign[i] < 0]
    print(f"   sensory neurons that are inhibitory in the model: {len(inhibitory)} (of {len(brain.sensory)}; {int((brain.sign[brain.sensory] == 0).sum())} send nothing in the model)")
    print("      cell types:", tally(brain.label["cell_type"][i] for i in inhibitory))
    print("      cell classes:", tally(brain.label["cell_class"][i] for i in inhibitory))
    print("      cell sub classes:", tally(brain.label["cell_sub_class"][i] for i in inhibitory))
    print("      nerves:", tally(brain.label["nerve"][i] for i in inhibitory), "; annotation top_nt:", tally(brain.label["top_nt"][i] for i in inhibitory))
    print("      sensory neurons with annotation top_nt gaba or glutamate:", sum(brain.label["top_nt"][i] in ("gaba", "glutamate") for i in brain.sensory))
    used: Counter[str] = Counter()
    for r in volleys:
        used["single volleys with an inhibitory sensory neuron"] += r["volley_n_inhibitory"] > 0
    for r in trains:
        used["train sets with an inhibitory sensory neuron"] += r["set_n_inhibitory"] > 0
    print("     ", dict(used))

    print("\n=== Sensory neurons used, by cell class ===")
    for label, chosen, column in (("T1, 72 output neurons with an address", [r for r in volleys if r["output_with_address"] == "yes"], "volley_cell_classes"),
                                  ("T1, all 667 neurons with a volley of the stronger kind", [r for r in volleys if r["volley_condition"].startswith("stronger")], "volley_cell_classes"),
                                  ("T4, 154 train sets", trains, "set_cell_classes")):
        total = sum((Counter(untally(r[column])) for r in chosen), Counter())
        print(f"   {label}: {sum(total.values())} stimulated neurons: {dict(total.most_common())}")
    print("   T4 by sub class:", dict(sum((Counter(untally(r["set_cell_sub_classes"])) for r in trains), Counter()).most_common()))
    print("   T1 (72) by sub class:", dict(sum((Counter(untally(r["volley_cell_sub_classes"])) for r in volleys if r["output_with_address"] == "yes"), Counter()).most_common()))


def checks(brain: Brain, stored: Stored, tables: dict[str, list[dict[str, Any]]]) -> None:
    volleys, outputs, pairs, trains, types, partners = (tables[k] for k in ("T1", "T2", "T3", "T4", "T5", "T6"))
    print("\n=== Checks against the paper's totals ===")
    check("T1 rows: neurons with a volley of the stronger kind", sum(r["volley_condition"].startswith("stronger") for r in volleys), 667)
    check("T1 rows: neurons with a first-only volley", sum(r["volley_condition"] == "first only" for r in volleys), 123)
    check("T1: output neurons with a single-volley address", sum(r["output_with_address"] == "yes" for r in volleys), 72)
    check("T1: output neurons with a first-only volley", sum(r["output_first_only"] == "yes" for r in volleys), 5)
    check("T1: volleys of the stronger kind in which only the target spiked in the stored run", sum(r["volley_condition"].startswith("stronger") and r["sim_only_the_target_spikes"] == "yes" for r in volleys), 667)
    check("T1: the 72 output neurons, only the target spiked in the stored run", sum(r["output_with_address"] == "yes" and r["sim_only_the_target_spikes"] == "yes" for r in volleys), 72)
    check("T1: volleys of the stronger kind that hold an inhibitory sensory neuron (the record: 334 of 667)", sum(r["volley_condition"].startswith("stronger") and r["volley_n_inhibitory"] > 0 for r in volleys), 334)
    check("T1: first-only volleys in which the target was first in the stored run", sum(r["volley_condition"] == "first only" and r["sim_target_first"] == "yes" for r in volleys), 123)
    check("T2 rows: output neurons", len(outputs), 1409)
    check("T2: output cell types", len({r["cell_type"] for r in outputs}), 518)
    check("T2: output neurons with no excitatory sensory synapse", sum(r["sensory_supply"] == 0 for r in outputs), 662)
    check("T2: output neurons with at least 162 sensory synapses", sum(r["supply_at_least_162"] == "yes" for r in outputs), 114)
    for (short, _), expected in zip(CLASSES, (79, 194, 273, 370)):
        check(f"T2: can fire first, {short}", sum(r[f"can_fire_first_{short}"] == "yes" for r in outputs), expected)
    check("T2: ceiling above the threshold of each class agrees with the stored leads", all(
        (r["ceiling"] > stored.threshold / stored.boxes[stored_class] if short != "unrestricted" else r["ceiling"] > 0) == (r[f"can_fire_first_{short}"] == "yes")
        for r in outputs for short, stored_class in CLASSES), True)
    check("T2: dominated", sum(r["dominated"] == "yes" for r in outputs), 377)
    check("T2: dominated by one neuron", sum(r["dominated_by_one_neuron"] == "yes" for r in outputs), 135)
    check("T3 rows", len(pairs), 135)
    for (short, _), expected in zip(CLASSES[:3], (79, 193, 273)):
        check(f"T2: a stimulus built and simulated with the neuron first, {short}", sum(r[f"first_stimulus_{short}"].startswith("simulated") for r in outputs), expected)
    check("record: the referee's runs of the stimuli without inhibitory neurons, all first", dict(sorted(stored.referee_runs.items())),
          {"150 a second": "189 of 189", "gap of 23 steps": "257 of 257", "one spike": "77 of 77"})
    check("T2: single-volley address", sum(r["has_single_volley_address"] == "yes" for r in outputs), 72)
    check("T2: single-volley designs among the 114 (address, first only, certificate, integer program infeasible)",
          [sum(r["single_volley_design"].startswith(word) for r in outputs) for word in ("address", "first only", "none exists", "none found")], [72, 5, 36, 1])
    levels = Counter(r["train_guarantee"] for r in outputs)
    check("T2: guaranteed train sets", len(outputs) - levels["none"], 154)
    check("T2 and T4: measured connectome only / within 10% / within 20%", [levels["measured connectome only"], levels["within 10%"], levels["within 20%"]], [64, 31, 59])
    check("T4 rows", len(trains), 154)
    check("T4: guarantee levels", [sum(r["guarantee"] == level for r in trains) for level in ("measured connectome only", "within 10%", "within 20%")], [64, 31, 59])
    check("T4: sets with an inhibitory sensory neuron", sum(r["set_includes_inhibitory_sensory_neuron"] == "yes" for r in trains), 26)
    check("T4: sets with every train at 6.6 ms", sum(r["all_trains_at_6.6_ms"] == "yes" for r in trains), 136)
    check("T4: stimulated sensory neurons in all sets", sum(r["set_n_neurons"] for r in trains), 995)
    check("T4: targets that are descending / motor", [sum(r["super_class"] == s for r in trains) for s in ("descending", "motor")], [143, 11])
    check("T4: targets inhibitory in the model", sum(r["model_sign"] == "inhibitory" for r in trains), 41)
    check("T5 rows: output cell types", len(types), 518)
    check("T5: neurons in the three splits", [sum(r["n_neurons"] for r in types if r["split"] == name) for _, name in PARTS], [697, 362, 350])
    check("T5: cell types in the three splits", [sum(r["split"] == name for r in types) for _, name in PARTS], [259, 129, 130])
    check("T5: cell types with an address", sum(r["has_address"] == "yes" for r in types), 251)
    sizes = (("two neurons", lambda n: n == 2, (236, 421)), ("three or four", lambda n: n in (3, 4), (14, 45)), ("five or more", lambda n: n >= 5, (0, 41)), ("one neuron", lambda n: n == 1, (1, 11)))
    for label, rule, wanted in sizes:
        mine = [r for r in types if rule(r["n_neurons"])]
        check(f"T5: types with {label}: with an address, of", (sum(r["has_address"] == "yes" for r in mine), len(mine)), wanted)
    held = [r for r in types if r["split"] == "held-out B"]
    order = ("address, selective with all synapses intact", "address, selective only with the target type's output synapses removed", "relaxation feasible, no address exists", "relaxation infeasible")
    check("T5: held-out B cell types by status (intact, removed only, feasible none, infeasible)", [sum(r["status"] == s for r in held) for s in order], [49, 14, 18, 49])
    check("T5: held-out B cell types", len(held), 130)
    check("T5: statuses other than the four", sum(r["status"] not in order for r in types), 0)
    check("T5: held-out B addresses with every target neuron spiking and nothing else, all synapses intact (the recount of the record: 48)",
          sum(r["intact_all_targets_spike_and_nothing_else"] == "yes" for r in held), 48)
    check("T6 rows: held-out A output neurons", len(partners), 362)
    order6 = ("selective with all synapses intact", "selective only with the target's output synapses removed", "relaxation feasible, no volley found", "relaxation infeasible")
    check("T6: by status (intact, removed only, feasible none, infeasible)", [sum(r["status"] == s for r in partners) for s in order6], [147, 24, 34, 157])
    check("T6: volleys whose stored partner identities match the tested volley (size, both sums, sensory count)", sum(r["partner_identities_match_tested_volley"] == "yes" for r in partners), 171)
    check("T6: selective from sensory partners only", sum(r["selective_from_sensory_partners_only"] == "yes" for r in partners), 16)
    check("T6: median volley size", float(np.median([r["volley_n_neurons"] for r in partners if r["volley_n_neurons"] != ""])), 4.0)
    check("T6: volleys designed with a margin of one tenth", sum(r["volley_with_margin_of_one_tenth_n_neurons"] != "" for r in partners), 140)
    check("T2: partner status filled for the held-out A neurons only", sum(r["partner_volley_status"] != "" for r in outputs), 362)
    check("model: sensory neurons / inhibitory among them", [len(brain.sensory), int((brain.sign[brain.sensory] < 0).sum())], [5791, 56])
    note("dominated output neurons whose ceiling_dual_mixture_size is 1 (the column senses_mixture of figures/source-data/outputs_ceilings.csv)",
         sum(1 for r in outputs if r["dominated"] == "yes" and r["ceiling_dual_mixture_size"] == 1),
         "not the 135: that column is the dual of the ceiling program, not the stored certificate; use dominating_mixture_size")
    note("held-out B addresses counted as selective with all synapses intact in which a target neuron stays silent",
         [r["cell_type"] for r in held if r["status"] == order[0] and r["intact_all_targets_spike_and_nothing_else"] != "yes"],
         "the status column counts it (49), because no other neuron spikes; the paper counts 48, asking that every target neuron spikes")


# ---------------------------------------------------------------------------------------
# Worked examples (the only place where rows of the connectome are read)
# ---------------------------------------------------------------------------------------


def connections(data: Path, senders: set[int], receivers: set[int]) -> pd.DataFrame:
    """The stored connections sent by `senders` or received by `receivers`; nothing else is kept."""
    stored = pq.ParquetFile(data / "shiu-model/Connectivity_783.parquet")
    kept = []
    send, receive = np.array(sorted(senders)), np.array(sorted(receivers))
    for group in range(stored.metadata.num_row_groups):
        part = stored.read_row_group(group, columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"]).to_pandas()
        kept.append(part[np.isin(part["Presynaptic_Index"].to_numpy(), send) | np.isin(part["Postsynaptic_Index"].to_numpy(), receive)])
    found = pd.concat(kept, ignore_index=True)
    found.columns = ["sender", "receiver", "synapses"]
    return found


def examples(data: Path, brain: Brain, stored: Stored, tables: dict[str, list[dict[str, Any]]]) -> None:
    volleys, pairs, types = tables["T1"], tables["T3"], tables["T5"]
    kind = brain.label["cell_type"]

    def title(i: int) -> str:
        return f"{kind[i] or '(no cell type)'} ({brain.label['side'][i]}, {brain.label['super_class'][i]}, root id {brain.root_id[i]})"

    # (a) the single-volley address of an output neuron whose size is nearest the median of the 72
    mine = [r for r in volleys if r["output_with_address"] == "yes"]
    median = float(np.median([r["volley_n_neurons"] for r in mine]))
    a = min(mine, key=lambda r: (abs(r["volley_n_neurons"] - median), int(r["root_id"])))
    tied = [r for r in mine if abs(r["volley_n_neurons"] - median) == abs(a["volley_n_neurons"] - median)]
    target = int(a["model_index"])
    members = [brain.root_id.index(x) for x in a["volley_root_ids"].split(";")]

    # (b) a held-out address in whole cell types that is selective with all synapses intact, with the median number of types
    intact = [r for r in types if r["split"] == "held-out B" and r["status"] == "address, selective with all synapses intact"]
    middle = float(np.median([r["address_n_cell_types"] for r in intact]))
    b = min((r for r in intact if r["address_n_cell_types"] == middle), key=lambda r: r["cell_type"])
    pooled = [r for r in types if r["split"] in ("held-out A", "held-out B") and r["status"] == "address, selective with all synapses intact"]
    pooled_middle = float(np.median([r["address_n_cell_types"] for r in pooled]))
    entry = next(e for e in stored.types["testB"] if e["type"] == b["cell_type"])
    b_members = [int(m) for m in entry["members"]]
    b_made = [int(i) for i in entry["units"]["types"]["exact"]["made"]]

    # (c) the single-neuron domination whose dominated neuron has the largest sensory supply
    c = max(pairs, key=lambda r: (r["target_sensory_supply"], -int(r["target_root_id"])))
    lower, upper = int(c["target_model_index"]), int(c["dominating_model_index"])

    rows = connections(data, set(members) | {target} | set(b_made), {lower, upper})

    print("\n=== Worked example (a): a single volley of sensory spikes ===")
    print(f"   volley sizes of the 72: median {median}; nearest size {a['volley_n_neurons']}; tied at that distance: "
          f"{[(r['cell_type'], r['side'], r['volley_n_neurons'], r['root_id']) for r in tied]}; smallest root id taken")
    print(f"   target: {title(target)}; top_nt {a['top_nt']}, sign in the model {a['model_sign']}; sensory supply {a['sensory_supply']} synapses from {a['n_excitatory_sensory_partners']} sensory neurons")
    from_volley = rows[rows["sender"].isin(members)]
    total = from_volley.groupby("receiver")["synapses"].sum()
    on_target = from_volley[from_volley["receiver"] == target]
    per_type: Counter[str] = Counter()
    for sender, synapses in zip(on_target["sender"], on_target["synapses"]):
        per_type[kind[sender]] += int(synapses)
    counts = untally(a["volley_cell_types"])
    print(f"   volley: {a['volley_n_neurons']} sensory neurons of {a['volley_n_cell_types']} cell types ({a['volley_n_inhibitory']} inhibitory); classes {a['volley_cell_classes']}; sub classes {a['volley_cell_sub_classes']}; nerves {a['volley_nerves']}")
    print("   cell type: neurons in the volley, synapses onto the target: " + "; ".join(f"{name}: {counts[name]}, {per_type.get(name, 0)}" for name in counts))
    others = total.drop(index=target, errors="ignore")
    own = rows[(rows["sender"] == target) & (rows["synapses"] > 0)].groupby("receiver")["synapses"].sum()
    signed = others.add(own, fill_value=0).drop(index=target, errors="ignore")
    clipped = others.clip(lower=0).add(own, fill_value=0).drop(index=target, errors="ignore")
    slack = a["volley_synapses_on_target"] - THRESHOLD_SYNAPSES
    print(f"   inhibitory sensory neurons in the volley: {tally(kind[i] for i in members if brain.sign[i] < 0) or 'none'}")
    print(f"   synapses onto the target: {int(total.get(target, 0))} (stored: {a['volley_synapses_on_target']}); largest total onto any other neuron: {int(others.max())} on {title(int(others.idxmax()))}")
    print(f"   with the target's own excitatory synapses added, as the design bounded it: {int(signed.max())} on {title(int(signed.idxmax()))} "
          f"(stored margin {a['design_margin']}, slack on the target {slack}: " + (f"the margin gives {161 - a['design_margin']}" if a["design_margin"] < slack else f"the margin only says at most {161 - a['design_margin']}") + ")")
    print(f"   the same with a negative total from the volley counted as zero, as the paper writes the condition: {int(clipped.max())} on {title(int(clipped.idxmax()))}; the bound is 161")
    print(f"   stored run: target spikes {a['sim_target_spikes']}, other neurons spiking {a['sim_other_neurons_spiking']}")

    print("\n=== Worked example (b): an address in whole cell types (held-out B, selective with all synapses intact) ===")
    print(f"   cell types per address among the {len(intact)}: median {middle}; with that number: {sorted(r['cell_type'] for r in intact if r['address_n_cell_types'] == middle)}; alphabetically first taken")
    print(f"   (pooling both held-out sets, {len(pooled)} such addresses, the median is {pooled_middle} and the first type would be "
          f"{min((r['cell_type'] for r in pooled if r['address_n_cell_types'] == pooled_middle), default='none with that number')})")
    print(f"   target type {b['cell_type']}: {b['n_neurons']} neurons, {b['super_class']}, signs {b['model_signs']}: " + "; ".join(title(m) for m in b_members))
    print(f"   address: {b['address_n_cell_types']} cell types, {b['address_n_neurons']} neurons: {b['address_cell_types']}")
    from_address = rows[rows["sender"].isin(b_made)]
    total = from_address.groupby("receiver")["synapses"].sum()
    for m in b_members:
        on = from_address[from_address["receiver"] == m]
        per: Counter[str] = Counter()
        for sender, synapses in zip(on["sender"], on["synapses"]):
            per[kind[sender]] += int(synapses)
        print(f"   synapses delivered to {title(m)}: {int(total.get(m, 0))}  ({'; '.join(f'{name}: {per[name]}' for name in sorted(per))})")
    others = total.drop(index=b_members, errors="ignore")
    print(f"   least on a target neuron, stored: {b['least_synapses_on_a_target_neuron']}; largest on any other neuron: {int(others.max())} on {title(int(others.idxmax()))} (stored: {b['most_synapses_on_any_other_neuron']})")
    print(f"   stored runs: selective with output synapses removed {b['selective_with_output_synapses_removed']}; with all synapses intact: target neurons spiking {b['intact_target_neurons_spiking']}, other neurons {b['intact_other_neurons_spiking']}")

    print("\n=== Worked example (c): the single-neuron domination with the largest sensory supply of the dominated neuron ===")
    print(f"   dominated: {title(lower)}, sensory supply {c['target_sensory_supply']}")
    print(f"   dominating: {title(upper)}, sensory supply {c['dominating_sensory_supply']}; relation: {c['relation']}; certificate weight {c['certificate_weight']} ({c['certificate']})")
    into = rows[rows["receiver"].isin([lower, upper]) & brain.is_sensory[rows["sender"].to_numpy()]]
    table = into.pivot_table(index="sender", columns="receiver", values="synapses", aggfunc="sum", fill_value=0).reindex(columns=[lower, upper], fill_value=0)
    shared = table[table[lower] != 0]
    print("   sensory neurons that synapse onto the dominated neuron (cell type, sign in the model: synapses onto it, onto the dominating neuron):")
    for sender, (low, high) in zip(shared.index, shared.to_numpy()):
        print(f"      {kind[sender]} ({brain.label['side'][sender]}, {brain.sign_name(sender)}): {int(low)}, {int(high)}")
    ratios = (shared[lower] / shared[upper]).replace([np.inf], np.nan)
    print(f"   largest ratio of the two counts over these sensory neurons: {float(ratios.max()):.6f}; sensory neurons onto the dominating neuron in all: {int((table[upper] != 0).sum())}")


def main() -> None:
    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    data = Path(arguments[0]) if arguments else DEFAULT_DATA
    brain = Brain(data)
    stored = Stored(data, brain)
    types = type_table(brain, stored)
    partners = partner_table(brain, stored)
    outputs = census(brain, stored, types, partners)
    tables = {"T1": sensory_volleys(brain, stored), "T2": outputs, "T3": dominated_pairs(brain, stored), "T4": train_sets(brain, stored), "T5": types, "T6": partners}
    for key, name in (("T1", "sensory_volleys.csv"), ("T2", "outputs_census.csv"), ("T3", "dominated_pairs.csv"), ("T4", "train_sets.csv"),
                      ("T5", "celltype_addresses.csv"), ("T6", "partner_volleys.csv")):
        write(name, tables[key])
    crossed = modality_by_group(brain, tables["T1"], tables["T4"], outputs)
    write("summary_modality_by_group.csv", crossed)
    named = named_neurons(brain, outputs, tables["T4"], tables["T1"])
    write("summary_named_neurons.csv", named)
    print_modalities(crossed)
    summaries(brain, stored, tables)
    print("\n=== Named neurons (exact matches among the output neurons) ===")
    for row in named:
        if row["root_id"]:
            print(f"   {row['asked_for']} | {row['matched_by']} | {row['cell_type']} ({row['hemibrain_type'] or '-'}) {row['side']} {row['top_nt']}/{row['model_sign']} | "
                  f"supply {row['sensory_supply']}, ceiling {row['ceiling']}, dominated {row['dominated']}{' by ' + str(row['dominating_mixture_size']) if row['dominating_mixture_size'] != '' else ''} | first in: {row['can_fire_first_in']} | "
                  f"volley: {row['single_volley']} | trains: {row['train_guarantee']}{' [' + row['train_set_cell_types'] + ']' if row['train_set_cell_types'] else ''} | type address ({row['split']}): {row['celltype_address_status']}"
                  f"{' | partners: ' + row['partner_volley_status'] if row['partner_volley_status'] else ''}")
        else:
            print(f"   {row['asked_for']} | searched {row['names_searched']} | without a match: {row['names_without_match'] or 'none'}"
                  + (f" | the name is in the synonyms of: {row['name_in_synonyms_of']}" if row["name_in_synonyms_of"] else ""))
    checks(brain, stored, tables)
    write("checks.csv", CHECKS)
    wrong = [c for c in CHECKS if c["agrees"] == "NO"]
    judged = [c for c in CHECKS if c["agrees"] != "note"]
    print(f"\n{len(judged) - len(wrong)} of {len(judged)} checks agree" + ("" if not wrong else "; MISMATCHES: " + "; ".join(c["check"] for c in wrong)))
    if "--examples" in sys.argv:
        examples(data, brain, stored, tables)


if __name__ == "__main__":
    main()

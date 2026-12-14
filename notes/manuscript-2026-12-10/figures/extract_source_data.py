"""Writes the small tables the figures are drawn from.

It reads stored results only (nothing is solved or run) and writes CSV files to
``source-data/`` beside this script, so that the figure scripts need nothing outside
the repository. The stored results are in ``data/fly-runs`` of the main checkout,
which is not in git; give another place as the first argument.

    python -I extract_source_data.py [path/to/data/fly-runs]
"""

from __future__ import annotations
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[3]

import csv
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
OUT = HERE / "source-data"
DEFAULT_RUNS = Path(str(_REPO / "data/fly-runs"))


def load(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def write(name: str, header: list[str], rows: list[list[Any]]) -> None:
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def ceilings(runs: Path) -> None:
    """One row for each of the 1,409 outputs: supply and ceiling for both driven sets."""
    stored = load(runs / "search-2026-12-08/sync-probe/frame/xw-ceiling.json")
    partners = {entry["neuron"]: entry for entry in stored["partners"]}
    rows = []
    for entry in stored["senses"]:
        other = partners[entry["neuron"]]
        rows.append(
            [
                entry["neuron"],
                entry["supply"],
                entry["strict"],
                entry["mixture"],
                other["partners"],
                other["supply"],
                other["strict"],
            ]
        )
    write(
        "outputs_ceilings.csv",
        ["neuron", "senses_supply", "senses_ceiling", "senses_mixture", "inputs_n", "inputs_supply", "inputs_ceiling"],
        rows,
    )
    boxes = stored["boxes"]
    threshold = stored["T"]
    rows = [[name, box, threshold / box if box != float("inf") else 0.0] for name, box in boxes.items()]
    write("stimulus_classes.csv", ["class", "largest_activity", "tau"], rows)


def held_out_outputs(runs: Path) -> None:
    """The test on 362 held-out outputs (marks AX) and its robustness arms (marks RB)."""
    stored = load(runs / "search-2026-12-08/sync-probe/contrast/xa-test-testA.json")
    rows = []
    for entry in stored:
        for level in entry["levels"]:
            rows.append(
                [
                    entry["output"],
                    level["k"],
                    level["actuators_offered"],
                    int(level["relaxed"]),
                    int(level["found"]),
                    int(level["exact"]),
                    int(level["private"]),
                    int(level["strongest"]),
                    level.get("made", ""),
                    level.get("on_target", ""),
                    level.get("most_elsewhere", ""),
                    level.get("free_others", ""),
                    level.get("free_other_outputs", ""),
                ]
            )
    write(
        "heldout_outputs.csv",
        [
            "output",
            "synapses_from_senses_at_most",
            "offered",
            "relaxed",
            "found",
            "exact",
            "rule_private",
            "rule_strongest",
            "neurons_driven",
            "on_target",
            "most_elsewhere",
            "free_other_neurons",
            "free_other_outputs",
        ],
        rows,
    )
    stored = load(runs / "search-2026-12-08/sync-probe/contrast/xa-robust-testA.json")
    rows = []
    for entry in stored:
        for name, level in entry["levels"].items():
            if not level.get("found"):
                continue
            rows.append(
                [
                    entry["output"],
                    name,
                    len(level["picked"]),
                    level["on_target"],
                    level["most_elsewhere"],
                    int(bool(level["plain"][0])),
                    int(all(draw[0] for draw in level["jitter05"])),
                    int(all(draw[0] for draw in level["jitter10"])),
                    int(bool(level["delays"][0])),
                ]
            )
    write(
        "heldout_robust.csv",
        ["output", "level", "neurons_driven", "on_target", "most_elsewhere", "plain", "moved_0.5ms", "moved_1ms", "unequal_delays"],
        rows,
    )


def output_types(runs: Path) -> None:
    """Addresses in whole cell types for all 518 output cell types (criteria TC).

    The second held-out part (130 types) is the pre-registered test; the development
    part and the first held-out part were run with the same programme.
    """
    parts = [("development", "development"), ("testA", "held-out 1"), ("testB", "held-out 2")]
    rows = []
    for stem, name in parts:
        for entry in load(runs / f"method-2026-12-09/types-test-{stem}.json"):
            units = entry["units"]
            types = units["types"]["exact"]
            found = bool(types.get("found"))
            sending = types["runs"]["sending"] if found else {}

            def also(unit: str, kind: str) -> Any:
                value = units.get(unit, {}).get(kind)
                return "" if value is None else int(bool(value.get("found")))

            rows.append(
                [
                    name,
                    entry["place"],
                    len(entry["members"]),
                    int(bool(types.get("relaxed"))),
                    int(found),
                    types.get("units", "") if found else "",
                    len(types["made"]) if found else "",
                    int(bool(types["runs"]["plain"]["exact"])) if found else "",
                    sending.get("others", ""),
                    sending.get("other_outputs", ""),
                    int(bool(sending.get("exact"))) if found else "",
                    also("types", "room"),
                    also("neurons", "exact"),
                    also("senses", "exact"),
                ]
            )
    write(
        "output_types.csv",
        [
            "part",
            "place",
            "members",
            "relaxed",
            "found",
            "cell_types_in_address",
            "neurons_in_address",
            "exact_in_run",
            "free_other_neurons",
            "free_other_outputs",
            "free_exact",
            "found_with_room",
            "found_in_single_neurons",
            "found_in_sensory_types",
        ],
        rows,
    )


def certified(runs: Path) -> None:
    """The 194 outputs that can be first at 150 a second: lead and what was certified."""
    limit = runs / "search-2026-12-08/sync-probe/limit"
    leads = {entry["neuron"]: entry["lead"]["150 a second"] for entry in load(limit / "lim-first-outputs.json")["results"]}
    whole_run = {entry["neuron"]: entry for entry in load(limit / "lim-proved-senses-exact.json") if entry["ok"]}
    sets = {entry["neuron"]: entry for entry in load(limit / "lim-proved-senses.json") if entry["found"]}
    margins = load(limit / "lim-robust.json")
    tenth = {entry["neuron"] for entry in margins["0.10"] if entry["found"]}
    fifth = {entry["neuron"] for entry in margins["0.20"] if entry["found"]}
    rows = []
    for neuron, lead in sorted(leads.items()):
        if lead <= 1:
            continue
        proved = whole_run.get(neuron)
        detail = (
            [
                len(sets[neuron]["neurons"]),
                proved["shield"],
                int(all(gap == 66 for gap in sets[neuron].get("gaps", [66]))),
                sets[neuron].get("synapses_on_the_output", ""),
                proved["need"],
                proved["reading"],
                proved["drive"],
                proved["load"],
                int(proved["out_sign"] < 0),
            ]
            if proved
            else [""] * 9
        )
        rows.append([neuron, lead, int(proved is not None), int(neuron in tenth), int(neuron in fifth), *detail])
    write(
        "certified_by_lead.csv",
        [
            "neuron",
            "lead_150_per_second",
            "whole_run",
            "within_tenth",
            "within_fifth",
            "sensory_neurons_driven",
            "of_them_inhibiting",
            "all_at_150_per_second",
            "synapses_on_target",
            "spikes_needed",
            "least_reading",
            "largest_drive",
            "largest_load_elsewhere",
            "output_inhibits",
        ],
        rows,
    )


def main() -> None:
    runs = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_RUNS
    ceilings(runs)
    held_out_outputs(runs)
    output_types(runs)
    certified(runs)


if __name__ == "__main__":
    main()

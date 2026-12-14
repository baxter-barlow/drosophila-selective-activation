"""Writes the name of every neuron of the model: cell type, class, side and predicted transmitter, in the model's order.

Usage, from python/:
    ../.venv/bin/python -I scripts/fly_labels.py ../data/shiu-model ../data/flywire-annotations/Supplemental_file1_neuron_annotations.tsv ../data/fly-runs/labels_783.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def labels(model: Path, annotations: Path) -> dict[str, list[str]]:
    """For each neuron of version 783, in the model's order: its identifier and what the annotation table says about it ("" where it says nothing)."""
    neurons = pd.read_csv(model / "Completeness_783.csv", index_col=0).index
    table = pd.read_csv(annotations, sep="\t", low_memory=False).drop_duplicates("root_id").set_index("root_id").reindex(neurons)
    found = {"root_id": [str(identifier) for identifier in neurons]}
    for column in ("cell_type", "super_class", "cell_class", "side", "top_nt"):
        found[column] = table[column].astype("string").fillna("").tolist()
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("out", type=Path)
    arguments = parser.parse_args()
    found = labels(arguments.model, arguments.annotations)
    arguments.out.write_text(json.dumps(found) + "\n")
    named = sum(1 for name in found["cell_type"] if name)
    print(f"{len(found['root_id'])} neurons, {named} with a cell type; written to {arguments.out}")


if __name__ == "__main__":
    main()

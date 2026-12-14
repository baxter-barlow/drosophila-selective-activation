"""Checks this project's spiking model against the published one, on the published example.

The published repository includes the spikes its own code produced when the sugar-sensing
neurons were stimulated (30 runs of one second). This script runs the same experiment
with `tln.spiking` and compares rates neuron by neuron.

Usage, from python/:
    ../.venv/bin/python -I scripts/fly_reproduce.py ../data/shiu-model [--runs 30] [--rate 150]
"""

from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tln.spiking import SpikingNetwork, build_spiking, run_trial  # noqa: E402

# From example.ipynb of the published repository (FlyWire version 630 identifiers).
SUGAR = [
    720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345, 720575940617000768,
    720575940630797113, 720575940632889389, 720575940621754367, 720575940621502051, 720575940640649691,
    720575940639332736, 720575940616885538, 720575940639198653, 720575940620900446, 720575940617937543,
    720575940632425919, 720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
    720575940611875570,
]  # fmt: skip
MN9 = 720575940660219265

NETWORK: SpikingNetwork
STIMULATED: np.ndarray
RATE = 150.0


def load(folder: Path) -> tuple[SpikingNetwork, pd.Index]:
    neurons = pd.read_csv(folder / "2023_03_23_completeness_630_final.csv", index_col=0).index
    table = pd.read_parquet(folder / "2023_03_23_connectivity_630_final.parquet")
    network = build_spiking(
        len(neurons),
        table["Presynaptic_Index"].to_numpy(dtype=np.int64),
        table["Postsynaptic_Index"].to_numpy(dtype=np.int64),
        table["Excitatory x Connectivity"].to_numpy(dtype=np.float64),
    )
    return network, neurons


def one_run(run: int) -> np.ndarray:
    rates = np.full(len(STIMULATED), RATE)
    return run_trial(NETWORK, STIMULATED, rates, 1000.0, np.random.default_rng([630, run])).counts


def main() -> None:
    global NETWORK, STIMULATED, RATE
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--rate", type=float, default=150.0)
    parser.add_argument("--published", default="sugarR.parquet")
    parser.add_argument("--processes", type=int, default=15)
    arguments = parser.parse_args()

    NETWORK, neurons = load(arguments.folder)
    position = pd.Series(np.arange(len(neurons)), index=neurons)
    STIMULATED = position.loc[SUGAR].to_numpy(dtype=np.int64)
    RATE = arguments.rate
    started = time.time()
    with Pool(arguments.processes) as pool:
        counts = pool.map(one_run, range(arguments.runs))
    elapsed = time.time() - started
    mine = np.mean(counts, axis=0)

    spikes = pd.read_parquet(arguments.folder / "results-example" / arguments.published)
    theirs = np.zeros(len(neurons))
    published = spikes.groupby("flywire_id").size() / spikes["trial"].nunique()
    theirs[position.loc[published.index].to_numpy()] = published.to_numpy()

    either = (mine > 0) | (theirs > 0)
    both = (mine > 0) & (theirs > 0)
    print(f"{arguments.runs} runs at {arguments.rate:.0f} per second against {arguments.published}; {elapsed:.0f} s for all runs")
    print(f"stimulated neurons, mean rate: mine {mine[STIMULATED].mean():.1f}, published {theirs[STIMULATED].mean():.1f}")
    print(f"neurons that spiked: mine {int((mine > 0).sum())}, published {int((theirs > 0).sum())}, in both {int(both.sum())}")
    print(f"MN9: mine {mine[position.loc[MN9]]:.1f}, published {theirs[position.loc[MN9]]:.1f}")
    print(f"rates of neurons that spiked in either, correlation: {np.corrcoef(mine[either], theirs[either])[0, 1]:.4f}")
    strong = theirs >= 5
    ratio = mine[strong] / theirs[strong]
    print(f"neurons the published run has at 5 per second or more: {int(strong.sum())}; mine/published rate: median {np.median(ratio):.3f},"
          f" from {ratio.min():.2f} to {ratio.max():.2f}")
    print(f"total spikes per run: mine {mine.sum():.0f}, published {theirs.sum():.0f}")


if __name__ == "__main__":
    main()

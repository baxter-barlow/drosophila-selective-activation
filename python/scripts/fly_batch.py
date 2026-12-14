"""Runs the spiking model on a list of stimuli, several runs each, on many processes.

For every stimulus one file `<name>.npz` is written with the neurons that spiked at all
and their rates averaged over the runs. A stimulus whose file exists is skipped, so an
interrupted batch can be continued.

The runs are made by the compiled loop of `tln.compiled`, which gives every spike of
`run_trial` (and falls back to slower ways where it cannot be built). `--plain` makes them
with `run_trial` itself, the reference. To share a long batch with a second machine, see
`fly_farm.py`.

Usage, from python/:
    ../.venv/bin/python -I scripts/fly_batch.py ../data/shiu-model ../data/fly-runs/stimuli_783.json ../data/fly-runs/spiking-783 [--runs 10] [--processes 22] [--plain]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tln.compiled import CompiledUnavailable, library, run_trial_quick  # noqa: E402
from tln.spiking import SpikingNetwork, build_spiking, run_trial  # noqa: E402

FILES = {
    "630": ("2023_03_23_completeness_630_final.csv", "2023_03_23_connectivity_630_final.parquet"),
    "783": ("Completeness_783.csv", "Connectivity_783.parquet"),
}
DURATION = 1000.0

NETWORK: SpikingNetwork
TASKS: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]
PLAIN = False


def load_wiring(folder: Path, version: str) -> SpikingNetwork:
    completeness, connectivity = FILES[version]
    count = len(pd.read_csv(folder / completeness, index_col=0))
    table = pd.read_parquet(folder / connectivity, columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    return build_spiking(
        count,
        table["Presynaptic_Index"].to_numpy(dtype=np.int64),
        table["Postsynaptic_Index"].to_numpy(dtype=np.int64),
        table["Excitatory x Connectivity"].to_numpy(dtype=np.float64),
    )


def expand(description: dict[str, object]) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """Each stimulus as (name, stimulated neurons, their rates, silenced neurons)."""
    tasks = []
    stimuli = description["stimuli"]
    assert isinstance(stimuli, list)
    for stimulus in stimuli:
        if "groups" in stimulus:
            neurons = np.concatenate([np.array(group["neurons"], dtype=np.int64) for group in stimulus["groups"]])
            rates = np.concatenate([np.full(len(group["neurons"]), float(group["rate"])) for group in stimulus["groups"]])
            silenced = np.array(stimulus.get("silenced", []), dtype=np.int64)
        else:
            channels = description["channels"]
            assert isinstance(channels, list)
            neurons = np.unique(np.concatenate([np.array(channels[c]["neurons"], dtype=np.int64) for c in stimulus["channels"]]))
            rate = description["rate"]
            assert isinstance(rate, float)
            rates = np.full(len(neurons), rate)
            silenced = np.empty(0, dtype=np.int64)
        tasks.append((str(stimulus["name"]), neurons, rates, silenced))
    return tasks


def one_run(job: tuple[int, int]) -> tuple[int, np.ndarray, np.ndarray]:
    index, run = job
    _, neurons, rates, silenced = TASKS[index]
    trial = run_trial if PLAIN else run_trial_quick
    counts = trial(NETWORK, neurons, rates, DURATION, np.random.default_rng([index, run]), silenced if len(silenced) else None).counts
    spiked = np.flatnonzero(counts)
    return index, spiked, counts[spiked]


def simulator() -> str:
    """Which simulator the runs will use. Builds the compiled loop now, once, and not in every process."""
    if PLAIN:
        return "run_trial"
    try:
        library()
    except CompiledUnavailable as why:
        return f"run_trial_packed ({why})"
    return "the compiled loop"


def main() -> None:
    global NETWORK, TASKS, PLAIN
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("stimuli", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--processes", type=int, default=22)
    parser.add_argument("--only", nargs="*", help="names of stimuli to run; all by default")
    parser.add_argument("--plain", action="store_true", help="make the runs with run_trial, the reference, instead of the compiled loop")
    arguments = parser.parse_args()
    PLAIN = arguments.plain

    description = json.loads(arguments.stimuli.read_text())
    arguments.out.mkdir(parents=True, exist_ok=True)
    NETWORK = load_wiring(arguments.model, str(description["version"]))
    TASKS = expand(description)
    wanted = [
        index
        for index, task in enumerate(TASKS)
        if not (arguments.out / f"{task[0]}.npz").exists() and (not arguments.only or task[0] in arguments.only)
    ]
    print(f"{len(TASKS)} stimuli, {len(wanted)} to run, {arguments.runs} runs each, {arguments.processes} processes, {simulator()}", flush=True)
    jobs = [(index, run) for index in wanted for run in range(arguments.runs)]
    totals: dict[int, np.ndarray] = {}
    remaining = {index: arguments.runs for index in wanted}
    started = time.time()
    done = 0
    # The processes take the network from this one's memory, so they have to be forked: macOS does not do that by itself.
    with get_context("fork").Pool(arguments.processes) as pool:
        for index, spiked, counts in pool.imap_unordered(one_run, jobs, chunksize=1):
            total = totals.setdefault(index, np.zeros(NETWORK.count))
            total[spiked] += counts
            remaining[index] -= 1
            if remaining[index] == 0:
                mean = totals.pop(index) / arguments.runs / (DURATION / 1000.0)
                active = np.flatnonzero(mean)
                np.savez_compressed(arguments.out / f"{TASKS[index][0]}.npz", neurons=active, rates=mean[active], runs=arguments.runs)
                done += 1
                if done % 20 == 0 or done == len(wanted):
                    print(f"  {done} of {len(wanted)} stimuli done after {time.time() - started:.0f} s", flush=True)
    print(f"finished in {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()

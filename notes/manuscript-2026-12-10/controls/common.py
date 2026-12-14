"""Shared by the control scripts of this folder: paths, the wiring with weak connections removed,
and the limits of sensory stimulation computed for an altered wiring.

The stored tests of the project are run again here through their own modules, which read the
model from the main checkout (`the repository root`); on 2026-12-11 those modules were
byte for byte the same as the copies on this branch. Results go to
`data/fly-runs/manuscript-controls-2026-12-11/`, never to the folders of the stored results.
"""

from __future__ import annotations
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[3]

import pathlib
import sys

import numpy as np
from scipy import sparse

ROOT = pathlib.Path(str(_REPO))
HERE = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "data" / "fly-runs" / "manuscript-controls-2026-12-11"
STORED = ROOT / "data" / "fly-runs" / "search-2026-12-08" / "sync-probe"
FOLDERS = (
    ROOT / "python",
    ROOT / "python" / "scripts",
    ROOT / "notes" / "gate-2026-12-09",
    ROOT / "notes" / "control-polytope-2026-12-09",
    ROOT / "notes" / "method-2026-12-09",
    ROOT / "notes" / "search-2026-12-08" / "sync-probe",
)
for folder in FOLDERS:
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

CLASSES = ("one spike", "150 a second", "gap of 23 steps", "no bound")
PUBLISHED = {"one spike": 79, "150 a second": 194, "gap of 23 steps": 273, "no bound": 370}


def cut_wiring(least: int) -> None:
    """Makes every later load of the model's wiring drop the connections of fewer than `least` synapses."""
    import fly_batch
    from tln.spiking import SpikingNetwork

    original = fly_batch.load_wiring

    def loader(folder, version):
        net = original(folder, version)
        senders = np.repeat(np.arange(net.count, dtype=np.int64), np.diff(net.starts))
        pairs = sparse.coo_matrix((np.ones(len(senders)), (net.targets, senders)), shape=(net.count, net.count)).tocsr()
        assert pairs.nnz == len(senders), "a pair of neurons is listed twice, so a cut by connection needs the sums first"
        keep = np.abs(net.synapses) >= least
        starts = np.zeros(net.count + 1, dtype=np.int64)
        np.cumsum(np.bincount(senders[keep], minlength=net.count), out=starts[1:])
        print(f"wiring cut: {int(keep.sum())} of {len(keep)} connections kept ({keep.mean():.3f}), "
              f"{float(np.abs(net.synapses[keep]).sum()) / float(np.abs(net.synapses).sum()):.3f} of the synapses", flush=True)
        return SpikingNetwork(net.count, starts, net.targets[keep], net.synapses[keep], net.parameters)

    fly_batch.load_wiring = loader


def limits_setting(matrix: sparse.csr_matrix, rows: np.ndarray, cols: np.ndarray, count: int) -> dict:
    """The record that `lim_cert.setting("first")` builds, for an altered block (rows: neurons outside the sensory
    population, columns: sensory neurons)."""
    m = matrix.tocsr()
    m.eliminate_zeros()
    mc = m.tocsc()
    negative = np.flatnonzero(np.asarray((mc < 0).sum(axis=0)).ravel() > 0)
    place = np.full(count, -1, dtype=np.int64)
    place[rows] = np.arange(len(rows))
    return dict(m=m, mc=mc, rows=rows, cols=cols, negative=negative, m_negative=mc[:, negative].tocsr(), place=place)


def leads(setting: dict, targets: np.ndarray, classes: tuple[str, ...] = CLASSES) -> np.ndarray:
    """V_j / T for every target and class, by the linear program of `lim_cert.programme` put to the given block.

    `inf` where the program is unbounded, 0 where the target has no excitatory sensory synapse."""
    import lim_cert as L

    L.kernel()
    L.SHARED["setting-first"] = setting
    out = np.zeros((len(targets), len(classes)))
    for a, neuron in enumerate(targets):
        for b, name in enumerate(classes):
            out[a, b] = L.programme("first", int(neuron), name)[2]
    assert not np.isnan(out).any(), "a linear program was not solved; it must not be counted as unable to fire first"
    return out


def tally(values: np.ndarray, room: float = 1e-7) -> tuple[list[int], int]:
    """How many targets can fire first in each class (lead above 1), and how many leads lie within `room` of 1."""
    return [int((values[:, b] > 1.0 + room).sum()) for b in range(values.shape[1])], int((np.abs(values - 1.0) <= room).sum())

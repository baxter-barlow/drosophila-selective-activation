"""Writes the small anatomy files that Figs. 1 and 3 draw, from the public skeletons of FlyWire 783.

The skeletons are those of Schlegel et al., Nature 2024 (Zenodo 10.5281/zenodo.10877326, file
sk_lod1_783_healed_ds2.parquet, CC BY 4.0). Step 1 reads that table once (268 million nodes) and keeps the
nodes of the sensory and output neurons and of the few others the figures name, with two projections of
all nodes; it writes a cache outside the repository. Step 2 cuts the cache down to what the figures draw:
line segments of the named neurons and projected densities of the groups, in micrometres.

usage: python -I extract_anatomy.py cache      (step 1; about a minute, 5 GB of input, run with a memory limit)
       python -I extract_anatomy.py figures    (step 2; writes source-data/anatomy.npz)
"""

from __future__ import annotations
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = Path(str(_REPO))
CACHE = Path(str(_REPO / "data/cache/figs-anatomy"))
X_RANGE, Y_RANGE, Z_RANGE, BIN = (100_000, 1_000_000), (0, 450_000), (0, 300_000), 1_000  # nanometres


def cache() -> None:
    import pandas as pd
    import pyarrow.parquet as pq

    ids = pd.read_csv(MAIN / "data/shiu-model/Completeness_783.csv", index_col=0).index.to_numpy()
    description = json.loads((MAIN / "data/fly-runs/stimuli_783.json").read_text())
    named = json.loads((HERE / "source-data/anatomy_neurons.json").read_text())
    extra = [named["fig1"]["target"], named["fig2"]["dominated"], *named["fig2"]["others"], *named["fig3"]["two"], *named["fig3"]["closed"].values()]
    wanted = np.unique(np.concatenate([np.array(description["outputs"]), *[np.array(c["neurons"]) for c in description["channels"]], np.array(extra)]))
    roots = np.sort(ids[wanted])
    table = pq.ParquetFile(MAIN / "data/flywire-skeletons/sk_lod1_783_healed_ds2.parquet")
    front = np.zeros(((Y_RANGE[1] - Y_RANGE[0]) // BIN, (X_RANGE[1] - X_RANGE[0]) // BIN))
    above = np.zeros(((Z_RANGE[1] - Z_RANGE[0]) // BIN, (X_RANGE[1] - X_RANGE[0]) // BIN))
    kept = []
    for batch in table.iter_batches(batch_size=4_000_000):
        x, y, z = (batch.column(name).to_numpy() for name in "xyz")
        neuron = batch.column("neuron").to_numpy()
        ix, iy, iz = ((v - r[0]) // BIN for v, r in ((x, X_RANGE), (y, Y_RANGE), (z, Z_RANGE)))
        inside = (ix >= 0) & (ix < front.shape[1]) & (iy >= 0) & (iy < front.shape[0]) & (iz >= 0) & (iz < above.shape[0])
        np.add.at(front, (iy[inside].astype(int), ix[inside].astype(int)), 1)
        np.add.at(above, (iz[inside].astype(int), ix[inside].astype(int)), 1)
        place = np.searchsorted(roots, neuron)
        place[place >= len(roots)] = 0
        mine = roots[place] == neuron
        if mine.any():
            kept.append({
                "neuron": neuron[mine], "node": batch.column("node_id").to_numpy()[mine], "parent": batch.column("parent_id").to_numpy()[mine],
                "x": x[mine].astype(np.float32), "y": y[mine].astype(np.float32), "z": z[mine].astype(np.float32),
            })
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / "nodes.npz", ids=ids, **{key: np.concatenate([part[key] for part in kept]) for key in kept[0]})
    np.savez_compressed(CACHE / "projections.npz", hxy=front.astype(np.float32), hxz=above.astype(np.float32))
    print("cache written to", CACHE)


def figures() -> None:
    nodes = np.load(CACHE / "nodes.npz")
    ids = nodes["ids"]
    index_of = {int(root): place for place, root in enumerate(ids)}
    neuron = np.array([index_of[int(root)] for root in np.unique(nodes["neuron"])])
    lookup = dict(zip(np.unique(nodes["neuron"]).tolist(), neuron.tolist()))
    model = np.array([lookup[int(root)] for root in nodes["neuron"]])
    order = np.lexsort((nodes["node"], model))
    model, node, parent = model[order], nodes["node"][order], nodes["parent"][order]
    xyz = np.stack([nodes["x"][order], nodes["y"][order], nodes["z"][order]], axis=1) / 1000.0  # micrometres
    starts = np.searchsorted(model, np.arange(len(ids)))
    ends = np.searchsorted(model, np.arange(len(ids)), side="right")

    def segments(which: int) -> np.ndarray:
        """Every node of the neuron joined to its parent: rows of x0, y0, z0, x1, y1, z1 in micrometres."""
        a, b = starts[which], ends[which]
        if a == b:
            return np.zeros((0, 6), dtype=np.float32)
        own, up, at = node[a:b], parent[a:b], xyz[a:b]
        child = np.flatnonzero(up >= 0)
        where = np.searchsorted(own, up[child])
        good = (where < len(own)) & (own[np.minimum(where, len(own) - 1)] == up[child])
        return np.concatenate([at[child[good]], at[where[good]]], axis=1).astype(np.float32)

    def projected(members: np.ndarray) -> np.ndarray:
        """Nodes of a group of neurons counted in bins of one micrometre, seen from the front."""
        shape = ((Y_RANGE[1] - Y_RANGE[0]) // BIN, (X_RANGE[1] - X_RANGE[0]) // BIN)
        image = np.zeros(shape, dtype=np.float32)
        for which in members:
            at = xyz[starts[which]:ends[which]]
            ix = ((at[:, 0] * 1000 - X_RANGE[0]) // BIN).astype(int)
            iy = ((at[:, 1] * 1000 - Y_RANGE[0]) // BIN).astype(int)
            inside = (ix >= 0) & (ix < shape[1]) & (iy >= 0) & (iy < shape[0])
            np.add.at(image, (iy[inside], ix[inside]), 1)
        return image

    description = json.loads((MAIN / "data/fly-runs/stimuli_783.json").read_text())
    named = json.loads((HERE / "source-data/anatomy_neurons.json").read_text())
    sensory = np.unique(np.concatenate([np.array(c["neurons"]) for c in description["channels"]]))
    outputs = np.array(description["outputs"])
    found = lambda members: int(sum(ends[i] > starts[i] for i in members))
    print(f"skeletons found: {found(sensory)} of {len(sensory)} sensory neurons, {found(outputs)} of {len(outputs)} output neurons")
    whole = np.load(CACHE / "projections.npz")
    store = {
        "x_range_um": np.array(X_RANGE) / 1000.0, "y_range_um": np.array(Y_RANGE) / 1000.0,
        "all_front": whole["hxy"].astype(np.float32),
        "sensory_front": projected(sensory), "outputs_front": projected(outputs),
        "organ_front": projected(np.array(named["fig3"]["organ"])),
    }
    groups = {
        "fig1_target": [named["fig1"]["target"]], "fig1_volley": named["fig1"]["volley"],
        "fig3_bristles": named["fig3"]["bristles"], "fig3_two": named["fig3"]["two"], "fig3_closed": list(named["fig3"]["closed"].values()),
    }
    for name, members in groups.items():
        parts = [segments(int(which)) for which in members]
        missing = [int(which) for which, part in zip(members, parts) if len(part) == 0]
        store[name] = np.concatenate(parts)
        store[name + "_owner"] = np.concatenate([np.full(len(part), place, dtype=np.int16) for place, part in enumerate(parts)])
        print(f"{name}: {len(members)} neurons, {len(store[name])} segments" + (f", no skeleton for {missing}" if missing else ""))
    np.savez_compressed(HERE / "source-data" / "anatomy.npz", **store)
    print("source-data/anatomy.npz written,", (HERE / "source-data" / "anatomy.npz").stat().st_size // 1024, "kB")


if __name__ == "__main__":
    {"cache": cache, "figures": figures}[sys.argv[1]]()

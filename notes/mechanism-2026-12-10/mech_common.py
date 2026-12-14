"""What the scripts of notes/mechanism-2026-12-10 share: the published wiring, the labels, the fork's certificates.

W[k, i] is the signed count of synapses from neuron i onto neuron k (the model's own table, version 783).
"""
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[2]
import json
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
MAIN = Path(str(_REPO))
CODE = HERE.parents[1] / "python"                       # this worktree's own copy of the library
RUNS = MAIN / "data" / "fly-runs"
LIMIT = RUNS / "search-2026-12-08" / "sync-probe" / "limit"
DEMO = RUNS / "demo-2026-12-10"
OUT = RUNS / "mechanism-2026-12-10"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))

_S = {}


def brain():
    """The FlyWire wiring as the model runs it, with labels, sensory channels and outputs."""
    if not _S:
        from fly_batch import load_wiring
        d = json.loads((RUNS / "stimuli_783.json").read_text())
        net = load_wiring(MAIN / "data" / "shiu-model", str(d["version"]))
        src = np.repeat(np.arange(net.count, dtype=np.int64), np.diff(net.starts))
        w = sparse.csr_matrix((net.synapses.astype(np.float64), (net.targets, src)), shape=(net.count, net.count))
        lab = json.loads((RUNS / "labels_783.json").read_text())
        channels = [np.array(c["neurons"], dtype=np.int64) for c in d["channels"]]
        names = [c["name"] for c in d["channels"]]
        sensory = np.unique(np.concatenate(channels))
        is_sensory = np.zeros(net.count, bool)
        is_sensory[sensory] = True
        outputs = np.array(d["outputs"], dtype=np.int64)
        is_out = np.zeros(net.count, bool)
        is_out[outputs] = True
        channel_of = np.full(net.count, -1, dtype=np.int64)
        for c, members in enumerate(channels):
            channel_of[members] = c
        _S.update(net=net, w=w, wc=w.tocsc(), channels=channels, names=np.array(names), sensory=sensory, is_sensory=is_sensory,
                  outputs=outputs, is_out=is_out, channel_of=channel_of,
                  type=np.array([x if x else "?" for x in lab["cell_type"]]), superclass=np.array([x or "?" for x in lab["super_class"]]),
                  cellclass=np.array([x or "?" for x in lab["cell_class"]]), side=np.array([x or "?" for x in lab["side"]]),
                  nt=np.array([x or "?" for x in lab["top_nt"]]), root=np.array(lab["root_id"]))
    return _S


def sign():
    """+1 for a neuron whose synapses excite, -1 where they inhibit, 0 where it sends nothing."""
    b = brain()
    if "sign" not in b:
        total = np.asarray(b["w"].sum(axis=0)).ravel()
        b["sign"] = np.sign(total).astype(int)
    return b["sign"]


def certificates(which="all"):
    """The fork's stored certificates: for every neuron the senses touch, who casts the shadow, in five classes."""
    return json.loads((LIMIT / f"lim-first-{which}.json").read_text())


def name(i):
    b = brain()
    s = {"left": "L", "right": "R", "center": "C"}.get(b["side"][i], "?")
    return f"{b['type'][i]}_{s}"

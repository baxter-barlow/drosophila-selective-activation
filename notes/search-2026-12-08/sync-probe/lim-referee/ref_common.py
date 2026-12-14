"""Referee's own loader and helpers. Uses tv_common.network() only for the raw data (allowed by the brief).
Nothing of lim_*.py is imported."""
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[4]
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROBE = HERE.parent
LIMIT = Path(str(_REPO / "data/fly-runs/search-2026-12-08/sync-probe/limit"))


def raw():
    """(count, pre, post, signed counts as int64, sensory ids, output ids, parameters) straight from the stored wiring."""
    sys.path.insert(0, str(PROBE))
    import tv_common as tv
    net = tv.network()
    pre = np.repeat(np.arange(net.count, dtype=np.int64), np.diff(net.starts))
    post = np.asarray(net.targets, dtype=np.int64)
    syn = np.asarray(net.synapses, dtype=np.float64)
    if not np.all(syn == np.round(syn)):
        raise SystemExit("a count is not a whole number")
    sensory = np.unique(np.concatenate(tv.CHANNELS))
    outputs = np.array(tv.DESCRIPTION["outputs"], dtype=np.int64)
    return net, pre, post, np.round(syn).astype(np.int64), sensory, outputs

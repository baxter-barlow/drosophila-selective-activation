"""Synchrony test: what its steps share."""
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[3]
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(str(_REPO / "python"))
R = Path(str(_REPO / "data/fly-runs"))
BASE = R / "search-2026-12-08"
OUT = BASE / "sync-probe" / "test3"
DESCRIPTION = json.loads((R / "stimuli_783.json").read_text())
CHANNELS = [np.array(c["neurons"], dtype=np.int64) for c in DESCRIPTION["channels"]]
NAMES = [c["name"] for c in DESCRIPTION["channels"]]
STATE_RATE, RATES, SECONDS = 150.0, (5.0, 15.0), 60
SEED = 20261209
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def files(s, v=None, f=None):
    """Paths (relative to the data folder search-2026-12-08) of a case's runs and predictions."""
    here = "sync-probe/test3"
    out = dict(state=f"{here}/state_{s}.npz", alone=[f"{here}/alone_{s}_0.npz", f"{here}/alone_{s}_1.npz"])
    if v is not None:
        k = int(round(1000 * f))
        out.update(apart=f"{here}/apart_{s}_{v}_{k}.npz", volley=f"{here}/volley_{s}_{v}_{k}.npz", predict=f"{here}/tv_predict_{s}_{v}_{k}.npz")
    return out


def network():
    from fly_batch import load_wiring
    return load_wiring(ROOT.parent / "data" / "shiu-model", str(DESCRIPTION["version"]))

"""Three brains in one form: what the scripts of this folder share.

F   FlyWire (FAFB) release 783, the wiring of the published model as the project runs it (female).
B   BANC release 888 (female; brain and nerve cord). Read from the user's folder "Neural Control" (read only).
M   male CNS release 1.0 (male; brain and nerve cord). Read from the same folder (read only).

For B and M the published model's recipe is applied as it stands: every connection counts with its number of
synapses, with a minus sign when the sender's predicted transmitter is GABA or glutamate; the same neuron
parameters; nothing fitted and nothing calibrated.

A sensory CLASS is a name that all three annotation tables carry (the rule is `sensory_class` below; it was
fixed from the tables of names alone, before any connection of B or M was read). A PATCH is a class on one
side of the head.
"""
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[2]
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = Path(str(_REPO))
DATA = MAIN / "data"
OUT = DATA / "fly-runs" / "demo-2026-12-10"
OTHER = Path(str(_REPO / "data/other-connectomes"))
sys.path.insert(0, str(MAIN / "python"))
sys.path.insert(0, str(MAIN / "python" / "scripts"))

FACE = {"BM_Ant", "BM_Fr", "BM_FrOr", "BM_InOc", "BM_Oc", "BM_Or", "BM_Vib", "BM"}
EXACT = {"BM_InOm", "BM_Taste", "BM_MaPa", "BM_Hau", "BM_vOcci_vPoOr", "BM_Vt_PoOc", "claw_tpGRN", "dorsal_tpGRN", "TPMN1", "TPMN2",
         "HRN_VP1d", "HRN_VP1l", "HRN_VP4", "HRN_VP5", "TRN_VP1m", "TRN_VP2", "TRN_VP3a"}
PREFIX = (("JO-A", "JO-A"), ("JO-B", "JO-B"), ("JO-C", "JO-C"), ("JO-D", "JO-D"), ("JO-E", "JO-E"), ("JO-F", "JO-F"), ("JO-mz", "JO-mz"),
          ("LB1", "LB1"), ("LB2", "LB2"), ("LB3", "LB3"), ("LB4", "LB4"), ("aPhM", "aPhM"), ("PhG", "PhG"))


def sensory_class(name):
    """The class of a sensory type name, or None. One rule for the three tables."""
    if name is None or not isinstance(name, str) or not name:
        return None
    n = name.replace("auto:", "").strip()
    if n in EXACT:
        return n
    if n in FACE or n.startswith("BM_Ant,"):
        return "BM_face"
    if n in ("BM_dOcci", "BM_dPoOr", "BM_dOcci,BM_dPoOr"):
        return "BM_dOcci_dPoOr"
    if n in ("JO-unclear", "JO"):
        return None
    for start, cls in PREFIX:
        if n.startswith(start):
            return cls
    return None


CLASSES = sorted(EXACT | {"BM_face", "BM_dOcci_dPoOr"} | {c for _, c in PREFIX})


def load(brain):
    """A brain as built by xb_build.py: dict with n, pre, post, syn (signed), and per-neuron lists."""
    z = np.load(OUT / f"brain-{brain}.npz", allow_pickle=False)
    meta = json.loads((OUT / f"brain-{brain}.json").read_text())
    return dict(n=int(z["n"]), pre=z["pre"], post=z["post"], syn=z["syn"], **meta)


def matrix(b):
    """W[k, i]: signed synapses from i onto k (csr)."""
    from scipy import sparse
    return sparse.csr_matrix((b["syn"].astype(np.float64), (b["post"], b["pre"])), shape=(b["n"], b["n"]))


def network(b):
    from tln.spiking import build_spiking
    return build_spiking(b["n"], b["pre"].astype(np.int64), b["post"].astype(np.int64), b["syn"].astype(np.float64))

"""Referee: (1) why no stimulus was found for outputs 90142 (150 a second) and 15291 (gaps of 23 steps); (2) for some of
the train stimuli of j2_stimuli.json, the potential of every neuron that is NOT kicked computed from the kernel by a
formula of my own, step by step (no simulator), up to the first neuron over threshold."""
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[4]
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(_REPO / "python"))
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

import ref_kernel as K
from ref_common import LIMIT
from ref_wiring import Wiring
from tln.spiking import run_trial
from j_edge import table, kicks_of

W = Wiring()
n = W.n
started = time.time()
S_exc = W.S.maximum(0).tocsr()
INH = set(W.inh_cols.tolist())

print("(1) the two outputs with a lead over 1 in L2's programme for which I found no stimulus")
for j, cls, g in ((90142, "150 a second", 66), (15291, "gap of 23 steps", 23)):
    box = K.BOX[cls]
    row = W.S_csr.getrow(j)
    exc = row.indices[row.data > 0]
    cols = np.union1d(exc, W.inh_cols)
    could = np.asarray(W.S[:, exc].sum(axis=1)).ravel() * box
    sub = W.S[:, cols].tocsr()
    gain = np.asarray(sub.getrow(j).todense()).ravel()
    rows = np.flatnonzero((could > K.T) & ~W.is_s); rows = rows[rows != j]
    srows = np.flatnonzero((could > K.T) & W.is_s)
    res0 = linprog(-gain, A_ub=sub[rows], b_ub=np.full(len(rows), K.T), bounds=(0.0, box), method="highs")
    x = res0.x
    # what the sensory neurons get under L2's own pattern: signed, and its exciting part
    signed = np.asarray(W.S[:, cols] @ x).ravel()
    exciting = np.asarray(S_exc[:, cols] @ x).ravel()
    over_signed = np.flatnonzero(W.is_s & (signed > K.T))
    over_exc = np.flatnonzero(W.is_s & (exciting > K.T))
    a1 = sparse.vstack([sub[rows], sub[srows]], format="csr") if len(srows) else sub[rows]
    res1 = linprog(-gain, A_ub=a1, b_ub=np.full(a1.shape[0], K.T), bounds=(0.0, box), method="highs")
    a2 = sparse.vstack([sub[rows], S_exc[srows][:, cols]], format="csr") if len(srows) else sub[rows]
    res2 = linprog(-gain, A_ub=a2, b_ub=np.full(a2.shape[0], K.T), bounds=(0.0, box), method="highs")
    print(f"   output {j}, {cls}: L2's programme {-res0.fun / K.T:.5f}; under its pattern, sensory neurons over T by their signed sum: {len(over_signed)}, by the exciting part alone: {len(over_exc)};"
          f" the programme with every sensory neuron held by its signed sum {-res1.fun / K.T:.5f}; held by the exciting part of what it gets {-res2.fun / K.T:.5f}")

print("(2) train stimuli of j2_stimuli.json: every neuron that is not kicked, by the kernel alone")
stimuli = json.loads((Path(__file__).resolve().parent / "j2_stimuli.json").read_text())
gaps = {"one spike": None, "150 a second": 66, "gap of 23 steps": 23}
done = 0
for rec in stimuli:
    if rec["cls"] == "one spike" or done >= 6 or time.time() - started > 150:
        continue
    j, at = rec["output"], rec["reading"]
    neurons = [t[0] for t in rec["trains"]]
    cols = W.col[np.array(neurons)]
    sub = W.S[:, cols].tocsr()
    touched = np.flatnonzero(np.diff(sub.indptr) > 0)
    sub_t = sub[touched]
    kicked = np.zeros(n, dtype=bool); kicked[np.array(neurons)] = True
    # each carrier's activity (in h units) at every step, from its kicks
    y = np.zeros((len(neurons), at + 3))
    for a, (nn, gg, m, q) in enumerate(rec["trains"]):
        for s, _ in kicks_of(nn, gg, m, q, at):
            lo = s + 19
            if lo < at + 3:
                y[a, lo:] += K.H[1:at + 3 - lo + 1]
    first, who = None, None
    for step in range(at + 3):
        v = 0.275 * (sub_t @ y[:, step])
        over = touched[(v > 7.0) & ~kicked[touched]]
        if len(over):
            first, who = step, over.tolist()
            break
    done += 1
    print(f"   {rec['cls']:16s} output {j:6d}: by the kernel alone the first neuron over threshold that is not kicked is {who} at step {first}; run_trial had the target first alone at step {rec['fires_at']}: agree {who == [j] and first == rec['fires_at']}")
print(f"seconds {time.time() - started:.0f}")

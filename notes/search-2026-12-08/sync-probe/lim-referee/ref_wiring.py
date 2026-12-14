"""Referee's matrices of the stored wiring (sensory senders only) and the grid ladder of first-passage values."""
import numpy as np
from scipy import sparse

import ref_kernel as K
from ref_common import raw


class Wiring:
    def __init__(self):
        self.net, pre, post, syn, self.sensory, self.outputs = raw()
        self.pre, self.post, self.syn = pre, post, syn
        n = self.n = self.net.count
        self.is_s = np.zeros(n, dtype=bool); self.is_s[self.sensory] = True
        self.is_o = np.zeros(n, dtype=bool); self.is_o[self.outputs] = True
        col = np.full(n, -1, dtype=np.int64); col[self.sensory] = np.arange(len(self.sensory))
        m = self.is_s[pre]
        self.S = sparse.csc_matrix((syn[m].astype(np.float64), (post[m], col[pre[m]])), shape=(n, len(self.sensory)))   # S[k, a]: count from sensory[a] onto k
        self.S.sort_indices()
        self.S_csr = self.S.tocsr()
        self.col = col
        neg = np.zeros(n, dtype=bool); neg[pre[syn < 0]] = True
        self.inh_cols = np.flatnonzero(neg[self.sensory])                # columns of the inhibiting sensory neurons
        self.exc_col = ~neg[self.sensory]

    def column(self, a):
        """Receivers and whole-number counts of sensory column a."""
        lo, hi = self.S.indptr[a], self.S.indptr[a + 1]
        return self.S.indices[lo:hi], self.S.data[lo:hi]


GAP = {"one spike": None, "150 a second": 66, "gap of 23 steps": 23, "a spike at every step": 1}
MMAX = {"one spike": 1, "150 a second": 110, "gap of 23 steps": 320, "a spike at every step": 7000}
_LADDER = {}


def ladder(cls, mmax=None):
    """Sorted arrays (value, M, q): the activity (in peaks) of M spikes g apart, q steps after the last has arrived,
    for every (M, q) at which that activity is at least as high as it has ever been before (first-passage values)."""
    key = (cls, mmax)
    if key not in _LADDER:
        g = GAP[cls] or 1
        top_m = mmax or MMAX[cls]
        qmax = 400
        q = np.arange(0, qmax + 1)
        a = np.zeros(qmax + 1)
        before = 0.0                       # the highest activity in all earlier phases (fewer spikes arrived)
        vals, ms, qs = [], [], []
        for m in range(1, top_m + 1):
            a = a + K.HN[np.minimum(q + (m - 1) * g, K.NQ)] * ((q + (m - 1) * g) <= K.NQ)     # activity of m spikes, q after the last arrival
            run = np.maximum.accumulate(a)
            prev = np.concatenate([[before], np.maximum(run[:-1], before)])
            ok = (a >= prev) & (q >= 1) & (a > 0)
            idx = np.flatnonzero(ok)
            vals.append(a[idx]); ms.append(np.full(len(idx), m)); qs.append(q[idx])
            before = max(before, float(a[:g].max()))          # while the next spike has not arrived: q = 0 .. g - 1
        v, mm, qq = np.concatenate(vals), np.concatenate(ms), np.concatenate(qs)
        order = np.argsort(v, kind="stable")
        _LADDER[key] = (v[order], mm[order], qq[order])
    return _LADDER[key]


def kicks_for(carriers, picks, cls, at):
    """picks: for each carrier (M, q). Kicks (step, neuron) that give those values at step `at`."""
    g = GAP[cls] or 1
    return [(int(at - 18 - q - g * s), int(i)) for i, (m, q) in zip(carriers, picks) for s in range(int(m))]

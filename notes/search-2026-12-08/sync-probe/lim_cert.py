"""Development, the wiring only (no run of the brain, no marks; nothing here is evidence): certificates that a
neuron can NEVER be the first to fire. Asked by the user on 2026-12-09 ("Proof of the limit").

The statement (theory-volley-control.md, section 4f, Propositions L1 and L2). Take a set O of neurons that the
stimulus does not touch, and a neuron j of O. Before any neuron of O has spiked, the potential of every k in O is the
same linear reading of the past of the other neurons,

    v_k[n] - rest = weight * sum over i of  c_ki * y_i[n],        y_i[n] >= 0,

because every neuron has the same kernel and every connection the same delay; c_ki is the signed count of synapses
from i onto k, and y_i[n] is the kernel summed over the spikes of i. So if j is the first of O to fire, at step n,
there is a vector y >= 0 over the neurons that may have fired (the carriers C, none of them in O) with

    c_j . y > T      and      c_k . y <= T   for every other k of O          (T = threshold / weight).

If the linear programme   max c_j . y   subject to   c_k . y <= T,  0 <= y_i <= Y_i   has a value of T or less, no
such y exists and j is never the first of O to fire, whatever is stimulated outside O and whenever. Its dual is the
certificate: numbers lambda_k >= 0 with

    T * sum(lambda) + sum over i of  Y_i * max(0, c_ji - sum_k lambda_k c_ki)   <=   T,

a mixture of the other neurons of O whose synapses cover those of j ("j is in the shadow of the others").

Two demands are read here:

    first    O = every neuron that is not sensory, C = the sensory neurons. "j is the first neuron of the brain to
             fire": what "alone in the brain" needs. The box Y is what the stimulus allows: one spike each (1), regular
             or any trains with gaps of 66 steps or more (150 a second), gaps of 23 steps or more, or no bound.
    output   O = the 1,409 outputs, C = every other neuron. "j is the first output to fire": what "the only output
             that fires" needs, with the interior of the brain free. The box is the same for every carrier.

Units: y in units of the kernel's peak, so T is the critical volley (161.6 synapses) and Y = 1 is one spike.

usage: python -I lim_cert.py kernel
       python -I lim_cert.py first <outputs|all> [processes]     -> limit/lim-first-<which>.json
       python -I lim_cert.py output [processes]                  -> limit/lim-output.json
       python -I lim_cert.py design <outputs|all>                -> limit/lim-design-<which>.json   (the other side: L3)
"""
import json
import sys
import time
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tv_common import BASE, CHANNELS, DESCRIPTION, network  # noqa: E402

OUT = BASE / "sync-probe" / "limit"
OUTPUTS = np.array(DESCRIPTION["outputs"], dtype=np.int64)
GAPS = {"one spike": None, "150 a second": 66, "gap of 23 steps": 23, "a spike at every step": 1, "no bound": 0}   # None: Y = 1; 0: unbounded
EPS = 1e-6      # the room left in every line of an unbounded certificate, so that rounding cannot open it
SHARED = {}


def kernel():
    """The model's own kernel, step by step, and what follows from it: the peak, T, and the box for a least gap."""
    if "kernel" not in SHARED:
        p = network().parameters
        keep, fade = np.exp(-p.step / p.membrane), np.exp(-p.step / p.synapse)
        q = np.arange(1, 6001)
        h = (keep ** q - fade ** q) / (p.membrane / p.synapse - 1.0)     # h[q]: the potential q steps after one unit arrives
        peak = float(h.max())
        boxes = {}
        for name, gap in GAPS.items():
            if gap is None:
                boxes[name] = 1.0
            elif gap == 0:
                boxes[name] = np.inf
            else:
                boxes[name] = float(max(h[offset::gap].sum() for offset in range(gap)) / peak)
        SHARED["kernel"] = dict(h=h, peak=peak, at=int(q[h.argmax()]), T=float((p.threshold - p.rest) / p.weight / peak), boxes=boxes,
                                frozen=int(round(p.refractory / p.step)), delay=int(round(p.delay / p.step)))
    return SHARED["kernel"]


def wiring():
    """W[k, i]: the signed count of synapses from i onto k, as csr and csc."""
    if "w" not in SHARED:
        net = network()
        sources = np.repeat(np.arange(net.count, dtype=np.int64), np.diff(net.starts))
        w = sparse.csr_matrix((net.synapses.astype(np.float64), (net.targets, sources)), shape=(net.count, net.count))
        sensory = np.unique(np.concatenate(CHANNELS))
        is_sensory = np.zeros(net.count, dtype=bool)
        is_sensory[sensory] = True
        is_out = np.zeros(net.count, dtype=bool)
        is_out[OUTPUTS] = True
        SHARED.update(net=net, w=w, sensory=sensory, is_sensory=is_sensory, is_out=is_out)
    return SHARED


def setting(demand):
    """The matrix M (rows: the neurons of O, columns: the carriers C), with the names of its rows and columns."""
    key = "setting-" + demand
    if key not in SHARED:
        s = wiring()
        if demand == "first":
            rows = np.flatnonzero(~s["is_sensory"])
            cols = s["sensory"]
        elif demand == "design":          # for a stimulus that is to work: every neuron is a line, the sensory ones too
            rows = np.arange(s["net"].count, dtype=np.int64)
            cols = s["sensory"]
        else:
            rows = OUTPUTS
            cols = np.flatnonzero(~s["is_out"])
        m = s["w"][rows][:, cols].tocsr()
        m.eliminate_zeros()
        mc = m.tocsc()
        negative = np.flatnonzero(np.asarray((mc < 0).sum(axis=0)).ravel() > 0)     # carriers with an inhibiting synapse onto O
        place = np.full(s["net"].count, -1, dtype=np.int64)
        place[rows] = np.arange(len(rows))
        SHARED[key] = dict(m=m, mc=mc, rows=rows, cols=cols, negative=negative, m_negative=mc[:, negative].tocsr(), place=place)
    return SHARED[key]


def bound(m, j, lam_rows, lam, box, T):
    """The certificate's value for ANY lambda >= 0: an upper bound on c_j . y over 0 <= y <= box with c_k . y <= T.

    Over every carrier, not only those a programme was given."""
    residue = np.asarray(m.getrow(j).todense()).ravel()
    if len(lam_rows):
        residue = residue - np.asarray(m[lam_rows].T @ lam).ravel()
    over = np.maximum(residue, 0.0)
    if np.isinf(box):
        return (T * float(lam.sum()) if over.max() <= 0.0 else np.inf), float(over.max())
    return T * float(lam.sum()) + box * float(over.sum()), float(over.max())


def exact(m, j, lam_rows, lam):
    """With lambda as fractions: is sum(lambda) <= 1 and c_ji <= sum_k lambda_k c_ki for every carrier, exactly?"""
    if sum(lam, Fraction(0)) > 1 or any(x < 0 for x in lam):
        return False
    row = m.getrow(j)
    residue = {int(i): Fraction(int(c)) for i, c in zip(row.indices, row.data)}
    for k, x in zip(lam_rows, lam):
        other = m.getrow(int(k))
        for i, c in zip(other.indices, other.data):
            residue[int(i)] = residue.get(int(i), Fraction(0)) - x * int(c)
    return all(r <= 0 for r in residue.values())


def cover(st, j, T, room=EPS):
    """A certificate for the class with no bound, with room EPS in every line: lambda >= 0 over other neurons of O with

        sum_k lambda_k c_ki >= c_ji + EPS      for every carrier i that excites j
        sum_k lambda_k |c_ki| <= |c_ji| - EPS  for every carrier i that inhibits j   (and lambda_k = 0 where i inhibits k and not j)

    and the least sum(lambda). Then c_j . y <= sum(lambda) * max_k c_k . y for EVERY y >= 0: the wiring alone."""
    m, mc = st["m"], st["mc"]
    row = m.getrow(j)
    excite = row.indices[row.data > 0]
    inhibit_j = row.indices[row.data < 0]
    sub = mc[:, excite].tocsr()
    rows = np.flatnonzero(np.asarray(sub.maximum(0).sum(axis=1)).ravel() > 0)
    rows = rows[rows != j]
    if not len(rows):
        return None
    if len(st["negative"]):
        block = st["m_negative"][rows]                                  # rows x inhibiting carriers
        spare = np.isin(st["negative"], inhibit_j)                      # inhibiting carriers that also inhibit j
        foreign = np.asarray(abs(block[:, ~spare]).sum(axis=1)).ravel() > 0
        rows = rows[~foreign]                                           # a neuron that some carrier inhibits and j is spared by: lambda = 0
        if not len(rows):
            return None
    a_exc = m[rows][:, excite]                                          # rows x exciting carriers of j
    gain = row.data[row.data > 0]
    blocks = [-a_exc.T.tocsr()]
    rhs = [-(gain + room)]
    if len(inhibit_j):
        a_inh = abs(m[rows][:, inhibit_j])
        blocks.append(a_inh.T.tocsr())
        rhs.append(np.abs(row.data[row.data < 0]) - room)
    res = linprog(np.ones(len(rows)), A_ub=sparse.vstack(blocks, format="csr"), b_ub=np.concatenate(rhs), bounds=(0.0, None), method="highs")
    if res.status != 0:
        return None
    lam = np.maximum(res.x, 0.0)
    if room == 0.0:
        # A tie: the least sum is 1 and no line has room, so the numbers have to be exact. Take the nearest small
        # fractions and check them with whole numbers; the certificate is kept only if that check holds.
        keep = lam > 1e-9
        fractions = [Fraction(float(x)).limit_denominator(1000) for x in lam[keep]]
        if not exact(m, j, rows[keep], fractions):
            return None
        return rows[keep], np.array([float(x) for x in fractions]), float(sum(fractions, Fraction(0))), [f"{x.numerator}/{x.denominator}" for x in fractions]
    keep = lam > 0
    value, worst = bound(m, j, rows[keep], lam[keep], np.inf, T)
    if not np.isfinite(value):
        return None
    return rows[keep], lam[keep], value / T, None


def one(job):
    demand, j_neuron = job
    k, st = kernel(), setting(demand)
    m, mc, T = st["m"], st["mc"], k["T"]
    j = int(st["place"][j_neuron])
    row = m.getrow(j)
    excite = row.indices[row.data > 0]
    out = {"neuron": int(j_neuron), "synapses": float(row.data[row.data > 0].sum()), "carriers": int(len(excite)), "lead": {}, "bound": {}, "lam": {}, "exact": {}}
    wiring_only = None
    if not len(excite):
        for name in GAPS:
            out["lead"][name], out["bound"][name], out["lam"][name] = 0.0, 0.0, [[], []]
        return out
    sub = mc[:, excite].tocsr()
    could = np.asarray(sub.maximum(0).sum(axis=1)).ravel()      # the exciting synapses every neuron of O has from j's carriers
    could[j] = 0.0
    for name in GAPS:
        box = k["boxes"][name]
        rows = np.flatnonzero(could > 0) if np.isinf(box) else np.flatnonzero(could * box > T)
        if not len(rows):
            lead = np.inf if np.isinf(box) else float(row.data[row.data > 0].sum()) * box / T
            out["lead"][name], out["bound"][name], out["lam"][name] = lead, lead, [[], []]
            continue
        shields = st["negative"][np.unique(st["m_negative"][rows].indices)] if len(st["negative"]) else np.empty(0, dtype=np.int64)
        cols = np.union1d(excite, shields)
        a = mc[:, cols].tocsr()
        gain = np.asarray(a.getrow(j).todense()).ravel()
        res = linprog(-gain, A_ub=a[rows], b_ub=np.full(len(rows), T), bounds=(0.0, None if np.isinf(box) else box), method="highs")
        if res.status == 3:                                       # unbounded: some direction lifts j and no other neuron of O
            out["lead"][name], out["bound"][name], out["lam"][name] = np.inf, np.inf, [[], []]
            continue
        if res.status != 0:
            out["lead"][name], out["bound"][name], out["lam"][name] = np.nan, np.nan, [[], []]
            continue
        lam = np.maximum(-res.ineqlin.marginals, 0.0)
        keep = lam > 1e-12
        value, _ = bound(m, j, rows[keep], lam[keep], box, T)
        out["lead"][name] = float(-res.fun) / T
        lam_rows, lam = rows[keep], lam[keep]
        if np.isinf(box):                                         # the dual of a programme with no bound does not close under rounding: make one with room
            made = cover(st, j, T) if out["lead"][name] <= 1.0 else None
            if (made is None or made[2] > 1.0) and out["lead"][name] <= 1.0:
                tie = cover(st, j, T, room=0.0)                   # a tie: exact fractions
                made = tie if tie is not None else made
            lam_rows, lam, value = (made[0], made[1], made[2] * T) if made is not None else (np.empty(0, dtype=np.int64), np.empty(0), np.inf)
            if made is not None:
                wiring_only = made
                if made[3] is not None:
                    out["exact"][name] = made[3]
        out["bound"][name] = value / T
        out["lam"][name] = [[int(x) for x in st["rows"][lam_rows]], [float(x) for x in lam]]
    if wiring_only is not None:
        # A certificate that needs the counts only holds in every class. Use it where a class's own did not close.
        for name in GAPS:
            if out["lead"][name] <= 1.0 and not out["bound"][name] <= 1.0 - 1e-9 and wiring_only[2] <= 1.0:
                out["bound"][name] = wiring_only[2]
                out["lam"][name] = [[int(x) for x in st["rows"][wiring_only[0]]], [float(x) for x in wiring_only[1]]]
                if wiring_only[3] is not None:
                    out["exact"][name] = wiring_only[3]
    return out


def programme(demand, j_neuron, name, shields=True):
    """The programme's own best pattern for one neuron in one class: (carriers, y, lead). The same programme as in `one`.

    With shields=False the carriers that inhibit are left out, so every carrier in the pattern excites the target."""
    k, st = kernel(), setting(demand)
    m, mc, T, box = st["m"], st["mc"], k["T"], k["boxes"][name]
    j = int(st["place"][j_neuron])
    row = m.getrow(j)
    excite = row.indices[row.data > 0]
    if not len(excite):
        return np.empty(0, dtype=np.int64), np.empty(0), 0.0
    could = np.asarray(mc[:, excite].maximum(0).sum(axis=1)).ravel()
    could[j] = 0.0
    rows = np.flatnonzero(could > 0) if np.isinf(box) else np.flatnonzero(could * box > T)
    if not len(rows):
        full = np.full(len(excite), box)
        return st["cols"][excite], full, (np.inf if np.isinf(box) else float(row.data[row.data > 0].sum()) * box / T)
    guards = st["negative"][np.unique(st["m_negative"][rows].indices)] if shields and len(st["negative"]) else np.empty(0, dtype=np.int64)
    cols = np.union1d(excite, guards)
    a = mc[:, cols].tocsr()
    gain = np.asarray(a.getrow(j).todense()).ravel()
    res = linprog(-gain, A_ub=a[rows], b_ub=np.full(len(rows), T), bounds=(0.0, None if np.isinf(box) else box), method="highs")
    if res.status != 0:
        return st["cols"][cols], np.zeros(len(cols)), (np.inf if res.status == 3 else np.nan)
    return st["cols"][cols], np.maximum(res.x, 0.0), float(-res.fun) / T


def summary(demand, results):
    k = kernel()
    print(f"   boxes (in peaks of one spike): " + "; ".join(f"{name} {box:.4g}" for name, box in k["boxes"].items()))
    for name in GAPS:
        lead = np.array([r["lead"][name] for r in results])
        cert = np.array([r["bound"][name] for r in results])
        can = int((lead > 1.0).sum())
        print(f"   {name:16s}: the programme lifts the target over every other neuron (lead over 1): {can} of {len(results)};"
              f" certified never first (the certificate's own value 1 or less): {int((cert <= 1.0).sum())}, under 1 by a billionth or more: {int((cert <= 1.0 - 1e-9).sum())};"
              f" programme says no and the certificate does not close: {int(((lead <= 1.0) & ~(cert <= 1.0)).sum())}; not solved: {int(np.isnan(lead).sum())}")
        fin = lead[np.isfinite(lead)]
        if len(fin):
            print(f"      lead, quartiles of the finite ones: {np.quantile(fin, [0.25, 0.5, 0.75]).round(3)}; without bound: {int(np.isinf(lead).sum())}")


def main():
    what = sys.argv[1]
    if what == "kernel":
        k = kernel()
        s = wiring()
        w = s["w"]
        whole = bool(np.all(w.data == np.round(w.data)))
        signs = sparse.csc_matrix(w)
        mixed = int(((np.asarray((signs > 0).sum(axis=0)).ravel() > 0) & (np.asarray((signs < 0).sum(axis=0)).ravel() > 0)).sum())
        print(f"kernel: peak {k['peak']:.9f} at step {k['at']}; T = {k['T']:.6f} synapses at the peak; frozen {k['frozen']} steps, delay {k['delay']} steps")
        print("boxes: " + "; ".join(f"{name} {box:.6g}" for name, box in k["boxes"].items()))
        print(f"wiring: {s['net'].count} neurons, {w.nnz} connections, counts whole numbers: {whole}; neurons with synapses of both signs: {mixed}")
        print(f"sensory {len(s['sensory'])}; outputs {len(OUTPUTS)}; outputs that are sensory: {int(s['is_sensory'][OUTPUTS].sum())}")
        for demand in ("first", "output"):
            st = setting(demand)
            print(f"{demand}: O has {len(st['rows'])} neurons, {len(st['cols'])} carriers, {st['m'].nnz} connections; carriers with an inhibiting synapse onto O: {len(st['negative'])}")
        return
    if what == "design":
        # The other side (Proposition L3): the programme with every neuron held, the sensory ones too, and no carrier
        # that inhibits. A lead over 1 here is a stimulus that makes the neuron the first to fire.
        which = sys.argv[2]
        st = setting("first")
        touched = st["rows"][np.asarray(st["m"].maximum(0).sum(axis=1)).ravel() > 0]
        targets = touched[wiring()["is_out"][touched]] if which == "outputs" else touched
        started = time.time()
        results = [{"neuron": int(j), "lead": {name: float(programme("design", int(j), name, shields=False)[2]) for name in GAPS}} for j in targets]
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"lim-design-{which}.json").write_text(json.dumps(results))
        print(f"lim-design-{which}: {len(targets)} targets, {time.time() - started:.0f} s")
        for name in GAPS:
            lead = np.array([r["lead"][name] for r in results])
            print(f"   {name:22s}: a stimulus that makes it the first exists (lead over 1, every neuron held, no inhibiting carrier): {int((lead > 1.0).sum())};"
                  f" over 1 by a millionth: {int((lead > 1.0 + 1e-6).sum())}; by a tenth: {int((lead > 1.1).sum())}")
        return
    demand = what
    if demand == "first":
        which = sys.argv[2]
        processes = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        st = setting("first")
        touched = st["rows"][np.asarray(st["m"].maximum(0).sum(axis=1)).ravel() > 0]
        targets = touched[wiring()["is_out"][touched]] if which == "outputs" else touched
        name = f"lim-first-{which}"
    else:
        processes = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        targets = OUTPUTS
        name = "lim-output"
    kernel()
    started = time.time()
    jobs = [(demand, int(j)) for j in targets]
    if processes > 1:
        with Pool(processes) as pool:
            results = pool.map(one, jobs, chunksize=8)
    else:
        results = [one(job) for job in jobs]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps({"kernel": {key: kernel()[key] for key in ("peak", "at", "T", "boxes", "frozen", "delay")}, "results": results}))
    print(f"{name}: {len(targets)} targets, {time.time() - started:.0f} s")
    summary(demand, results)


if __name__ == "__main__":
    main()

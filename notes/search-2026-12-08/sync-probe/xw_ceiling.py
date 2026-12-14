"""The ceiling of a neuron: a number of the wiring that holds no threshold, no weight and no time constant
(marks XW1 to XW5 of marks-xw1.md; the statements are in theory-one-frame.md). No brain is run here.

From rest every neuron that the stimulus does not touch reads ONE vector of activity through its own row of synapse
counts (the fork's L0, section 4f of theory-volley-control.md). So "can j be made the first to fire by stimulated
neurons that each give at most Y" is a question about T / Y alone, and for each neuron there is one number

    ceiling(j) = max { c_j . z :  0 <= z <= 1,   c_k . z <= c_j . z  for every other judged neuron k }

(the most synapses j can be given while no other neuron is given more; 0 if no z gives j strictly more than every
other), with: j can be first in the class with box Y exactly when T / Y < ceiling(j). Its dual form:

    ceiling(j) = min over beta >= 0, sum(beta) < 1 of  || (c_j - sum_k beta_k c_k)_+ ||_1 / (1 - sum(beta)).

Two sets of actuators:
    senses     the 5,791 sensory neurons; judged: every neuron that is not sensory (the fork's setting "first").
    partners   an output's own exciting partners that are not outputs; judged: every neuron of the brain.

The wiring and the kernel are the fork's (lim_cert.wiring, lim_cert.setting, lim_cert.kernel: read only, called and
not changed).

usage: python -I xw_ceiling.py compute <processes>     -> frame/xw-ceiling.json
       python -I xw_ceiling.py read                    -> the marks XW1 to XW5, and the curves
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy import sparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lim_cert  # noqa: E402   (the fork's module, as it stands)

OUT = lim_cert.BASE / "sync-probe" / "frame"
FORK = lim_cert.BASE / "sync-probe" / "limit" / "lim-first-outputs.json"
LOOK = lim_cert.BASE / "sync-probe" / "contrast" / "xa-actuators-look4.json"
STRICT = 1e-6                 # the strict programme asks c_k . z (1 + STRICT) <= c_j . z
NEW_BOXES = (2.0, 8.0)        # XW4: two classes nobody has computed, fixed in the marks
SHARED = {}


def lead_programme(a, gain, rows, margin):
    """max t  with  gain . z = t,  (1 + margin) a[rows] . z <= t,  0 <= z <= 1.  Returns t, z, and the duals of the lines."""
    n = len(gain)
    if len(rows) == 0:
        z = (gain > 0).astype(float)
        return float(gain @ z), z, np.empty(0)
    cost = np.zeros(n + 1)
    cost[-1] = -1.0
    a_eq = sparse.csr_matrix(np.concatenate([gain, [-1.0]])[None, :])
    a_ub = sparse.hstack([a[rows] * (1.0 + margin), sparse.csr_matrix(-np.ones((len(rows), 1)))], format="csr")
    res = linprog(cost, A_ub=a_ub, b_ub=np.zeros(len(rows)), A_eq=a_eq, b_eq=[0.0], bounds=[(0.0, 1.0)] * n + [(0.0, None)], method="highs")
    if res.status != 0:
        return float("nan"), np.zeros(n), np.empty(0)
    return float(-res.fun), np.clip(res.x[:n], 0.0, 1.0), np.maximum(-res.ineqlin.marginals, 0.0)


def box_programme(a, gain, could, j, box, T):
    """The fork's programme of L2 with code of this session: the most j can get while every other judged neuron
    stays at T or less, each actuator between 0 and box. Returns the lead (value / T)."""
    rows = np.flatnonzero(could * box > T)
    rows = rows[rows != j]
    if len(rows) == 0:
        return float(np.maximum(gain, 0).sum()) * box / T
    res = linprog(-gain, A_ub=a[rows], b_ub=np.full(len(rows), T), bounds=(0.0, box), method="highs")
    return float(-res.fun) / T if res.status == 0 else float("nan")


def senses(j_neuron):
    """The ceiling of one output over the sensory neurons, proved from both sides; and its leads at the two new boxes."""
    k, st = lim_cert.kernel(), lim_cert.setting("first")
    m, mc, T = st["m"], st["mc"], k["T"]
    j = int(st["place"][j_neuron])
    row = m.getrow(j)
    excite = row.indices[row.data > 0]
    out = dict(neuron=int(j_neuron), supply=float(row.data[row.data > 0].sum()), carriers=int(len(excite)), weak=0.0, strict=0.0,
               lower=0.0, upper=0.0, worst=0.0, mixture=0, leads={str(b): 0.0 for b in NEW_BOXES})
    if not len(excite):
        return out
    sub = mc[:, excite].tocsr()
    could = np.asarray(sub.maximum(0).sum(axis=1)).ravel()
    could[j] = 0.0
    rows = np.flatnonzero(could > 0)
    shields = st["negative"][np.unique(st["m_negative"][rows].indices)] if len(st["negative"]) and len(rows) else np.empty(0, dtype=np.int64)
    cols = np.union1d(excite, shields)
    a = mc[:, cols].tocsr()
    gain = np.asarray(a.getrow(j).todense()).ravel()
    weak, z, lam = lead_programme(a, gain, rows, 0.0)
    strict, _, _ = lead_programme(a, gain, rows, STRICT)
    out["weak"], out["strict"] = weak, strict
    # from below: the programme's z against the WHOLE matrix (every judged neuron, every sensory neuron)
    full = np.zeros(m.shape[1])
    full[cols] = z
    readings = np.asarray(m @ full).ravel()
    mine = float(readings[j])
    readings[j] = -np.inf
    out["lower"], out["worst"] = mine, float(readings.max() - mine)
    # from above: the dual form, with beta = lambda / (1 + sum lambda), over EVERY sensory neuron
    total = float(lam.sum())
    beta = lam / (1.0 + total)
    keep = beta > 0
    residue = np.asarray(row.todense()).ravel()
    if keep.any():
        residue = residue - np.asarray(m[rows[keep]].T @ beta[keep]).ravel()
    out["upper"] = float(np.maximum(residue, 0.0).sum()) * (1.0 + total)
    out["mixture"] = int(keep.sum())
    for box in NEW_BOXES:
        out["leads"][str(box)] = box_programme(a, gain, could, j, box, T)
    return out


def partners(x):
    """The ceiling of one output over its own exciting partners that are not outputs; every neuron judged."""
    s = lim_cert.wiring()
    if "wc" not in SHARED:
        SHARED["wc"] = s["w"].tocsc()
    w, wc = s["w"], SHARED["wc"]
    row = w.getrow(int(x))
    exciting = row.indices[row.data > 0]
    cols = exciting[~s["is_out"][exciting]]
    out = dict(neuron=int(x), partners=int(len(cols)), supply=float(row.data[(row.data > 0) & ~s["is_out"][row.indices]].sum()), weak=0.0, strict=0.0, worst=0.0, used=0)
    if not len(cols):
        return out
    a = wc[:, cols].tocsr()
    gain = np.asarray(a.getrow(int(x)).todense()).ravel()
    could = np.asarray(a.maximum(0).sum(axis=1)).ravel()
    could[int(x)] = 0.0
    rows = np.flatnonzero(could > 0)
    weak, z, _ = lead_programme(a, gain, rows, 0.0)
    strict, _, _ = lead_programme(a, gain, rows, STRICT)
    readings = np.asarray(a @ z).ravel()
    mine = float(readings[int(x)])
    readings[int(x)] = -np.inf
    out.update(weak=weak, strict=strict, worst=float(readings.max() - mine), used=int((z > 1e-6).sum()))
    return out


def compute():
    processes = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    began = time.time()
    outputs = [int(x) for x in lim_cert.OUTPUTS]
    with Pool(processes) as pool:
        by_senses = pool.map(senses, outputs, chunksize=8)
        print(f"senses: {len(by_senses)} outputs, {time.time() - began:.0f} s", flush=True)
        by_partners = pool.map(partners, outputs, chunksize=8)
        print(f"partners: {len(by_partners)} outputs, {time.time() - began:.0f} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    k = lim_cert.kernel()
    (OUT / "xw-ceiling.json").write_text(json.dumps(dict(T=k["T"], boxes=k["boxes"], senses=by_senses, partners=by_partners)))
    print(f"written: {OUT / 'xw-ceiling.json'}", flush=True)


def ceiling_of(r):
    """The ceiling: the weak programme's value where a strict lead exists, else 0."""
    return r["weak"] if r["strict"] > 0.5 * r["weak"] and r["weak"] > 0 else 0.0


def read():
    d = json.loads((OUT / "xw-ceiling.json").read_text())
    T, boxes = d["T"], d["boxes"]
    stored_leads = {r["neuron"]: r["lead"] for r in json.loads(FORK.read_text())["results"]}
    fork = {r["neuron"]: {"lead": stored_leads.get(r["neuron"], {})} for r in d["senses"]}       # the fork lists the 747 outputs the senses excite; the others have a lead of 0
    rows = d["senses"]
    ceil = np.array([ceiling_of(r) for r in rows])
    odd = [r["neuron"] for r in rows if r["weak"] > 0 and 0.5 * r["weak"] < r["strict"] < 0.999 * r["weak"]]
    print(f"T = {T:.6f}; outputs {len(rows)}; with an exciting sensory synapse {sum(1 for r in rows if r['carriers'])}; "
          f"weak programme above 0: {sum(1 for r in rows if r['weak'] > 0)}; ceiling above 0 (a strict lead exists): {int((ceil > 0).sum())}; "
          f"strict programme between 0.5 and 0.999 of the weak one: {len(odd)} {odd[:8]}")
    # XW1 and XW2
    print("XW1, XW2: the ceiling against the fork's stored lead, class by class")
    wrong_total, ties_total = 0, 0
    for name in ("one spike", "150 a second", "gap of 23 steps", "a spike at every step"):
        box = boxes[name]
        lead = np.array([fork[r["neuron"]]["lead"].get(name, 0.0) for r in rows])
        mine = ceil * box / T
        tie = (np.abs(mine - 1) < 1e-6) | (np.abs(lead - 1) < 1e-6)
        wrong = ((lead > 1) != (mine > 1)) & ~tie
        wrong_total += int(wrong.sum())
        ties_total += int(tie.sum())
        print(f"   {name:22s} box {box:8.3f}  T/Y {T / box:8.3f}   stored lead over 1: {int((lead > 1).sum()):4d}   ceiling over T/Y: {int((mine > 1).sum()):4d}   "
              f"disagree: {int(wrong.sum())}   ties set aside: {int(tie.sum())} {[rows[i]['neuron'] for i in np.flatnonzero(tie)][:6]}")
    lead = np.array([fork[r["neuron"]]["lead"].get("no bound", 0.0) for r in rows])
    print(f"   {'no bound':22s}                              stored lead over 1: {int((lead > 1).sum()):4d}   ceiling over 0:   {int((ceil > 0).sum()):4d}   "
          f"disagree: {int(((lead > 1) != (ceil > 0)).sum())}")
    print(f"   XW1: disagreements among {4 * len(rows)} pairs: {wrong_total} (ties set aside: {ties_total})")
    # XW3
    have = [r for r in rows if ceiling_of(r) > 0]
    gap = np.array([abs(r["upper"] - r["lower"]) / r["weak"] for r in have])
    low = np.array([abs(r["lower"] - r["weak"]) / r["weak"] for r in have])
    worst = np.array([r["worst"] for r in have])
    print(f"XW3: {len(have)} ceilings; from below (the programme's z against every judged neuron): largest excess of another neuron over the target "
          f"{worst.max():.2e} synapses, value against the programme's {low.max():.2e}; from above (the dual form over every sensory neuron): "
          f"largest relative gap between the two bounds {gap.max():.2e}; within 1e-6: {int((gap < 1e-6).sum())} of {len(have)}")
    sizes = np.array([r["mixture"] for r in have])
    print(f"   neurons in the mixture of the dual form, quartiles: {np.quantile(sizes, [0.25, 0.5, 0.75]).tolist()}; none (the ceiling is the whole supply): {int((sizes == 0).sum())}")
    # XW4
    print("XW4: two boxes nobody had computed")
    for box in NEW_BOXES:
        lead = np.array([r["leads"][str(box)] for r in rows])
        mine = ceil * box / T
        tie = (np.abs(mine - 1) < 1e-6) | (np.abs(lead - 1) < 1e-6)
        wrong = ((lead > 1) != (mine > 1)) & ~tie
        print(f"   box {box:4.1f}  T/Y {T / box:8.3f}   predicted from the ceilings: {int((mine > 1).sum()):4d}   the programme of L2: {int((lead > 1).sum()):4d}   "
              f"disagree: {int(wrong.sum())}   ties set aside: {int(tie.sum())}")
    # XW5
    stored = {r["output"]: r for r in json.loads(LOOK.read_text())}
    prows = d["partners"]
    pceil = np.array([ceiling_of(r) for r in prows])
    pweak = np.array([r["weak"] for r in prows])
    f161 = np.array([stored[r["neuron"]]["partners_strict"] for r in prows])
    a = int(((f161 >= 162.0) & (pweak < 162.0 - 1e-6)).sum())
    b = int(((pweak < 161.0 - 1e-6) & (f161 >= 161.0)).sum())
    print(f"XW5: partners, {len(prows)} outputs: stored F(161) at 162 or more: {int((f161 >= 162).sum())}; of those with a ceiling under 162: {a}; "
          f"ceiling under 161: {int((pweak < 161 - 1e-6).sum())}, of those with stored F(161) at 161 or more: {b}; "
          f"largest excess of another neuron over the target in the programme's z: {max(r['worst'] for r in prows):.2e}")
    print(f"   partners: ceiling over T: {int((pceil > T).sum())} of {len(prows)}; a strict lead exists for {int((pceil > 0).sum())}; "
          f"weak programme above 0 but no strict lead: {int(((pweak > 0) & (pceil == 0)).sum())}")
    # the curves (development; not a mark)
    supply = np.array([r["supply"] for r in rows])
    psupply = np.array([r["supply"] for r in prows])
    grid = [1, 2, 3, 5, 8, 11.7, 16, 23, 33, 50, 80, 120, 161.63, 240, 320, 480, 640, 1000, 2000]
    print("curves (development): outputs of 1,409 whose ceiling lies over tau; in brackets, whose whole supply does")
    print("   tau       senses            partners")
    for tau in grid:
        print(f"   {tau:7.2f}   {int((ceil > tau).sum()):4d} ({int((supply > tau).sum()):4d})     {int((pceil > tau).sum()):4d} ({int((psupply > tau).sum()):4d})")
    for label, c, sup in (("senses", ceil, supply), ("partners", pceil, psupply)):
        pos = c > 0
        share = c[pos] / sup[pos]
        print(f"   {label}: ceiling over 0 for {int(pos.sum())}; ceiling as a share of the supply, quartiles {np.round(np.quantile(share, [0.25, 0.5, 0.75]), 3).tolist()}; "
              f"ceilings, quartiles {np.round(np.quantile(c[pos], [0.25, 0.5, 0.75]), 1).tolist()}, largest {c.max():.1f}")


if __name__ == "__main__":
    {"compute": compute, "read": read}[sys.argv[1]]()

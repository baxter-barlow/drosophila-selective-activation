"""The touch gate of the antenna: one test, the same for every brain (brains.py). Developed on F; frozen before B and M were read.

lines   For every output, a whole-number programme (the project's command of one neuron, its K7): the fewest neurons of ONE sense
        whose regular trains at 150 a second hold the output over threshold and every other neuron of the brain under it, the
        output's own sending counted. Two sets of lines: from Johnston's organ only (hearing, wind) and from head bristles only.
        A line counts if in the run the output fires 3 times or more in 100 to 500 ms.
veto    The line's rate with a second sense added (all its neurons, trains by chance at 150 a second, three draws). Shut: a fifth
        of the rate alone or less.
carrier The same with neurons silenced: every inhibiting neuron of the lineage WEDa1; random sets of other touch-driven inhibitors.
every   The programme with rooms (universal.py): what the touch-driven neurons of WEDa1, firing alone, take away for EVERY stimulus.

usage: python gate_test.py F|B|M [processes]
"""
import collections, json, sys, time
from multiprocessing import Pool
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
import brains, mech_common as M
from fast import regular, chance

X = sys.argv[1]; NP = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 8
b = brains.load(X); w, wc, T = b["w"], b["wc"], b["T"]
keep, fade = np.exp(-0.1 / 20), np.exp(-0.1 / 5); _q = np.arange(1, 6001); H = (keep ** _q - fade ** _q) / 3.0; HS = H.max()
def train(gap):
    L = np.array([H[o::gap].sum() for o in range(gap)]) / HS; return float(L.min()), float(L.max())
Q, P = train(66)
STEPS, FROM, SEEDS = 5000, 1000, (1, 2, 3)
E = None


def engine():
    global E
    if E is None: E = brains.engine(b)
    return E


def make(a):
    """One line: output j from the sensory neurons S (a name of a group)."""
    j, group = a; S = GROUP[group]; row = np.asarray(w[j][:, S].todense()).ravel(); ex = np.flatnonzero(row > 0)
    if row[ex].sum() * Q < 1.02 * T: return None
    cols = S[ex]; sub = wc[:, cols].tocsr(); pos = sub.maximum(0)
    send = np.maximum(np.asarray(wc[:, j].todense()).ravel(), 0) * 1.9
    could = P * np.asarray(pos.sum(axis=1)).ravel() + send; could[j] = 0; k = np.flatnonzero(could >= 0.97 * T)
    c = row[ex]; cons = [LinearConstraint((Q * c)[None, :], lb=1.02 * T, ub=np.inf), LinearConstraint((P * c)[None, :], lb=-np.inf, ub=1.5 * T)]
    if len(k):
        if (send[k] >= 0.97 * T).any(): return None
        cons.append(LinearConstraint(P * pos[k].toarray(), lb=-np.inf, ub=0.97 * T - send[k]))
    r = milp(c=np.ones(len(ex)), constraints=cons, integrality=np.ones(len(ex)), bounds=Bounds(0, 1), options=dict(time_limit=20))
    if r.x is None: return None
    return int(j), group, [int(x) for x in cols[np.round(r.x) > 0]]


def rate(F, j, kicks, sil=None):
    c, s = F.run(STEPS, kicks, silenced=sil, record=True); return int(((s[:, 1] == j) & (s[:, 0] >= FROM)).sum()), c


def probe(L, seed): return regular(L[2], STEPS, np.random.default_rng([11, L[0], seed]))
def cond(members, L, seed, tag, hz=150.0): return chance(np.setdiff1d(members, L[2]), STEPS, hz, np.random.default_rng([12, seed, tag]))


def alone(i):
    F = engine(); L = LINES[i]; o = []; other = []
    for s in SEEDS:
        r, c = rate(F, L[0], probe(L, s)); c = c.copy(); c[L[2]] = 0; c[L[0]] = 0; o.append(r); other.append(int((c > 0).sum()))
    return np.mean(o), np.mean(other)


def veto(a):
    i, members, tag, sil, seeds = a; F = engine(); L = LINES[i]
    return np.mean([rate(F, L[0], np.concatenate([probe(L, s), cond(members, L, s, tag)]), sil)[0] for s in seeds])


def silent_alone(a):
    i, sil = a; F = engine(); L = LINES[i]; return np.mean([rate(F, L[0], probe(L, s), sil)[0] for s in SEEDS])


def drive(s): return engine().run(STEPS, chance(b["touch"], STEPS, 150.0, np.random.default_rng([12, s, 0]))) / (STEPS * 1e-4)


ROWS = np.flatnonzero((b["role"] != "sensory") & (b["role"] != "sensory_other")); CARR = np.flatnonzero(b["role"] == "sensory")
A = w[ROWS][:, CARR].tocsr(); AC = A.tocsc(); PLACE = np.full(b["n"], -1); PLACE[ROWS] = np.arange(len(ROWS))
NEG = np.flatnonzero(np.asarray((AC < 0).sum(axis=0)).ravel() > 0); AN = AC[:, NEG].tocsr(); ROOM = {}


def lead(a):
    tag, j = a; lo, hi, drop = ROOM[tag]; J = PLACE[j]; r = A.getrow(J); ex = r.indices[r.data > 0]
    if not len(ex): return tag, j, 0.0
    could = np.asarray(AC[:, ex].maximum(0).sum(axis=1)).ravel() * P; could[J] = 0; could[drop] = 0; k = np.flatnonzero(could > hi)
    if not len(k): return tag, j, float(r.data[r.data > 0].sum() * P / lo[J])
    sh = NEG[np.unique(AN[k].indices)] if len(NEG) else np.empty(0, int); cols = np.union1d(ex, sh); a_ = AC[:, cols].tocsr(); g = np.asarray(a_.getrow(J).todense()).ravel()
    s = linprog(-g, A_ub=a_[k], b_ub=hi[k], bounds=(0, P), method="highs"); return tag, j, float(-s.fun / lo[J]) if s.status == 0 else float("nan")


def rooms(G, gap):
    q, p = train(gap); inh = -np.asarray(w[:, G].minimum(0).sum(axis=1)).ravel()[ROWS]; return T + q * inh, T + p * inh, PLACE[G]


GROUP = {"JO": b["jo"], "bristles": np.union1d(b["touch"], b["bristles"])}
if __name__ == "__main__":
    t0 = time.time(); out = {"brain": X}; say = lambda *x: print(*x, f"[{time.time() - t0:.0f} s]", flush=True)
    with Pool(NP) as p: LINES = [x for x in p.map(make, [(int(j), g) for g in GROUP for j in b["outputs"]], chunksize=8) if x]
    say(f"{X}: sets found: JO {sum(L[1] == 'JO' for L in LINES)}, bristles {sum(L[1] == 'bristles' for L in LINES)}")
    with Pool(NP) as p:
        al = p.map(alone, range(len(LINES)), chunksize=4); ok = [i for i, (r, o) in enumerate(al) if r >= 3]
        J = [i for i in ok if LINES[i][1] == "JO"]; Bz = [i for i in ok if LINES[i][1] == "bristles"]; base = {i: al[i][0] for i in ok}
        clean = lambda I: sum(al[i][1] == 0 for i in I)
        say(f"lines that fire: from JO {len(J)} (nothing else in the brain fires: {clean(J)}), from bristles {len(Bz)} ({clean(Bz)})")
        # 1 the veto and its direction
        v = dict(zip(J, p.map(veto, [(i, b["touch"], 0, None, SEEDS) for i in J], chunksize=4))); shut = [i for i in J if v[i] <= 0.2 * base[i]]
        jc = sorted({str(x)[:4] for x in b["raw"][b["jo"]] if len(str(x)) > 3 and str(x)[:4] in ("JO-A", "JO-B", "JO-C", "JO-D", "JO-E", "JO-F", "JO-m")})
        back = {c: p.map(veto, [(i, b["jo"][np.char.startswith(b["raw"][b["jo"]].astype(str), c)], 50 + q, None, (1,)) for i in Bz], chunksize=4) for q, c in enumerate(jc)}
        bs = {c: float(np.mean([x <= 0.2 * base[i] for x, i in zip(xs, Bz)])) for c, xs in back.items()}; allb = p.map(veto, [(i, b["jo"], 60, None, SEEDS) for i in Bz], chunksize=4); bsa = float(np.mean([x <= 0.2 * base[i] for x, i in zip(allb, Bz)]))
        say(f"VETO touch shuts {len(shut)} of {len(J)} JO lines ({len(shut) / max(len(J), 1):.3f}); raises to 1.5 times {sum(v[i] >= 1.5 * base[i] for i in J)}; back: a JO class shuts a bristle line in {np.mean(list(bs.values())):.3f} (by class { {c: round(x, 3) for c, x in bs.items()} }); all of JO at once {bsa:.3f}")
        # 2 is it this sense? every other sensory label as the second sense, one draw
        lab = collections.defaultdict(list)
        for i in np.flatnonzero((b["role"] == "sensory") & (b["raw"] != "") & ~np.isin(np.arange(b["n"]), b["jo"])): lab[str(b["raw"][i])].append(i)
        lab = {k: np.array(x) for k, x in lab.items() if len(x) >= 2}; tl = str(b["raw"][b["touch"][0]]); R = p.map(veto, [(i, m, 100 + q, None, (1,)) for q, m in enumerate(lab.values()) for i in J], chunksize=32)
        sh = {k: float(np.mean([R[q * len(J) + z] <= 0.2 * base[i] for z, i in enumerate(J)])) for q, k in enumerate(lab)}; order = sorted(sh, key=lambda k: -sh[k])
        say(f"SENSE rank of touch ({tl}) among {len(sh)} senses: {order.index(tl) + 1}; the first eight: {[(k, len(lab[k]), round(sh[k], 2)) for k in order[:8]]}")
        # 3 the carrier
        d = np.mean(p.map(drive, SEEDS), 0); wed = np.flatnonzero((b["lineage"] == "WEDa1") & (b["sign"] < 0)); inh = np.flatnonzero((b["sign"] < 0) & ~np.isin(b["role"], ["sensory", "sensory_other"]))
        jj = np.array([LINES[i][0] for i in shut]); Wd = -np.minimum(np.asarray(w[jj][:, inh].todense()), 0) * d[inh]; fl = collections.Counter()
        for k, z in zip(inh, Wd.sum(0)): fl[str(b["lineage"][k]) or "none"] += float(z)
        tot = sum(fl.values()) or 1; hot = wed[d[wed] >= 5]; oth = inh[(d[inh] >= 5) & (b["lineage"][inh] != "WEDa1")]; rng = np.random.default_rng(4)
        arms = {"WEDa1": wed, **{f"random {q + 1}": rng.choice(oth, min(len(hot), len(oth)), replace=False) for q in range(6)}, "all others that touch drives": oth}; rel = {}
        for a, s in arms.items():
            x = p.map(veto, [(i, b["touch"], 0, s, SEEDS) for i in shut], chunksize=2); y = p.map(silent_alone, [(i, s) for i in shut], chunksize=2); rel[a] = [i for i, e, f in zip(shut, x, y) if f >= 1.5 and e >= 0.5 * f]
        say(f"CARRIER touch drives {len(hot)} WEDa1 and {len(oth)} other inhibiting neurons at 5/s or more; inhibition delivered to the shut lines by lineage { {k: round(z / tot, 3) for k, z in fl.most_common(6)} }; released of {len(shut)}: { {a: len(x) for a, x in rel.items()} }")
        say("   touch-driven WEDa1:", [(brains.name(b, i), str(b["fly"][i]), int(d[i])) for i in hot])
        # 4 for every stimulus
        ROOM["rest"] = (np.full(len(ROWS), T), np.full(len(ROWS), T), np.empty(0, int))
    with Pool(NP) as p: L0 = {j: x for _, j, x in p.map(lead, [("rest", int(j)) for j in b["outputs"]], chunksize=8)}
    can = [j for j, x in L0.items() if x > 1]; s_ = lambda j, S: float(w[j][:, S].maximum(0).sum()); ant = [j for j in can if s_(j, b["jo"]) >= 0.5 * s_(j, CARR)]
    ROOM["gate"] = rooms(hot, 110)
    with Pool(NP) as p: L1 = {j: x for _, j, x in p.map(lead, [("gate", j) for j in can], chunksize=8)}
    la = [j for j in ant if L1[j] <= 1]; lo = [j for j in can if j not in set(ant) and L1[j] <= 1]
    say(f"EVERY outputs some stimulus can command from rest {len(can)} ({len(ant)} antennal); lost for every stimulus with the {len(hot)} touch-driven WEDa1 neurons at 91/s: antennal {len(la)} of {len(ant)}, others {len(lo)} of {len(can) - len(ant)}: {sorted(brains.name(b, j) for j in la + lo)}")
    out.update(lines=[(brains.name(b, LINES[i][0]), LINES[i][1], len(LINES[i][2]), float(base[i]), float(v.get(i, -1))) for i in ok], nJ=len(J), shut=len(shut), back=bs, back_all=bsa, senses=sh, touch_label=tl, rank=order.index(tl) + 1, lineages={k: z / tot for k, z in fl.items()},
               released={a: len(x) for a, x in rel.items()}, released_names=sorted(brains.name(b, LINES[i][0]) for i in rel["WEDa1"]), hot=len(hot), others=len(oth), can=len(can), antennal=len(ant), lost_antennal=len(la), lost_other=len(lo))
    json.dump(out, open(M.OUT / f"gate-test-{X}.json", "w")); say("shut:", sorted(brains.name(b, LINES[i][0]) for i in shut)); say("not shut:", sorted(brains.name(b, LINES[i][0]) for i in J if i not in shut))

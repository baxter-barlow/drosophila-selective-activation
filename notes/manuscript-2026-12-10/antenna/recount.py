"""Recount, from stored results only, every number of the manuscript's section on touch on the antenna.

The results were computed by the session Novel Mechanism (records: notes/mechanism-2026-12-10/ and
notes/mechanism-search-2026-12-11/ on main; stored runs: data/fly-runs/mechanism-2026-12-10/ in the main
checkout). Nothing is simulated or solved here. The reading rules are written out again below from their
documentation (stroke.py, stroke_read.py, stroke_marks.py, two_every.py, need_method.py), not imported.
Logs that are quoted (the simulations of need_method.py, and the readings in the two other connectomes at
the corrected weights) are parsed from the committed log files with `git show main:...`.

usage: python -I recount.py
"""
from __future__ import annotations
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[3]

import glob
import json
import re
import subprocess
from pathlib import Path

import numpy as np

MAIN = Path(str(_REPO))
OUT = MAIN / "data/fly-runs/mechanism-2026-12-10"
NAMED = ("DNg29", "DNg24", "DNp01", "DNpe017", "DNg106", "DNp73", "DNp12")
LAGS = (10, 20, 30)


def log(path: str) -> str:
    return (MAIN / path).read_text()  # the logs are in this repository


# --- the stroke test (whole-brain simulations, stored per output, class, arm and lag) -----------------
def factors(d: dict, arm: str, lag) -> dict:
    """log of (receptors needed after the stroke) / (receptors needed without it), per class;
    nan where a pulse on half of the class or less cannot fire the output without the stroke.
    Where the stroke makes the output unreachable with the whole class, the factor counts as 1.165 / off
    (one level above the whole class), as in stroke_read.py."""
    o = {}
    for c in ("sound", "wind"):
        off = np.array([np.inf if v is None else v for v in d["res"][f"{arm}|{c}|off"]], float)
        on = np.array([np.inf if v is None else v for v in d["res"][f"{arm}|{c}|{lag}"]], float)
        f = np.log(np.where(np.isfinite(on), on, 1.165) / off)
        f[~np.isfinite(off) | (off > 0.5)] = np.nan
        o[c] = f
    return o


def one(d, arm, lag):
    f = factors(d, arm, lag)
    a = np.array([f["sound"], f["wind"]])
    k = np.isfinite(a)
    return np.where(k.any(0), np.nansum(np.where(k, a, 0), 0) / np.maximum(k.sum(0), 1), np.nan)


def peak(d, arm="all"):
    with np.errstate(all="ignore"):
        import warnings
        warnings.filterwarnings("ignore")
        return np.nanmean([one(d, arm, l) for l in LAGS], 0)


def named_mean(d, p, ok):
    nm = np.array([x.rsplit("_", 1)[0] for x in d["outputs"]])
    t = {x: float(np.exp(np.mean(p[ok & (nm == x)]))) for x in NAMED if (ok & (nm == x)).any()}
    return (float(np.exp(np.mean(np.log(list(t.values()))))) if t else float("nan")), t


d = json.load(open(OUT / "stroke-F-touch.json"))
p = peak(d)
ok = np.isfinite(p)
gm, per = named_mean(d, p, ok)
up = ok & (p >= np.log(1.1))
print("FlyWire, one stroke of the antennal bristles (stroke-F-touch.json)")
print(f"  outputs that a pulse on half of a class or less can fire: {int(ok.sum())} of {len(ok)} read")
print(f"  10-30 ms after the stroke began: median output x{np.exp(np.median(p[ok])):.2f}; harder by a tenth {int(up.sum())}, easier by a tenth {int((ok & (p <= -np.log(1.1))).sum())}")
print(f"  named types, geometric mean x{gm:.2f}: " + ", ".join(f"{k} {v:.2f}" for k, v in per.items()))
print("  median output by lag: " + ", ".join(f"{l} ms {np.exp(np.nanmedian(one(d, 'all', l))):.2f}" for l in d["lags"]))
print(f"  the stroke by itself fires {sum(v >= .5 for v in d['fires'])} of the {len(d['fires'])} outputs; it lights {d['lit']:.0f} neurons in the mean draw")
print(f"  the two cells {d['two']} fire {np.round(d['two_spikes'], 1).tolist()} spikes a stroke")
take = {}
for arm in ("two", "others2", "rand0", "rand1", "rand2", "rand3", "family", "others"):
    q = peak(d, arm)
    k = up & np.isfinite(q)
    take[arm] = 1 - q[k].sum() / p[k].sum()
print(f"  share of the rise removed by silencing: the two cells {take['two']:.2f}; the two inhibitors that bring most inhibition to the outputs during the stroke {d['others2']} {take['others2']:.2f};"
      f" four random pairs of inhibitors that the stroke fires, at most {max(take[f'rand{i}'] for i in range(4)):.2f}; the whole family {take['family']:.2f}; as many strongest others {take['others']:.2f}")
# the forecast from the stroke alone (reading of silent neurons) against the measured factors
from scipy import stats
rho = []
for l in (10, 20, 30):
    m = one(d, "all", l)
    f = np.log(np.maximum(np.array(d["res"]["forecast|all"][str(l)]), .05))
    k = np.isfinite(m)
    rho.append(stats.spearmanr(m[k], f[k])[0])
print(f"  rank correlation of the measured factors with the forecast from the stroke alone at 10, 20, 30 ms: {', '.join(f'{r:.2f}' for r in rho)}")

ctl = []
for f in sorted(glob.glob(str(OUT / "stroke-F-label*.json")) + glob.glob(str(OUT / "stroke-F-other*.json"))):
    e = json.load(open(f))
    q = peak(e)
    o = np.isfinite(q)
    g, _ = named_mean(d, q, o)
    ctl.append((Path(f).stem.replace("stroke-F-", ""), g, float(np.exp(np.median(q[o]))) if o.any() else float("nan"), e["lit"]))
print(f"  the same stroke on {len(ctl)} other sets of sensory neurons of the same size:")
for name, g, med, lit in sorted(ctl, key=lambda c: -np.nan_to_num(c[1], nan=-1)):
    print(f"     {name:28s} named types x{g:.2f}, median output x{med:.2f}, neurons lit {lit:.0f}")
nb = [c for c in ctl if not c[0].startswith("labelBM")]
print(f"  largest median output among the {len(ctl)}: x{np.nanmax([c[2] for c in ctl]):.2f}; named types above 1.5 only for: {[c[0] for c in ctl if c[1] > 1.5]}; largest among the {len(nb)} that are not bristles: x{np.nanmax([c[1] for c in nb]):.2f}")

# --- exact closure while the two cells fire (two_every.py) -------------------------------------------
e = json.load(open(OUT / "two-every-F.json"))
c = np.array(e["control"])
print("\nFlyWire, the two cells firing at 100 Hz (two-every-F.json)")
print(f"  outputs that can fire first at trains of at most 150 Hz: {e['can']}; fed mostly by Johnston's organ: {e['ear']}; others {e['can'] - e['ear']}")
print(f"  closed while the two cells fire: {len(e['lost_ear'])} of the {e['ear']} ({e['lost_ear']}), {len(e['lost_other'])} of the others; proved in exact fractions {e['proved']}")
print(f"  40 matched pairs of other inhibitors: outputs of the organ closed, mean {c[:, 0].mean():.2f}, at most {c[:, 0].max()}, as many as the two in {(c[:, 0] >= len(e['lost_ear'])).sum()}; other outputs closed, mean {c[:, 1].mean():.2f}, at most {c[:, 1].max()}")
t = log("notes/mechanism-2026-12-10/two-every-F.log")
print("  from the log: " + t.splitlines()[1].strip())
print("  named leads (rest -> with the two): " + re.search(r"with the two: (\[.*\])", t).group(1)[:400])

n = json.load(open(OUT / "need-F.json"))
print("\nFlyWire, trial and error (need-F.json and need-method-F.log)")
print(f"  closed outputs {n['closed']}; random patterns out of 100,000 that make the output lead at rest: {n['hits']}; none for {n['none']} of {len(n['closed'])}")
for line in log("notes/mechanism-2026-12-10/need-method-F.log").splitlines()[1:6]:
    m = re.search(r"^\s*(\S+).*first to fire in (\d+) of (\d+) at rest, (\d+) of (\d+) with the two", line)
    print(f"     {m.group(1)}: designed pattern fires it first in {m.group(2)} of {m.group(3)} simulations at rest, {m.group(4)} of {m.group(5)} with the two cells")

# --- the kernel of a regular train (no model needed) -------------------------------------------------
am, as_ = np.exp(-0.1 / 20), np.exp(-0.1 / 5)
kap = 20 / 5 - 1
q_ = np.arange(0, 400000)
h = (am ** q_ - as_ ** q_) / kap
hs = h.max()


def LG(G):
    return np.array([h[o::G].sum() for o in range(G)]) / hs


for G in (66, 100):
    L = LG(G)
    print(f"\ntrain with spikes {G} steps apart: activity between {L.min():.4f} and {L.max():.4f} in the steady state")
# a train that starts at step 0: the least activity from step t1 on, against the steady trough
G = 100
L = LG(G)
for t1 in (1000, 2000, 3000):
    spikes = np.arange(0, 20000, G)
    tt = np.arange(t1, 20000)
    y = np.zeros(len(tt))
    for s in spikes:
        k = tt - s
        y += np.where(k >= 0, h[np.clip(k, 0, len(h) - 1)], 0)
    y /= hs
    print(f"  started at step 0: least activity from step {t1} on {y.min():.10f}; steady trough {L.min():.10f}; relative shortfall {(L.min() - y.min()) / L.min():.2e}")

# --- the two other connectomes at the corrected weights (logs) ----------------------------------------
for X in ("M", "B"):
    t = log(f"notes/mechanism-search-2026-12-11/recheck-stroke-{X}.log")
    print(f"\n{X} at the corrected weight (recheck-stroke-{X}.log):")
    for line in t.splitlines():
        if re.search(r"factor|ST1|ST2|ST4|by the rule|spikes a stroke", line):
            print("   " + line.strip()[:300])
for X in ("M", "B"):
    t = log(f"notes/mechanism-2026-12-10/stroke-marks-{X}.log")
    print(f"\n{X} at the earlier weight, criteria fixed beforehand (stroke-marks-{X}.log):")
    for line in t.splitlines():
        if re.search(r"ST1|ST2|ST4|by the rule", line):
            print("   " + line.strip()[:300])
print("\n" + log("notes/mechanism-2026-12-10/two-cells.log").splitlines()[0][:300])
for line in log("notes/mechanism-2026-12-10/two-cells.log").splitlines()[2:5]:
    print(line[:300])

# --- the bounds of Corollary cor:held for trains of 100 steps (Lemma lem:train) ----------------------
G = 100
steady_low = LG(G).min()
used = np.floor(steady_low * 1e9 * (1 - 1e-6)) / 1e9      # what exact_gate.prove used for the trough
low = {M: min(sum(h[o + m * G] for m in range(M)) for o in range(G)) / hs for M in (10, 20, 25, 28, 29, 30, 40)}
print("\nlower bound of a train's activity after M spikes 100 steps apart: " + ", ".join(f"M={M}: {v:.7f}" for M, v in low.items()))
print(f"steady trough {steady_low:.7f}; value used by the stored certificates {used:.7f}; Y(100) = {LG(G).max():.6f}")
first = min(M for M in range(1, 200) if min(sum(h[o + m * G] for m in range(M)) for o in range(G)) / hs >= used)
print(f"the stored certificates prove Corollary cor:held for M >= {first}, i.e. trains begun at least {(first - 1) * G / 10:.0f} ms before the first sensory spike")

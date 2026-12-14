"""Writes the source tables of Fig. 3 of the main text (touch on the antenna) from stored results only.

Reads data/fly-runs/mechanism-2026-12-10/ (stroke-F-*.json, two-every-F.json, need-F.json) and the
committed logs two-every-F.log and need-method-F.log on main; the reading rules are those of
recount.py beside this file. Writes four tables into ../figures/source-data/.

usage: python -I extract.py
"""
from __future__ import annotations
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[3]

import csv
import glob
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

MAIN = Path(str(_REPO))
OUT = MAIN / "data/fly-runs/mechanism-2026-12-10"
DEST = Path(__file__).resolve().parent.parent / "figures" / "source-data"
NAMED = ("DNg29", "DNg24", "DNp01", "DNpe017", "DNg106", "DNp73", "DNp12")
LAGS = (10, 20, 30)


def log(path: str) -> str:
    return (MAIN / path).read_text()  # the logs are in this repository


def one(d, arm, lag):
    o = []
    for c in ("sound", "wind"):
        off = np.array([np.inf if v is None else v for v in d["res"][f"{arm}|{c}|off"]], float)
        on = np.array([np.inf if v is None else v for v in d["res"][f"{arm}|{c}|{lag}"]], float)
        f = np.log(np.where(np.isfinite(on), on, 1.165) / off)
        f[~np.isfinite(off) | (off > 0.5)] = np.nan
        o.append(f)
    a = np.array(o)
    k = np.isfinite(a)
    return np.where(k.any(0), np.nansum(np.where(k, a, 0), 0) / np.maximum(k.sum(0), 1), np.nan)


def peak(d, arm="all"):
    return np.nanmean([one(d, arm, l) for l in LAGS], 0)


def named_mean(d, p, ok):
    nm = np.array([x.rsplit("_", 1)[0] for x in d["outputs"]])
    t = [float(np.mean(p[ok & (nm == x)])) for x in NAMED if (ok & (nm == x)).any()]
    return float(np.exp(np.mean(t))) if t else float("nan")


def write(name: str, rows: list[dict]) -> None:
    with (DEST / name).open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


d = json.load(open(OUT / "stroke-F-touch.json"))
p = peak(d)
ok = np.isfinite(p)
up = ok & (p >= np.log(1.1))
assert int(ok.sum()) == 19 and int(up.sum()) == 15
rows = []
for arm, label in (("all", "intact"), ("two", "the two cells silenced"), ("others2", "the two strongest other inhibitors silenced")):
    for lag in d["lags"]:
        m = one(d, arm, lag)
        k = up & np.isfinite(m)
        rows.append(dict(arm=label, lag_ms=lag, outputs=int(k.sum()), geometric_mean_factor=round(float(np.exp(np.mean(m[k]))), 4)))
write("antenna_timecourse.csv", rows)

KIND = {"BM_Vib": "other head bristles", "BM_Taste": "other head bristles", "BM_vOcci_vPoOr": "other head bristles",
        "BM_MaPa": "other head bristles", "BM_InOm": "other head bristles"}
rows = [dict(stimulus="BM_Ant", kind="antennal bristles", named_types_factor=round(named_mean(d, p, ok), 4),
             median_output_factor=round(float(np.exp(np.median(p[ok]))), 4), neurons_lit=round(d["lit"]))]
for f in sorted(glob.glob(str(OUT / "stroke-F-label*.json")) + glob.glob(str(OUT / "stroke-F-other*.json"))):
    e = json.load(open(f))
    q = peak(e)
    o = np.isfinite(q)
    name = Path(f).stem.replace("stroke-F-", "")
    kind = "random set" if name.startswith("other") else KIND.get(name.replace("label", ""), "other sensory class")
    rows.append(dict(stimulus=name.replace("label", ""), kind=kind, named_types_factor=round(named_mean(d, q, o), 4),
                     median_output_factor=round(float(np.exp(np.median(q[o]))), 4) if o.any() else "", neurons_lit=round(e["lit"])))
assert len(rows) == 25
write("antenna_stimuli.csv", rows)

e = json.load(open(OUT / "two-every-F.json"))
rows = [dict(pair="the two cells", ear_outputs_closed=len(e["lost_ear"]), other_outputs_closed=len(e["lost_other"]))]
rows += [dict(pair=f"matched pair {i + 1}", ear_outputs_closed=a, other_outputs_closed=b) for i, (a, b) in enumerate(e["control"])]
assert len(rows) == 41
write("antenna_pairs.csv", rows)

t1 = log("notes/mechanism-2026-12-10/two-every-F.log")
lead = {}
for name, a, b in re.findall(r"(\w+_[LR]) ([\d.]+) -> ([\d.]+)", t1.splitlines()[1]):
    lead.setdefault(name, []).append((float(a), float(b)))
t2 = log("notes/mechanism-2026-12-10/need-method-F.log")
rows = []
seen = {}
for line in t2.splitlines()[1:6]:
    m = re.search(r"^\s*(\S+)\s+designed pattern: lead ([\d.]+) at rest, ([\d.]+) with the two; in the simulated brain the first to fire in (\d+) of (\d+) at rest, (\d+) of (\d+) with the two \| by lot, 100,000: (\d+) succeed \(best lead ([\d.]+)\)", line)
    name = m.group(1)
    i = seen.get(name, 0)
    seen[name] = i + 1
    rest, two = float(m.group(2)), float(m.group(3))
    assert any(abs(rest - a) < 0.006 and abs(two - b) < 0.006 for a, b in lead[name]), (name, rest, two)
    rows.append(dict(output=name, lead_at_rest=rest, lead_with_two_cells=two, first_in_simulations_at_rest=f"{m.group(4)} of {m.group(5)}",
                     first_in_simulations_with_two_cells=f"{m.group(6)} of {m.group(7)}", random_patterns_that_lead=int(m.group(8)),
                     best_random_lead=float(m.group(9))))
write("antenna_closed.csv", rows)

"""The certificates of lim_cert.py checked in exact arithmetic. No programme is solved here and no brain is run.

A certificate for a neuron j of O in a class with box Y is a list of other neurons k of O with numbers lambda_k >= 0.
It proves "j is never the first of O to fire" if

    Y * sum over carriers i of max(0, c_ji - sum_k lambda_k c_ki)   <=   T * (1 - sum_k lambda_k)

(Proposition L2; with no bound on y the left side has to be zero, which is Proposition L1 and needs the counts only).
The counts c are whole numbers and are taken from the wiring as it is stored. Each lambda is taken as the exact
rational value of the stored number, so every sum is exact. T and Y come from the model's kernel and are known to
about sixteen digits; the check gives them away by SLACK in the direction that makes it harder: Y larger, T smaller.

A neuron with no certificate stored (lim_cert.py made none, or its programme has a lead over 1) is not judged here.

usage: python -I lim_exact.py <first-outputs|first-all|output>      -> prints, and writes limit/lim-exact-<name>.json
"""
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tv_common import BASE, CHANNELS, DESCRIPTION, network  # noqa: E402

LIMIT = BASE / "sync-probe" / "limit"
SLACK = Fraction(1, 10 ** 9)


def rows_of(demand):
    """For every neuron of O: its carriers and whole-number counts, straight from the stored wiring."""
    net = network()
    sensory = np.unique(np.concatenate(CHANNELS))
    is_sensory = np.zeros(net.count, dtype=bool)
    is_sensory[sensory] = True
    is_out = np.zeros(net.count, dtype=bool)
    is_out[np.array(DESCRIPTION["outputs"], dtype=np.int64)] = True
    sources = np.repeat(np.arange(net.count, dtype=np.int64), np.diff(net.starts))
    if demand == "first":
        keep = is_sensory[sources] & ~is_sensory[net.targets]          # from a sensory neuron onto a neuron that is not sensory
    else:
        keep = ~is_out[sources] & is_out[net.targets]                   # from a neuron that is not an output onto an output
    counts = net.synapses[keep]
    if not np.all(counts == np.round(counts)):
        raise SystemExit("a count is not a whole number")
    order = np.argsort(net.targets[keep], kind="stable")
    t, s, c = net.targets[keep][order], sources[keep][order], counts[order].astype(np.int64)
    cut = np.flatnonzero(np.diff(t)) + 1
    table = {}
    for a, b in zip(np.concatenate([[0], cut]), np.concatenate([cut, [len(t)]])):
        table[int(t[a])] = (s[a:b], c[a:b])
    return table


def check(table, j, lam_rows, lam, box, T, fractions=None):
    """True if the stored numbers prove the claim, in exact arithmetic."""
    lam = [Fraction(x) for x in fractions] if fractions else [Fraction(float(x)) for x in lam]
    if any(x < 0 for x in lam):
        return False, None
    total = sum(lam, Fraction(0))
    if total > 1:
        return False, None
    residue = {}
    if j in table:
        for i, c in zip(*table[j]):
            residue[int(i)] = Fraction(int(c))
    for k, x in zip(lam_rows, lam):
        if k not in table:
            continue
        for i, c in zip(*table[k]):
            residue[int(i)] = residue.get(int(i), Fraction(0)) - x * int(c)
    over = sum((r for r in residue.values() if r > 0), Fraction(0))
    if box is None:                                              # no bound: the counts alone
        return over == 0, (1 - total)
    left = Fraction(box) * (1 + SLACK) * over
    right = Fraction(T) * (1 - SLACK) * (1 - total)
    return left <= right, (right - left) / Fraction(T)


def main():
    name = sys.argv[1]
    demand = "first" if name.startswith("first") else "output"
    stored = json.loads((LIMIT / f"lim-{name}.json").read_text())
    T, boxes = stored["kernel"]["T"], stored["kernel"]["boxes"]
    table = rows_of(demand)
    out = {}
    for cls, box in boxes.items():
        unbounded = not np.isfinite(box)
        claimed = proved = no_lead = 0
        failed, least = [], None
        for r in stored["results"]:
            lead = r["lead"][cls]
            if lead > 1.0:
                continue
            no_lead += 1
            rows, lam = r["lam"][cls]
            if not np.isfinite(r["bound"][cls]) or r["bound"][cls] > 1.0:
                continue
            claimed += 1
            ok, room = check(table, r["neuron"], rows, lam, None if unbounded else box, T, r.get("exact", {}).get(cls))
            if ok:
                proved += 1
                least = room if least is None or room < least else least
            else:
                failed.append(r["neuron"])
        out[cls] = dict(programme_says_no=no_lead, certificate_stored=claimed, proved=proved, failed=failed)
        room = f"{float(least):.3g}" if least is not None else "-"
        print(f"{name:14s} {cls:22s}: programme says no {no_lead}; certificate stored {claimed}; proved in exact arithmetic {proved};"
              f" not proved {len(failed)} {failed[:6]}; least room left, as a share of the threshold: {room}")
    (LIMIT / f"lim-exact-{name}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()

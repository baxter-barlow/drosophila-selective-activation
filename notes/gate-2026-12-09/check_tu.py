"""The gate's own count of the design test's marks, from the stored counts of spikes alone.

Written by the session "Primary Development" for notes/gate-2026-12-09.md. It shares no code with the makers' scripts
(td_score.py, tu_score.py of notes/search-2026-12-08/sync-probe); it takes from them the definitions only:

  an output FIRES WITH VOLLEYS ONLY when it is not stimulated, fires under 0.1 a second in both runs of the state
  alone, 0.5 a second or more in the run with volleys, and under 0.5 a second in the run with the spikes apart;
  a law TELLS an output to do that when its rates, solved from rest, say the same.

It reads a list of cases of that folder (td-test.json: the stored runs; tu-test.json: the runs with a delay for each
connection, with the stored runs under "equal") and prints the counts behind TD1 to TD3, and TU4 where "equal" exists.

usage: python -I check_tu.py <list.json> [<list.json> ...]
"""
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[2]
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(str(_REPO))
RUNS = ROOT / "data/fly-runs/search-2026-12-08"
PROBE = ROOT / "notes/search-2026-12-08/sync-probe"
ABOUT = json.loads((ROOT / "data/fly-runs/stimuli_783.json").read_text())
CHANNELS = [np.array(c["neurons"], dtype=np.int64) for c in ABOUT["channels"]]
OUTPUTS = np.array(ABOUT["outputs"], dtype=np.int64)


def counts(path):
    return np.load(RUNS / path, allow_pickle=False)["counts"].astype(np.int64)


def outputs_not_stimulated(e, size):
    keep = np.zeros(size, dtype=bool)
    keep[OUTPUTS] = True
    keep[CHANNELS[e["s"]]] = False
    keep[CHANNELS[e["v"]]] = False
    return keep


def seen(e, where):
    """Outputs that fire with volleys only in the four runs of a case; the volley run's counts; the most active run."""
    seconds = e.get("seconds", 60)
    low, high = 0.1 * seconds, 0.5 * seconds
    a0, a1 = counts(where["alone"][0]), counts(where["alone"][1])
    apart, volley = counts(where["apart"]), counts(where["volley"])
    ok = (a0 < low) & (a1 < low) & (volley >= high) & (apart < high)
    most = max(int((x >= seconds).sum()) for x in (a0, a1, apart, volley))
    return ok & outputs_not_stimulated(e, len(a0)), volley, most


def told(e, law):
    z = np.load(RUNS / e["predict"], allow_pickle=False)
    base, with_, apart = z[f"{law}_base"], z[f"{law}_volley"], z[f"{law}_apart"]
    return (base < 0.1) & (with_ >= 0.5) & (apart < 0.5) & outputs_not_stimulated(e, len(base))


def read(name):
    entries = json.loads((PROBE / name).read_text())["entries"]
    t = dict(v=0, kept=0, new=0, told=0, right=0, dtold=0, dright=0, differ=0, most=0)
    ratios = []
    for e in entries:
        new, volley_new, most = seen(e, e)
        exact, diffusion = told(e, "tilt"), told(e, "diffusion")
        listed = np.zeros(len(new), dtype=bool)
        listed[np.array(e["told"], dtype=np.int64)] = True
        t["differ"] += int((listed != exact).sum())
        t["most"] = max(t["most"], most)
        t["new"] += int(new.sum())
        t["told"] += int(exact.sum())
        t["right"] += int((exact & new).sum())
        t["dtold"] += int(diffusion.sum())
        t["dright"] += int((diffusion & new).sum())
        if "equal" in e:
            old, volley_old, _ = seen(e, e["equal"])
            t["v"] += int(old.sum())
            t["kept"] += int((old & new).sum())
            ratios.append(volley_new[old] / volley_old[old])
    print(f"{name}: {len(entries)} cases, {len(OUTPUTS)} outputs in the list; the most neurons at one a second or more in any run: {t['most']}")
    print(f"  outputs in the list's 'told' that are not the ones the frozen predictions give, or the reverse: {t['differ']}")
    print(f"  TD1: the exact law tells {t['told']} outputs; they fire with volleys only: {t['right']} ({t['right'] / t['told']:.3f})")
    print(f"  TD2: outputs that fire with volleys only: {t['new']}; the exact law told {t['right']} of them ({t['right'] / t['new']:.3f})")
    print(f"  TD3: rightly told, the exact law {t['right']}, the diffusion law {t['dright']} of the {t['dtold']} it tells")
    if t["v"]:
        r = np.concatenate(ratios)
        print(f"  TU4: outputs that fire with volleys only in the stored runs: {t['v']}; again in these runs: {t['kept']} ({t['kept'] / t['v']:.3f}); "
              f"their rate here over their stored rate, median {np.median(r):.2f}")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        read(name)

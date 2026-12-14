"""A first look, from the wiring alone (development; no run of the brain): which output types can one synchronous
volley fire ALONE, if the volley may be a designed mix of channels and not one whole channel?

A volley is given by x in [0, 1]^channels: the share of each channel's sensory neurons that spike together, once, from
rest. At the first step the published model is exact about it: an output fires if the synapses it gets from the
spiking sensory neurons sum to 162 or more (here: W x >= 162, with W[i, c] the signed synapse count from all of
channel c onto output i, so a share of a channel counts as that share of its synapses). Relays are NOT followed here.

So firing a target and no other output type is a question about half-spaces: is there x with W_target x >= 162 (1 + m)
and W_other x <= 162 (1 - m) for every output of another type? The largest such margin m is a linear programme.
Only channels that are calm in the stored pulse runs are used (at most 3000 neurons spike in any stored run of the
channel: one pulse and ten pairs).

usage: python -I first_look.py
"""
from pathlib import Path as _RepoPath  # the repository root, for paths that were absolute
_REPO = _RepoPath(__file__).resolve().parents[2]
import pathlib
import sys

import numpy as np
from scipy.optimize import linprog

ROOT = pathlib.Path(str(_REPO))
for folder in (ROOT / "python", ROOT / "python" / "scripts", ROOT / "notes" / "gate-2026-12-09", ROOT / "notes" / "search-2026-12-08" / "switch"):
    sys.path.insert(0, str(folder))
from check_tu import ABOUT, CHANNELS, OUTPUTS  # noqa: E402
from fly_batch import load_wiring  # noqa: E402

THETA = 162.0
PULSES = ROOT / "data" / "fly-runs" / "search-2026-12-08" / "sync-probe" / "test5"


def calm_channels():
    calm = []
    for part in ("development", "test"):
        one, pair = np.load(PULSES / f"{part}_one.npz", allow_pickle=False), np.load(PULSES / f"{part}_pair.npz", allow_pickle=False)
        most = {}
        for z in (one, pair):
            for label, n in zip(z["labels"], z["spiking"]):
                c = int(str(label).split(":")[1])
                most[c] = max(most.get(c, 0), int(n))
        calm += [c for c, n in most.items() if n <= 3000]
    return np.array(sorted(calm))


def types_of_outputs():
    try:
        from sw_common import labels
        names = labels()
        return np.array([str(names[int(n)]).split("/")[0] for n in OUTPUTS])
    except Exception as error:  # the label table is a convenience; without it every output is its own type
        print("no labels:", error)
        return np.array([str(int(n)) for n in OUTPUTS])


def main():
    net = load_wiring(ROOT / "data" / "shiu-model", str(ABOUT["version"]))
    place = np.full(net.count, -1, dtype=np.int64)
    place[OUTPUTS] = np.arange(len(OUTPUTS))
    W = np.zeros((len(OUTPUTS), len(CHANNELS)))
    for c, neurons in enumerate(CHANNELS):
        for n in neurons:
            targets, sizes = net.targets[net.starts[n]:net.starts[n + 1]], net.synapses[net.starts[n]:net.starts[n + 1]]
            keep = place[targets] >= 0
            np.add.at(W[:, c], place[targets[keep]], sizes[keep])
    calm = calm_channels()
    kind = types_of_outputs()
    Wc = W[:, calm]
    print(f"outputs {len(OUTPUTS)} in {len(set(kind))} types; channels {len(CHANNELS)}, calm in the stored pulse runs {len(calm)}")
    reach_any = np.clip(Wc, 0, None).sum(axis=1) >= THETA
    by_one = (Wc >= THETA)
    print(f"outputs with any synapse from a calm channel: {int((np.abs(Wc).sum(axis=1) > 0).sum())}; "
          f"outputs that all calm channels together could fire directly (their exciting synapses sum to {THETA:g} or more): {int(reach_any.sum())}, in {len(set(kind[reach_any]))} types")
    fired_by_one = by_one.any(axis=1)
    print(f"outputs that one whole calm channel fires directly: {int(fired_by_one.sum())}, in {len(set(kind[fired_by_one]))} types")
    alone_single = set()
    for c in range(len(calm)):
        fired = set(kind[by_one[:, c]])
        if len(fired) == 1:
            alone_single |= fired
    print(f"types that some one whole channel fires directly and ALONE (no output of another type): {len(alone_single)}")
    # the designed volley: a linear programme for each type that could be fired at all
    results = {}
    for name in sorted(set(kind[reach_any])):
        mine = np.flatnonzero((kind == name) & reach_any)
        others = np.flatnonzero(kind != name)
        best = (-np.inf, None, None)
        for target in mine:                     # one member of the type is enough
            d = Wc.shape[1]
            cost = np.zeros(d + 1); cost[-1] = -1.0
            A = np.vstack([np.concatenate([-Wc[target], [THETA]])[None, :], np.hstack([Wc[others], np.full((len(others), 1), THETA)])])
            b = np.concatenate([[-THETA], np.full(len(others), THETA)])
            found = linprog(cost, A_ub=A, b_ub=b, bounds=[(0.0, 1.0)] * d + [(-1.0, 1.0)], method="highs")
            if found.status == 0 and -found.fun > best[0]:
                best = (-found.fun, target, found.x[:-1])
        results[name] = best
    margins = np.array([results[name][0] for name in results])
    for level in (0.0, 0.05, 0.1, 0.2):
        print(f"types that a designed volley fires directly and alone with a margin over {level:g} of the threshold: {int((margins > level + 1e-9).sum())} of {len(margins)} that could be fired at all")
    used = np.array([int((results[name][2] > 1e-6).sum()) for name in results if results[name][0] > 1e-9])
    if len(used):
        print(f"channels used by those volleys: middle {np.median(used):.0f}, least {used.min()}, most {used.max()}")
    np.savez_compressed(ROOT / "notes" / "control-polytope-2026-12-09" / "first-look.npz", types=np.array(list(results)), margins=margins,
                        targets=np.array([results[n][1] if results[n][1] is not None else -1 for n in results]),
                        mixes=np.stack([results[n][2] if results[n][2] is not None else np.zeros(len(calm)) for n in results]), calm=calm)


if __name__ == "__main__":
    main()

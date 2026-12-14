"""Development (no marks): a sample of the proved commands and both keyboards in the original simulator (lim-keys.md,
prediction B1, committed before this file was run). The published model in Brian2 on the whole wiring (tb_brian.brian);
the same kicks in the project's simulator. A generator spike at step s - 1 for a kick at step s.

usage: python -I lim_brian_proved.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lim_cert as L  # noqa: E402
from tb_brian import brian  # noqa: E402

from tln.spiking import run_trial  # noqa: E402

WINDOW, FIRST, TRAIN, SEED = 6000, 10, 3000, 20261210


def main():
    s = L.wiring()
    net = s["net"]
    exact = {r["neuron"]: r for r in json.loads((L.OUT / "lim-proved-senses-exact.json").read_text())}
    sets = [r for r in json.loads((L.OUT / "lim-proved-senses.json").read_text()) if r["checked"] and not exact[r["neuron"]]["shield"]]
    rng = np.random.default_rng(SEED)
    chosen = [sets[q] for q in sorted(rng.choice(len(sets), 10, replace=False))]
    senses = json.loads((L.OUT / "lim-senses-keyboard.json").read_text())["best"]
    keys = json.loads((L.OUT / "lim-keys.json").read_text())["keyboard-proved"]
    windows = []                                   # (label, driven neurons with gaps, the neurons that must spike)
    for r in chosen:
        windows.append((f"set for output {r['neuron']}", list(zip(r["neurons"], r.get("gaps", [66] * len(r["neurons"])))), [r["neuron"]]))
    windows.append(("the keyboard on the senses, full chord", [(i, g) for r in senses for i, g in zip(r["neurons"], r["gaps"])], [r["output"] for r in senses]))
    windows.append(("the 59 keys, full chord", [(r["key"], r["gap"]) for r in keys], [r["output"] for r in keys]))
    kicks = []
    for w, (_, driven, _) in enumerate(windows):
        for i, gap in driven:
            phase = int(rng.integers(0, gap))
            kicks += [(w * WINDOW + FIRST + phase + t, int(i)) for t in range(0, TRAIN, gap)]
    kicks.sort()
    steps = len(windows) * WINDOW
    started = time.time()
    at, who = brian(net, [(a - 1, n) for a, n in kicks], steps)
    took = time.time() - started
    trial = run_trial(net, np.empty(0, dtype=np.int64), np.empty(0), steps * 0.1, np.random.default_rng(0), None, True, kicks)
    project = np.array(sorted(trial.spikes), dtype=np.int64).reshape(-1, 2)
    theirs = np.array(sorted(zip(at.tolist(), who.tolist())), dtype=np.int64).reshape(-1, 2)
    np.savez_compressed(L.OUT / "lim-brian-proved.npz", brian=theirs, project=project, seconds=took)
    same = len(theirs) == len(project) and bool((theirs == project).all())
    print(f"{len(windows)} windows of {WINDOW} steps, {len(kicks)} kicks; Brian2 {took:.0f} s; spikes: Brian2 {len(theirs)}, the project's simulator {len(project)}; "
          f"every spike at the same step of the same neuron: {'yes' if same else 'NO'}")
    if not same:
        a, b = {tuple(x) for x in theirs.tolist()}, {tuple(x) for x in project.tolist()}
        print(f"   only in Brian2: {len(a - b)}; only in the project's simulator: {len(b - a)}")
    kick_arr = np.array(kicks, dtype=np.int64)
    all_ok = True
    for name, spikes in (("Brian2", theirs), ("the project's simulator", project)):
        ok_n = 0
        for w, (label, driven, must) in enumerate(windows):
            sel = spikes[(spikes[:, 0] >= w * WINDOW) & (spikes[:, 0] < (w + 1) * WINDOW)]
            counts = np.bincount(sel[:, 1], minlength=net.count)
            ks = kick_arr[(kick_arr[:, 0] >= w * WINDOW) & (kick_arr[:, 0] < (w + 1) * WINDOW)]
            kicked = np.bincount(ks[:, 1], minlength=net.count)
            ids = np.array([i for i, _ in driven], dtype=np.int64)
            allowed = np.zeros(net.count, dtype=bool)
            allowed[ids] = True
            allowed[must] = True
            ok = bool((counts[must] >= 1).all() and not ((counts > 0) & ~allowed).any() and (counts[ids] == kicked[ids]).all())
            ok_n += ok
            if not ok:
                print(f"   {name}: window {w} ({label}) NOT as told: outputs silent {int((counts[must] == 0).sum())}, other neurons {int(((counts > 0) & ~allowed).sum())}, driven neurons off their kicks {int((counts[ids] != kicked[ids]).sum())}")
        print(f"{name}: windows as told {ok_n} of {len(windows)}")
        all_ok &= ok_n == len(windows)
    print(f"B1  every window as told in Brian2 and every spike the same: {'held' if all_ok and same else 'FAILED'}")


if __name__ == "__main__":
    main()

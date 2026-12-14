"""The project's compiled loop (python/tln/_kernel.c, built and tried by tln.compiled) called with the tables kept between
runs: `tln.compiled` multiplies 15 million synapse counts by the weight on every run. Nothing else differs; `check` holds it
to run_trial_quick spike for spike."""
import ctypes
import sys
import numpy as np
import mech_common  # noqa: F401  (puts this worktree's library on the path)
from tln import compiled as TC

I64, I32, F64, U8 = (ctypes.POINTER(k) for k in (ctypes.c_int64, ctypes.c_int32, ctypes.c_double, ctypes.c_uint8))


class Fast:
    """A wiring ready to run. `net` is a tln SpikingNetwork; `sizes` may be given to run altered strengths."""

    def __init__(self, net, sizes=None):
        self.net = net
        p = net.parameters
        self.sizes = np.ascontiguousarray(net.synapses * p.weight if sizes is None else sizes, dtype=np.float64)
        self.starts = np.ascontiguousarray(net.starts, dtype=np.int64)
        self.targets = np.ascontiguousarray(net.targets, dtype=np.int64)
        self.lib = TC.library()

    def run(self, steps, kicks, silenced=None, record=False, unfrozen=None):
        """`kicks`: array (k, 2) of (step, neuron). Returns counts, or (counts, spikes as an array (s, 2)) if record."""
        net, p = self.net, self.net.parameters
        _, delay, frozen_for, keep, fade, carry, kick = TC._constants(net, steps * p.step)
        k = np.unique(np.asarray(kicks, dtype=np.int64).reshape(-1, 2), axis=0)
        k = k[(k[:, 0] >= 0) & (k[:, 0] < steps)]
        fs = np.ascontiguousarray(k[:, 0], dtype=np.int32); fn = np.ascontiguousarray(k[:, 1], dtype=np.int32)
        never = np.zeros(net.count, dtype=np.uint8); never[fn] = 1
        if unfrozen is not None: never[unfrozen] = 1
        sends = np.ones(net.count, dtype=np.uint8)
        if silenced is not None and len(silenced): sends[np.asarray(silenced, dtype=np.int64)] = 0
        counts = np.zeros(net.count, dtype=np.int64); e = np.empty(0, dtype=np.int32)
        cap = 400_000 if record else 1
        while True:
            ss = np.empty(cap, dtype=np.int32); sn = np.empty(cap, dtype=np.int32)
            made = int(self.lib.tln_run(net.count, self.starts.ctypes.data_as(I64), self.targets.ctypes.data_as(I64), self.sizes.ctypes.data_as(F64), steps, delay,
                       frozen_for, p.rest, p.threshold, keep, fade, carry, kick, 0, e.ctypes.data_as(I32), e.ctypes.data_as(I32), len(fs), fs.ctypes.data_as(I32),
                       fn.ctypes.data_as(I32), never.ctypes.data_as(U8), sends.ctypes.data_as(U8), counts.ctypes.data_as(I64), int(record), cap, ss.ctypes.data_as(I32), sn.ctypes.data_as(I32)))
            if made == -1: cap *= 4; continue
            if made < 0: raise MemoryError
            break
        return (counts, np.stack([ss[:made], sn[:made]], axis=1).astype(np.int64)) if record else counts


def regular(neurons, steps, rng, gap=66, start=0):
    """A regular train for each neuron, its phase by lot: (step, neuron)."""
    out = []
    for i in neurons:
        t = np.arange(start + int(rng.integers(0, gap)), steps, gap)
        out.append(np.stack([t, np.full(len(t), int(i))], 1))
    return np.concatenate(out) if out else np.empty((0, 2), dtype=np.int64)


def chance(neurons, steps, rate, rng, start=0):
    """Independent trains timed by chance at `rate` a second for each neuron."""
    neurons = np.asarray(neurons, dtype=np.int64)
    n = rng.poisson(np.broadcast_to(np.asarray(rate, dtype=float), len(neurons)) * (steps - start) * 1e-4)
    return np.stack([rng.integers(start, steps, int(n.sum())), np.repeat(neurons, n)], 1) if n.sum() else np.empty((0, 2), dtype=np.int64)


if __name__ == "__main__" and sys.argv[1:] == ["check"]:
    import time
    import mech_common as M
    b = M.brain(); net = b["net"]; F = Fast(net); names = list(b["names"])
    for c in ("BM_Ant", "JO-EV1", "LB3a", "PhG1b"):
        m = b["channels"][names.index(c)]; rng = np.random.default_rng(5); k = chance(m, 5000, 120.0, rng)
        t = time.time(); counts, s = F.run(5000, k, silenced=[5, 77], record=True); t1 = time.time() - t
        t = time.time(); r = TC.run_trial_quick(net, np.empty(0, np.int64), np.empty(0), 500.0, np.random.default_rng(0), np.array([5, 77]), True, [tuple(x) for x in k.tolist()]); t2 = time.time() - t
        same = np.array_equal(counts, r.counts) and np.array_equal(s, np.array(r.spikes).reshape(-1, 2))
        print(f"{c}: {len(s)} spikes, the same: {same}; {t1:.3f} s against {t2:.3f} s")

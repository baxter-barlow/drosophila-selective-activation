"""Referee's kernel numbers: floats for programmes, and rigorous rational enclosures for exact checks.
From the model's equations only (60-digit arithmetic)."""
from fractions import Fraction
import mpmath as mp
import numpy as np

mp.mp.dps = 60
_keep, _fade = mp.e ** (-mp.mpf(1) / 200), mp.e ** (-mp.mpf(1) / 50)
NQ = 12000


def _h(q):
    return (_keep ** q - _fade ** q) / 3


HM = [_h(q) for q in range(NQ + 1)]                    # mpmath, HM[0] = 0
PEAK_AT = max(range(1, 400), key=lambda q: HM[q])
PEAK_M = HM[PEAK_AT]
T_M = mp.mpf(7) / (mp.mpf("0.275") * PEAK_M)


def lattice_m(g):
    return max((_keep ** o / (1 - _keep ** g) - _fade ** o / (1 - _fade ** g)) / 3 for o in range(1, g + 1)) / PEAK_M


GAPS = {"one spike": None, "150 a second": 66, "gap of 23 steps": 23, "a spike at every step": 1, "no bound": 0}
BOX_M = {"one spike": mp.mpf(1), "150 a second": lattice_m(66), "gap of 23 steps": lattice_m(23), "a spike at every step": lattice_m(1), "no bound": mp.inf}
ORDER = ["one spike", "150 a second", "gap of 23 steps", "a spike at every step", "no bound"]


def enclose(x, eps=Fraction(1, 10 ** 40)):
    """(lower, upper) rationals around an mpmath number known to 60 digits."""
    f = Fraction(mp.nstr(x, 50))
    return f - eps, f + eps


T_LO, T_HI = enclose(T_M)
BOX_LO, BOX_HI = {}, {}
for _name, _v in BOX_M.items():
    if _v == mp.inf:
        BOX_LO[_name] = BOX_HI[_name] = None
    elif _name == "one spike":
        BOX_LO[_name] = BOX_HI[_name] = Fraction(1)
    else:
        BOX_LO[_name], BOX_HI[_name] = enclose(_v)

H = np.array([float(x) for x in HM])                   # float kernel, H[0] = 0
PEAK = float(PEAK_M)
T = float(T_M)
BOX = {k: (float(v) if v != mp.inf else np.inf) for k, v in BOX_M.items()}
HN = H / PEAK                                          # in peaks of one spike


def spike_class(steps, neurons):
    """The narrowest class that a set of spikes (step, neuron) satisfies: by the least gap between two spikes of one neuron."""
    steps, neurons = np.asarray(steps), np.asarray(neurons)
    if len(steps) < 2:
        return "one spike"
    order = np.lexsort((steps, neurons))
    n, s = neurons[order], steps[order]
    same = n[1:] == n[:-1]
    if not same.any():
        return "one spike"
    least = int((s[1:] - s[:-1])[same].min())
    return "150 a second" if least >= 66 else "gap of 23 steps" if least >= 23 else "a spike at every step"

"""Development (no marks): the certificate of the proved keyboard (lim-keys.md, Propositions K4 and K5, as corrected after the
referee's reading) counted again in decimal arithmetic of 50 digits, so that nothing rests on floating point. The synapse
counts are whole numbers; the kernel's values are powers of exp(-1/200) and exp(-1/50), taken to 50 digits; every train's
largest activity is replaced by the sum over an endless train (an upper bound), in closed form.

Counted here, as the corrected statement asks: a key's synapse onto itself is part of its load; the inhibition a key can get
is under a kick less a threshold, so that every kick makes a spike; and the least number of spikes a key's train needs before
its output is over a threshold.

usage: python -I lim_keys_proof_exact.py [name of the stored keyboard, default keyboard-proved]
"""
import json
import sys
from decimal import Decimal, getcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lim_cert as L  # noqa: E402

getcontext().prec = 50
D = Decimal


class Kernel:
    """The model's kernel and what follows from it, in decimal arithmetic."""

    def __init__(self, parameters):
        p = parameters
        assert (p.step, p.membrane, p.synapse, p.threshold, p.rest, p.weight, p.kick_factor) == (0.1, 20.0, 5.0, -45.0, -52.0, 0.275, 250.0)
        self.keep, self.fade = (D(-1) / D(200)).exp(), (D(-1) / D(50)).exp()
        self.three = D(3)                                             # membrane / synapse - 1
        self.table = [(self.keep ** q - self.fade ** q) / self.three for q in range(0, 6001)]
        self.peak_at = max(range(1, 400), key=lambda q: self.table[q])
        self.peak = self.table[self.peak_at]
        self.T = D(7) / (D(275) / D(1000)) / self.peak                # (threshold - rest) / weight / peak
        self.kick_room = (D(275) / D(1000) * D(250) - D(7)) / D(7)    # a kick less a threshold, in thresholds
        self._top, self._low = {}, {}

    def h(self, q):
        return self.table[q] if 0 <= q <= 6000 else (D(0) if q < 0 else (self.keep ** q - self.fade ** q) / self.three)

    def lattice(self, gap, offset):                                   # an endless train with this gap, read `offset` steps after an arrival
        return (self.keep ** offset / (1 - self.keep ** gap) - self.fade ** offset / (1 - self.fade ** gap)) / self.three / self.peak

    def top(self, gap):                                               # the largest activity of any train whose spikes are at least `gap` apart
        if gap not in self._top:
            self._top[gap] = max(self.lattice(gap, o) for o in range(1, gap + 1))
        return self._top[gap]

    def trough(self, gap, spikes):                                    # the least activity of a regular train once `spikes` of its spikes have arrived, while it lasts
        if (gap, spikes) not in self._low:
            self._low[(gap, spikes)] = min(sum(self.h(o + k * gap) for k in range(spikes)) for o in range(0, gap)) / self.peak
        return self._low[(gap, spikes)]

    def most(self, gap, spikes):                                      # the largest activity of a regular train of `spikes` spikes
        last = (spikes - 1) * gap
        return max(sum(self.h(t - k * gap) for k in range(spikes) if t - k * gap >= 1) for t in range(last + 1, last + 400)) / self.peak

    def after(self, gap, steps):                                      # the largest activity of any train with gaps of at least `gap`, `steps` or more after its last arrival
        return max(self.lattice(gap, o) for o in range(steps, steps + gap)) if steps > self.peak_at else self.top(gap)

    def least_gap(self, drive):                                       # K4, as the programmes use it (0.05 added inside the logarithm, the floor taken)
        x = drive - 1 + D(5) / D(100)
        if x >= 1:
            return 23
        if x <= 0:
            return 4000
        return int(min(D(4000), max(D(23), (D(200) * (1 / x).ln()).to_integral_value(rounding="ROUND_FLOOR"))))


def column(wc, i):
    lo, hi = wc.indptr[i], wc.indptr[i + 1]
    return [(int(m), int(round(float(c)))) for m, c in zip(wc.indices[lo:hi], wc.data[lo:hi])]


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "keyboard-proved"
    s = L.wiring()
    k = Kernel(s["net"].parameters)
    T = k.T
    board = json.loads((L.OUT / "lim-keys.json").read_text())[name]
    wc = s["w"].tocsc()
    upper = [k.top(r["gap"]) for r in board]                 # an upper bound on each key's activity
    keys = [r["key"] for r in board]
    outs = [r["output"] for r in board]
    assert len(set(outs)) == len(outs) and not set(keys) & set(outs)
    from_keys, sends_pos, sends_neg = {}, [], []
    own_count, selfs = [], 0
    for i, r in enumerate(board):
        own = 0
        for m, c in column(wc, r["key"]):
            if m == r["output"]:
                own = c
                continue
            if c < 0:
                raise SystemExit("a key inhibits")
            selfs += m == r["key"]                           # a key's synapse onto itself stays in its load
            from_keys[m] = from_keys.get(m, D(0)) + D(c) * upper[i]
        own_count.append(own)
        pos, neg = [], []
        for m, c in column(wc, r["output"]):
            if m == r["output"]:                             # an output's own spike arrives in its dead time and is never taken
                continue
            (pos if c > 0 else neg).append((m, abs(c)))
        sends_pos.append(pos)
        sends_neg.append(neg)
    g = [D(1)] * len(board)
    for _ in range(200):
        load = dict(from_keys)
        for i, pos in enumerate(sends_pos):
            for m, c in pos:
                load[m] = load.get(m, D(0)) + D(c) * g[i]
        drive = [(D(own_count[i]) * upper[i] + load.get(outs[i], D(0))) / T for i in range(len(board))]
        new = [max(g[i], k.top(k.least_gap(drive[i]))) for i in range(len(board))]
        if new == g:
            break
        g = new
    else:
        raise SystemExit("the sending bounds did not settle")
    inh = {}
    for i, neg in enumerate(sends_neg):
        for m, c in neg:
            inh[m] = inh.get(m, D(0)) + D(c) * g[i]
    worst_m, worst = max(load.items(), key=lambda kv: kv[1])
    on_keys = max(load.get(q, D(0)) for q in keys) / T
    kicks = max(inh.get(q, D(0)) for q in keys) / T
    most_inh = max((inh.get(t, D(0)) for t in outs), default=D(0)) / T
    need, least = [], None
    for i, r in enumerate(board):                            # the least number of spikes of the key's train that brings its output over a threshold
        took = inh.get(outs[i], D(0))
        for spikes in range(1, 60):
            reading = (D(own_count[i]) * k.most(r["gap"], spikes) - took) / T
            if reading > 1:
                need.append(spikes)
                break
        else:
            raise SystemExit(f"key {r['key']}: its output does not reach a threshold")
        full = (D(own_count[i]) * k.most(r["gap"], max(2, 3000 // r["gap"])) - took) / T      # the train as run (300 ms)
        least = full if least is None or full < least else least
    need.sort()
    q = lambda f: need[int(round(f * (len(need) - 1)))]
    print(f"the keyboard '{name}' ({len(board)} keys), in decimal arithmetic of {getcontext().prec} digits; the kernel's peak at step {k.peak_at}; T = {str(T)[:22]}")
    print(f"   largest load on any neuron: {str(worst / T)[:24]} thresholds (neuron {worst_m}); under one by {str(1 - worst / T)[:20]}: {'HOLDS' if worst < T else 'DOES NOT HOLD'}")
    print(f"   least reading of an output when its key alone is pressed for 300 ms, less the inhibition it can get: {str(least)[:24]} thresholds; over one by {str(least - 1)[:20]}: {'HOLDS' if least > 1 else 'DOES NOT HOLD'}")
    print(f"   largest inhibition on an output of the keyboard: {str(most_inh)[:12]} thresholds (the proposition allows 0.05): {'HOLDS' if most_inh <= D(5) / D(100) else 'DOES NOT HOLD'}")
    print(f"   every kick makes a spike: the most inhibition a key can get {str(kicks)[:10]} thresholds, a kick less a threshold is {str(k.kick_room)[:6]}: {'HOLDS' if kicks < k.kick_room else 'DOES NOT HOLD'}; "
          f"keys with a synapse onto themselves {selfs}; largest load on a key {str(on_keys)[:8]} thresholds")
    print(f"   spikes of its train a key needs before its output is over a threshold (the inhibition it can get taken off): least {need[0]}, quartiles {q(0.25)}, {q(0.5)}, {q(0.75)}, most {need[-1]}; one spike is enough for {sum(v == 1 for v in need)} keys")
    print(f"   largest drive of an output {str(max(drive))[:10]}; largest sending bound {str(max(g))[:10]}; stored activities against the endless trains: largest difference {max(abs(float(upper[i]) - board[i]['activity']) for i in range(len(board))):.2e}")


if __name__ == "__main__":
    main()

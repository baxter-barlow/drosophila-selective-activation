"""Development (no marks): every command through the senses that lim_proved_senses.py found, counted again in decimal
arithmetic of 50 digits against the conditions of Proposition K7 of lim-keys.md (the statement as corrected after the
referee's reading of K5 and after the failing run). Nothing here is taken from the finding programme but the list of sets.

For an output j and a set X of sensory neurons, each kicked on a grid of its own gap (any phase); the exciting ones for 300 ms,
the inhibiting ones from 200 ms before to 200 ms after:

  C1  the output fires:      sum over exciting i of W[j, i] low(G_i, M)  -  sum over inhibiting i of |W[j, i]| top(G_i)  >  T
                             (low: the least activity of a regular train once M of its spikes have arrived; the least M is printed)
  C2  what it can send:      D = sum over exciting i of W[j, i] top(G_i) / T  <  2,   g = the box of K4's gap at D
  C3  the kicked neurons:    (a) exciting input from the set (its own synapse onto itself included) and from the output, with no
                             credit for inhibition, under T: it never fires between kicks;  (b) inhibition from the set and the
                             output under a kick less a threshold: every kick makes a spike
  C4  every other neuron:    exciting from the set at top  -  inhibiting from the set at its settled trough  +  max(0, W[m, j]) g  <  T
  C5  after the shield ends: what is left of the exciting trains and of the output's sending, with no credit, under T
                             (only for sets with an inhibiting neuron)

usage: python -I lim_proved_senses_exact.py
"""
import json
import sys
import time
from decimal import Decimal, getcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lim_cert as L  # noqa: E402
from lim_keys_proof_exact import Kernel, column  # noqa: E402

getcontext().prec = 50
D = Decimal
TRAIN, LEAD = 3000, 2000          # as run: the exciting trains last TRAIN steps, an inhibiting one begins LEAD before and ends LEAD after


def one(k, wc, rec, rho=D(0)):
    """rho: the margin of Proposition K8 (0 for K7 as it stands): every exciting sum that must stay under a bound is taken
    times 1 + rho, every sum that must stay over one times 1 - rho, and what inhibits the other way round."""
    T = k.T
    up, dn = 1 + rho, 1 - rho
    j = rec["neuron"]
    gaps = rec.get("gaps", [66] * len(rec["neurons"]))
    cols = {i: column(wc, i) for i in rec["neurons"]}
    signs = {}
    for i, col in cols.items():
        neg = [c for _, c in col if c < 0]
        pos = [c for _, c in col if c > 0]
        assert not (neg and pos), "a neuron with both signs"
        signs[i] = -1 if neg else 1
    gap_of = dict(zip(rec["neurons"], gaps))
    exc = [i for i in rec["neurons"] if signs[i] > 0]
    inh = [i for i in rec["neurons"] if signs[i] < 0]
    members = set(rec["neurons"])
    assert j not in members and len(members) == len(rec["neurons"])
    out_col = column(wc, j)
    out_sign = -1 if any(c < 0 for _, c in out_col) else 1
    # what each neuron gets
    plus, minus_top, minus_low = {}, {}, {}
    spikes_before = {i: (LEAD - gap_of[i] + 1) // gap_of[i] + 1 for i in inh}      # arrivals an inhibiting train has surely had when the first exciting spike arrives
    for i in exc:
        for m, c in cols[i]:
            plus[m] = plus.get(m, D(0)) + up * D(c) * k.top(gap_of[i])
    for i in inh:
        for m, c in cols[i]:
            minus_top[m] = minus_top.get(m, D(0)) + up * D(-c) * k.top(gap_of[i])
            minus_low[m] = minus_low.get(m, D(0)) + dn * D(-c) * k.trough(gap_of[i], spikes_before[i])
    # C2
    drive = plus.get(j, D(0)) / T
    c2 = drive < 2
    g = k.top(k.least_gap(drive)) if c2 else None
    own_self = sum(c for m, c in out_col if m == j)
    # C1: the least number of spikes after which the output is surely over a threshold
    need = None
    most_spikes = min(-(-TRAIN // gap_of[i]) for i in exc)
    for spikes in range(1, most_spikes + 1):
        reading = dn * sum(D(c) * k.trough(gap_of[i], spikes) for i in exc for m, c in cols[i] if m == j) - minus_top.get(j, D(0))
        if reading > T:
            need = spikes
            break
    c1 = need is not None
    reading_full = (dn * sum(D(c) * k.trough(gap_of[i], -(-TRAIN // gap_of[i])) for i in exc for m, c in cols[i] if m == j) - minus_top.get(j, D(0))) / T
    if not c2:
        return dict(ok=False, c1=c1, c2=False, why="the output's drive is two thresholds or more")
    send_plus = {m: up * D(c) * g for m, c in out_col if c > 0 and m != j}
    send_minus = {m: up * D(-c) * g for m, c in out_col if c < 0 and m != j}
    # C3
    worst_member, worst_kick = D(0), D(0)
    for i in members:
        worst_member = max(worst_member, plus.get(i, D(0)) + send_plus.get(i, D(0)))
        worst_kick = max(worst_kick, minus_top.get(i, D(0)) + send_minus.get(i, D(0)))
    c3a, c3b = worst_member < T, worst_kick < k.kick_room * T
    # C4
    worst, worst_m, credited = D(0), None, 0
    for m in set(plus) | set(send_plus):
        if m == j or m in members:
            continue
        load = plus.get(m, D(0)) + send_plus.get(m, D(0)) - minus_low.get(m, D(0))
        credited += (plus.get(m, D(0)) + send_plus.get(m, D(0)) >= T)
        if load > worst:
            worst, worst_m = load, m
    c4 = worst < T
    # C5 (sets with an inhibiting neuron): after the shield's last arrival every exciting arrival is at least `old` steps old
    c5, left = True, D(0)
    if inh:
        last_exc = LEAD + max(gap_of[i] for i in exc) - 1 + (TRAIN - 1) + 18           # the latest arrival of an exciting spike, counted from the first inhibiting kick's grid origin
        shield_until = min((TRAIN + 2 * LEAD - gap_of[i]) + 18 + gap_of[i] - 1 for i in inh)
        old = shield_until - last_exc
        assert old > 600
        quiet = None                                                                    # steps after the last exciting arrival from which the output cannot fire any more
        for d0 in range(k.peak_at + 1, old, 10):
            if up * sum(D(c) * k.after(gap_of[i], d0) for i in exc for m, c in cols[i] if m == j) < T:
                quiet = d0
                break
        assert quiet is not None
        rest_out = k.after(23, old - quiet - 18)
        for m in set(plus) | set(send_plus):
            if m == j:
                continue
            load = up * sum(D(c) * k.after(gap_of[i], old) for i in exc for mm, c in cols[i] if mm == m) + (send_plus.get(m, D(0)) / g) * rest_out
            left = max(left, load)
        c5 = left < T
    ok = c1 and c2 and c3a and c3b and c4 and c5
    return dict(ok=ok, c1=c1, c2=c2, c3a=c3a, c3b=c3b, c4=c4, c5=c5, need=need, reading=float(reading_full), drive=float(drive), g=float(g),
                load=float(worst / T), load_neuron=worst_m, member=float(worst_member / T), kick=float(worst_kick / T), left=float(left / T),
                shield=len(inh), size=len(members), credited=credited, own_self=int(own_self), out_sign=out_sign,
                member_self=sum(1 for i in members for m, c in cols[i] if m == i))


def main():
    s = L.wiring()
    k = Kernel(s["net"].parameters)
    wc = s["w"].tocsc()
    sets = [r for r in json.loads((L.OUT / "lim-proved-senses.json").read_text()) if r["checked"]]
    started = time.time()
    res = [one(k, wc, r) for r in sets]
    good = [r for r in res if r["ok"]]
    bad = [(s_["neuron"], r) for s_, r in zip(sets, res) if not r["ok"]]
    print(f"{len(sets)} sets ({sum(1 for r in sets if not r.get('finer'))} at one rate, {sum(1 for r in sets if r.get('finer'))} with a choice of rates), in decimal arithmetic of {getcontext().prec} digits; "
          f"T = {str(k.T)[:20]}; top and trough of a train with a gap of 66 steps: {str(k.top(66))[:12]}, {str(k.trough(66, 46))[:12]} (46 spikes), {str(k.trough(66, 30))[:12]} (30 spikes)")
    print(f"every condition of K7 holds for {len(good)} of {len(sets)}: without an inhibiting neuron {sum(1 for r in good if not r['shield'])} of {sum(1 for r in res if not r.get('shield'))}, "
          f"with one {sum(1 for r in good if r['shield'])} of {sum(1 for r in res if r.get('shield'))}")
    for name in ("c1", "c2", "c3a", "c3b", "c4", "c5"):
        print(f"   {name}: fails for {sum(1 for r in res if not r.get(name, True))}")
    for j, r in bad:
        print(f"   NOT proved: output {j}: {({a: r[a] for a in r if a in ('c1', 'c2', 'c3a', 'c3b', 'c4', 'c5', 'member', 'kick', 'load', 'need', 'why')})}")
    if good:
        import numpy as np
        q = lambda name: np.round(np.percentile([r[name] for r in good], [0, 25, 50, 75, 100]), 4).tolist()
        print(f"   over the sets that hold (least, quartiles, most): spikes of the trains before the output is surely over a threshold {q('need')}; its reading with the trains as run {q('reading')} thresholds; "
              f"its drive {q('drive')}; the bound on what it sends {q('g')} peaks")
        print(f"   largest load on another neuron {q('load')} thresholds; on a kicked neuron, with no credit for inhibition {q('member')}; the most inhibition a kicked neuron can get {q('kick')} thresholds "
              f"(a kick fails under {str(k.kick_room)[:5]}); what is left after a shield ends {q('left')}")
        print(f"   outputs with a synapse onto themselves {sum(1 for r in good if r['own_self'])}; outputs that inhibit {sum(1 for r in good if r['out_sign'] < 0)}; "
              f"sets in which a kicked neuron has a synapse onto itself {sum(1 for r in good if r['member_self'])}; neurons whose exciting load alone is a threshold or more and that the shield holds, per set with a shield: "
              f"{q('credited') if any(r['shield'] for r in good) else []}")
    (L.OUT / "lim-proved-senses-exact.json").write_text(json.dumps([dict(neuron=s_["neuron"], **{a: (v if not isinstance(v, bool) else bool(v)) for a, v in r.items()}) for s_, r in zip(sets, res)]))
    print(f"{time.time() - started:.0f} s")


if __name__ == "__main__":
    main()

"""Referee check A: the kernel numbers of section 4f, from the model's equations, in 60-digit arithmetic (mpmath),
and the claim that a train with gaps >= g has activity at most Y(g), attained on a lattice (dynamic programme).
No lim_*.py and no tln is imported here."""
import sys
from pathlib import Path
import numpy as np
import mpmath as mp

mp.mp.dps = 60
STEP, TAU_M, TAU_S = mp.mpf("0.1"), mp.mpf(20), mp.mpf(5)
THETA, OMEGA = mp.mpf(7), mp.mpf("0.275")
keep, fade = mp.e ** (-STEP / TAU_M), mp.e ** (-STEP / TAU_S)


def h(q):
    return (keep ** q - fade ** q) / (TAU_M / TAU_S - 1)


N = 12000
H = [h(q) for q in range(0, N + 1)]          # H[0] = 0
peak_at = max(range(1, N + 1), key=lambda q: H[q])
peak = H[peak_at]
print(f"peak h* = {mp.nstr(peak, 15)} at q = {peak_at}; h[91], h[92], h[93] = {mp.nstr(H[91], 12)}, {mp.nstr(H[92], 12)}, {mp.nstr(H[93], 12)}")
print(f"continuous-time peak: t* = {mp.nstr(mp.log(TAU_M / TAU_S) * TAU_M * TAU_S / (TAU_M - TAU_S), 8)} ms, h(t*) = {mp.nstr((TAU_S / (TAU_M - TAU_S)) * ((TAU_M / TAU_S) ** (-TAU_S / (TAU_M - TAU_S)) - (TAU_M / TAU_S) ** (-TAU_M / (TAU_M - TAU_S))), 12)}")
rising = all(H[q + 1] > H[q] for q in range(0, peak_at))
falling = all(H[q + 1] < H[q] for q in range(peak_at, N))
print(f"h on the grid strictly rises for q < {peak_at}: {rising}; strictly falls after: {falling}; h >= 0: {all(x >= 0 for x in H)}")
T = THETA / (OMEGA * peak)
print(f"T = theta / (omega h*) = {mp.nstr(T, 15)}   (note: 0.275 as a float is {mp.nstr(mp.mpf(0.275), 20)})")


def lattice(g):
    """Closed form of the infinite lattice sum for each offset o = 1..g: sum_{m>=0} h[o + m g]."""
    best, at = None, None
    for o in range(1, g + 1):
        v = (keep ** o / (1 - keep ** g) - fade ** o / (1 - fade ** g)) / (TAU_M / TAU_S - 1)
        if best is None or v > best:
            best, at = v, o
    return best / peak, at


Y = {}
for g in (66, 67, 23, 22, 2, 1):
    Y[g], off = lattice(g)
    print(f"Y({g}) = {mp.nstr(Y[g], 15)}  (best offset {off}; lattice points nearest the peak: {[off + m * g for m in range(0, 4)]})")

# the same with the note's truncation (h up to q = 6000), to see what the stored box is
for g, stored in ((66, 4.896751938053538), (23, 13.833996315077695), (1, 317.4803697106754)):
    print(f"   stored box for gap {g}: {stored!r}; mine minus stored = {mp.nstr(Y[g] - mp.mpf(stored), 5)} (relative {mp.nstr((Y[g] - mp.mpf(stored)) / Y[g], 5)})")
print(f"   stored T 161.6277169204011; mine minus stored = {mp.nstr(T - mp.mpf(161.6277169204011), 5)}; stored peak 0.15748873980000214; mine minus stored = {mp.nstr(peak - mp.mpf(0.15748873980000214), 5)}")

# dynamic programme: the most that ANY set of spike positions q_1 < q_2 < ... in 1..N with gaps >= g can give
hf = np.array([float(x) for x in H])
for g in (66, 23, 5, 2, 1):
    best_from = np.zeros(N + 2 + g)          # best_from[q]: the most from positions >= q
    take = np.zeros(N + 2, dtype=bool)
    for q in range(N, 0, -1):
        with_q = hf[q] + best_from[q + g]
        if with_q > best_from[q + 1]:
            best_from[q], take[q] = with_q, True
        else:
            best_from[q] = best_from[q + 1]
    # read the optimal positions
    pos, q = [], 1
    while q <= N:
        if take[q] and abs(best_from[q] - (hf[q] + best_from[q + g])) == 0 and best_from[q] > best_from[q + 1]:
            pos.append(q)
            q += g
        else:
            q += 1
    gaps = np.diff(pos)
    print(f"gap >= {g}: DP optimum over all trains in 1..{N} = {best_from[1] / float(peak):.12f} peaks; lattice Y({g}) = {float(Y[g]) if g in Y else float(lattice(g)[0]):.12f};"
          f" optimal train: {len(pos)} spikes, first {pos[:3]}, all gaps exactly {g}: {bool((gaps == g).all())}; DP <= lattice: {best_from[1] / float(peak) <= (float(Y[g]) if g in Y else float(lattice(g)[0])) + 1e-12}")

# a brute-force check of the lattice claim on random trains (gaps >= g, random offsets): none may exceed Y(g)
rng = np.random.default_rng(1)
worst = {}
for g in (66, 23):
    top = 0.0
    for _ in range(20000):
        gaps = g + (rng.integers(0, 3 * g, size=400) * (rng.random(400) < rng.uniform(0, 1)))
        posn = np.cumsum(gaps) - int(rng.integers(0, 60 * g))
        posn = posn[(posn >= 1) & (posn <= N)]
        top = max(top, hf[posn].sum() / float(peak))
    worst[g] = top
    print(f"random trains with gaps >= {g}: the largest activity seen {top:.6f} <= Y({g}) = {float(Y[g]):.6f}: {top <= float(Y[g])}")

# what a regular train at exactly 150 a second (period 66.67 steps, rounded to steps) gives
times = np.round(np.arange(0, 400) * (1000.0 / 150.0 / 0.1)).astype(int)
print(f"a 150-a-second train rounded to steps has gaps {sorted(set(np.diff(times).tolist()))}")
print(f"first passage after one unit arrives: h[1] = {mp.nstr(H[1], 10)}; synapses needed to pass threshold one step after arrival: {mp.nstr(THETA / (OMEGA * H[1]), 8)}")
print(f"h[q]/h* at q = 1, 2, 3: {[mp.nstr(H[q] / peak, 6) for q in (1, 2, 3)]}; largest step of h/h* between neighbouring q on the rise: {mp.nstr(max(H[q + 1] - H[q] for q in range(0, peak_at)) / peak, 6)}")

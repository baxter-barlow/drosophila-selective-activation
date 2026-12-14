/* The loop of tln.spiking.run_trial, compiled. See tln/compiled.py, which builds and calls it.

   It does, for every neuron, the arithmetic of run_trial in the same order, so that every potential, every spike
   and every step is the same. For that it must be built WITHOUT fused multiply-add and without fast-math
   (-ffp-contract=off -fno-fast-math): a fused multiply-add rounds once where the plain loop rounds twice.

   Only for the case run_trial calls simple: the reset voltage is the resting voltage, and the delay is at least one
   step. The sensory spikes are drawn in Python by NumPy's generator, in the order in which run_trial draws them, and
   handed over as two lists sorted by step: the random kicks and the kicks at chosen steps. Each list holds a neuron at
   most once in a step, as `v[index] += kick` in NumPy adds once however often an index is repeated.

   The neurons touched so far are kept side by side in `v` and `g` ("packed"); a neuron joins when it is first kicked
   or first receives something. Until then it sits exactly at rest, which the update leaves exactly where it is, so
   joining late changes nothing.

   Returns the number of spikes, or -1 if `record` is set and there are more spikes than `capacity`. */
#include <stdint.h>
#include <stdlib.h>

static int by_number(const void *a, const void *b)
{
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}

int64_t tln_run(int64_t count, const int64_t *starts, const int64_t *targets, const double *sizes,
                int64_t steps, int64_t delay, int64_t frozen_for,
                double rest, double threshold, double keep, double fade, double carry, double kick,
                int64_t n_random, const int32_t *random_step, const int32_t *random_neuron,
                int64_t n_forced, const int32_t *forced_step, const int32_t *forced_neuron,
                const uint8_t *never_frozen, const uint8_t *sends,
                int64_t *counts, int64_t record, int64_t capacity, int32_t *spike_step, int32_t *spike_neuron)
{
    int32_t *slot = malloc(count * sizeof *slot), *ids = malloc(count * sizeof *ids);
    int32_t *fired = malloc(count * sizeof *fired), *got = malloc(count * sizeof *got), *kicked = malloc(count * sizeof *kicked);
    int32_t *ring = malloc(delay * count * sizeof *ring);          /* the spikes of the last `delay` steps, by step */
    int64_t *ring_n = calloc(delay, sizeof *ring_n), *wake = calloc(count, sizeof *wake);
    double *v = malloc(count * sizeof *v), *g = malloc(count * sizeof *g), *arrived = calloc(count, sizeof *arrived);
    uint8_t *marked = calloc(count, 1), *listed = calloc(count, 1);
    int64_t held = 0, made = 0, at_random = 0, at_forced = 0, result = 0;
    if (!slot || !ids || !fired || !got || !kicked || !ring || !ring_n || !wake || !v || !g || !arrived || !marked || !listed) { result = -2; goto done; }
    for (int64_t i = 0; i < count; i++) { slot[i] = -1; counts[i] = 0; }
#define JOIN(n) do { if (slot[n] < 0) { slot[n] = (int32_t)held; ids[held] = (int32_t)(n); v[held] = rest; g[held] = 0.0; held++; } } while (0)
    for (int64_t k = 0; k < n_random; k++) JOIN(random_neuron[k]);
    for (int64_t k = 0; k < n_forced; k++) JOIN(forced_neuron[k]);
    for (int64_t step = 0; step < steps; step++) {
        /* 1. the update: rest + (v - rest) * keep + g * carry, then g * fade; and whether anybody is above threshold */
        int above = 0;
        for (int64_t i = 0; i < held; i++) {
            double t = (v[i] - rest) * keep;
            t = t + rest;
            t = t + g[i] * carry;
            v[i] = t;
            g[i] = g[i] * fade;
            above |= (t > threshold);
        }
        /* this step's kicks */
        int64_t n_kicked = 0;
        while (at_random < n_random && random_step[at_random] == step) {
            int32_t i = slot[random_neuron[at_random++]];
            v[i] += kick;
            kicked[n_kicked++] = i;
        }
        while (at_forced < n_forced && forced_step[at_forced] == step) {
            int32_t i = slot[forced_neuron[at_forced++]];
            v[i] += kick;
            kicked[n_kicked++] = i;
        }
        /* 2. who is above threshold now, in the order of the neurons' numbers. If nobody was above after the update,
              only a kicked neuron can be. */
        int64_t n_fired = 0;
        if (above) {
            for (int64_t i = 0; i < held; i++) if (v[i] > threshold) fired[n_fired++] = ids[i];
        } else {
            for (int64_t k = 0; k < n_kicked; k++) {
                int32_t i = kicked[k];
                if (v[i] > threshold && !listed[i]) { listed[i] = 1; fired[n_fired++] = ids[i]; }
            }
            for (int64_t k = 0; k < n_kicked; k++) listed[kicked[k]] = 0;
        }
        if (n_fired > 1) qsort(fired, n_fired, sizeof *fired, by_number);
        /* 3. what was sent `delay` steps ago arrives; a frozen receiver does not take it. For each receiver the
              arrivals are added up in the order sent, and the sum is then added to its g. */
        int64_t place = step % delay, n_got = 0;
        const int32_t *sent = ring + place * count;
        for (int64_t k = 0; k < ring_n[place]; k++) {
            int32_t sender = sent[k];
            if (!sends[sender]) continue;
            for (int64_t e = starts[sender]; e < starts[sender + 1]; e++) {
                int64_t r = targets[e];
                if (wake[r] <= step) {
                    arrived[r] += sizes[e];
                    if (!marked[r]) { marked[r] = 1; got[n_got++] = (int32_t)r; }
                }
            }
        }
        for (int64_t k = 0; k < n_got; k++) {
            int32_t r = got[k];
            JOIN(r);
            g[slot[r]] += arrived[r];
            arrived[r] = 0.0;
            marked[r] = 0;
        }
        /* 4. this step's spikes are kept for `delay` steps, and the neurons that fired are reset */
        if (record && made + n_fired > capacity) { result = -1; goto done; }
        int32_t *keep_here = ring + place * count;
        for (int64_t k = 0; k < n_fired; k++) {
            int32_t n = fired[k], i = slot[n];
            keep_here[k] = n;
            if (record) { spike_step[made] = (int32_t)step; spike_neuron[made] = n; }
            made++;
            v[i] = rest;
            g[i] = 0.0;
            wake[n] = never_frozen[n] ? 0 : step + frozen_for + 1;
            counts[n]++;
        }
        ring_n[place] = n_fired;
    }
    result = made;
done:
    free(slot); free(ids); free(fired); free(got); free(kicked); free(ring); free(ring_n); free(wake);
    free(v); free(g); free(arrived); free(marked); free(listed);
    return result;
}

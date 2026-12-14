"""The published spiking model of the fly brain (Shiu et al. 2024), written out directly.

Every neuron is a leaky integrate-and-fire unit with the same parameters:

    dv/dt = (rest - v + g) / membrane        dg/dt = -g / synapse

A spike of a sending neuron adds (number of synapses) x (weight) to g of the receiver,
after a delay, with a minus sign if the sender inhibits. A neuron spikes when v passes
the threshold; v and g are then reset and frozen for the refractory time. Stimulated
neurons receive kicks at random times (Poisson), each large enough to make them spike,
and have no refractory time.

This is an independent implementation, not a copy of the original, which runs on the
Brian2 simulator. Three details of that simulator matter and were found by comparing
voltages and spikes step by step with it:

- a spike that arrives while the receiver is refractory is discarded, not kept for later;
- a neuron that spikes at step s is frozen for steps s+1 to s+21 and runs again at s+22
  (with the published 2.2 ms and steps of 0.1 ms);
- a kick to a stimulated neuron makes it spike in the same step.

One detail of the original is **not** matched (found by the review of 2026-12-08, by comparing with Brian2 2.11 kick by
kick). Here every kick makes a stimulated neuron spike, so it fires at the rate asked for. In the original a kick that
falls in the step in which the neuron spikes is wiped out by the reset, so a neuron asked for a rate r fires at
`r / (1 + r * step)`: 147.8 a second for 150, 196.1 for 200 (the published example output has 196.75 for 200 and
98.98 for 100, and no two spikes of a stimulated neuron in consecutive steps). Every stimulus of this project is
therefore 1.5% to 2% stronger than the same nominal rate in the original; downstream the difference is small (the
feeding motor neuron fires at 93.9 against 93.3 a second at 200, notes/phase2-results.md). With the original's own
stimulated trains given as forced kicks this implementation matches it spike for spike, which is what the check of
`scripts/fly_reproduce.py` against the original's output shows. All results of the project were made with the
behaviour as it is, so it is left unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

FloatArray: TypeAlias = npt.NDArray[np.float64]
IntArray: TypeAlias = npt.NDArray[np.int64]


@dataclass(frozen=True)
class SpikingParameters:
    """Voltages in millivolts, times in milliseconds. The defaults are the published values."""

    rest: float = -52.0
    reset: float = -52.0
    threshold: float = -45.0
    membrane: float = 20.0
    synapse: float = 5.0
    refractory: float = 2.2
    delay: float = 1.8
    weight: float = 0.275
    kick_factor: float = 250.0
    step: float = 0.1


@dataclass(frozen=True)
class SpikingNetwork:
    """Connections stored by sending neuron: the targets and signed synapse counts of neuron i are a slice."""

    count: int
    starts: IntArray
    targets: IntArray
    synapses: FloatArray
    parameters: SpikingParameters = field(default_factory=SpikingParameters)


@dataclass(frozen=True)
class Trial:
    """Spike counts of every neuron over one run, and the spikes themselves when asked for."""

    counts: IntArray
    duration: float
    spikes: list[tuple[int, int]]

    @property
    def rates(self) -> FloatArray:
        """Spikes per second."""
        return np.asarray(self.counts / (self.duration / 1000.0), dtype=np.float64)


def build_spiking(
    count: int, pre: IntArray, post: IntArray, signed_synapses: FloatArray, parameters: SpikingParameters | None = None
) -> SpikingNetwork:
    """Builds the network from a list of connections: sender, receiver, and synapse count signed by the sender."""
    if not (len(pre) == len(post) == len(signed_synapses)):
        raise ValueError("pre, post and signed_synapses must have the same length.")
    if len(pre) and (pre.min() < 0 or post.min() < 0 or pre.max() >= count or post.max() >= count):
        raise ValueError("A connection names a neuron outside 0..count-1.")
    order = np.argsort(pre, kind="stable")
    starts = np.zeros(count + 1, dtype=np.int64)
    np.cumsum(np.bincount(pre, minlength=count), out=starts[1:])
    return SpikingNetwork(
        count,
        starts,
        np.asarray(post[order], dtype=np.int64),
        np.asarray(signed_synapses[order], dtype=np.float64),
        parameters if parameters is not None else SpikingParameters(),
    )


CHUNK = 4096
"""Neurons updated together in the whole-brain update: small enough that their state stays in a processor's own cache."""


def run_trial(
    network: SpikingNetwork,
    stimulated: IntArray,
    rates: FloatArray,
    duration: float,
    rng: np.random.Generator,
    silenced: IntArray | None = None,
    record: bool = False,
    forced: list[tuple[int, int]] | None = None,
) -> Trial:
    """One run from rest. Gives exactly the spikes of `run_trial_plain`, faster.

    Four things make it faster, none of which changes a single number:

    - A neuron that has never received anything sits at rest and need not be updated, so
      only the neurons touched so far are worked on. Once a tenth of all neurons have
      been touched, every neuron is updated, which is then the quicker way.
    - Instead of counting down each neuron's frozen steps, the step at which it wakes is
      stored, so nothing has to be done for frozen neurons at each step.
    - When the reset voltage is the resting voltage (as published), a frozen neuron sits
      exactly at rest with no input waiting, and the update formula leaves such a neuron
      exactly where it is. Frozen neurons then need no special case, and the whole-brain
      update is done in place, a few thousand neurons at a time, so that memory is read
      and written once per step and not once per arithmetic operation.
    - Arriving input is added only where it arrives.
    """
    p = network.parameters
    if len(stimulated) != len(rates):
        raise ValueError("One rate is needed for each stimulated neuron.")
    steps = int(round(duration / p.step))
    delay = int(round(p.delay / p.step))
    frozen_for = int(round(p.refractory / p.step)) - 1
    keep = float(np.exp(-p.step / p.membrane))
    fade = float(np.exp(-p.step / p.synapse))
    carry = (fade - keep) / (1.0 - p.membrane / p.synapse)
    kick = p.weight * p.kick_factor
    chance = rates * (p.step / 1000.0)
    simple = p.reset == p.rest and p.rest < p.threshold

    count = network.count
    v = np.full(count, p.rest)
    g = np.zeros(count)
    wake = np.zeros(count, dtype=np.int64)  # the first step at which the neuron is awake again
    arrived = np.zeros(count)  # input arriving in the current step; all zero between steps
    above = np.zeros(count, dtype=np.bool_)
    spare = np.empty(min(CHUNK, count))
    # Views of v, g and above, a chunk at a time. They stay valid because in the simple case v and g are only changed in place.
    chunks = [(v[a : a + CHUNK], g[a : a + CHUNK], above[a : a + CHUNK]) for a in range(0, count, CHUNK)]
    never_frozen = np.zeros(count, dtype=np.bool_)
    never_frozen[stimulated] = True
    sends = np.ones(count, dtype=np.bool_)
    if silenced is not None:
        sends[silenced] = False
    counts = np.zeros(count, dtype=np.int64)
    waiting: list[IntArray] = [np.empty(0, dtype=np.int64) for _ in range(delay)]
    spikes: list[tuple[int, int]] = []
    starts, targets = network.starts, network.targets
    sizes = network.synapses * p.weight
    forced_at: dict[int, IntArray] = {}
    touched = np.zeros(count, dtype=np.bool_)
    touched[stimulated] = True
    for at, neuron in forced or []:
        forced_at[at] = np.append(forced_at.get(at, np.empty(0, dtype=np.int64)), neuron)
        never_frozen[neuron] = True
        touched[neuron] = True
    live = np.flatnonzero(touched)
    everyone = False
    nobody = np.empty(0, dtype=np.int64)

    for step in range(steps):
        # 1. integrate the neurons that are not frozen. In the whole-brain simple case, neurons already above
        #    the threshold are noted here, before the kicks, which only matter for the kicked neurons.
        whole = everyone and simple
        if whole:
            for v_part, g_part, above_part in chunks:
                spare_part = spare[: len(v_part)]
                # rest + (v - rest) * keep + g * carry, in place and in the same order of operations
                np.subtract(v_part, p.rest, out=v_part)
                np.multiply(v_part, keep, out=v_part)
                np.add(v_part, p.rest, out=v_part)
                np.multiply(g_part, carry, out=spare_part)
                np.add(v_part, spare_part, out=v_part)
                np.multiply(g_part, fade, out=g_part)
                np.greater(v_part, p.threshold, out=above_part)
        elif everyone:
            awake_all = wake <= step
            v = np.where(awake_all, p.rest + (v - p.rest) * keep + g * carry, v)
            g = np.where(awake_all, g * fade, g)
        else:
            v_live = v[live]
            g_live = g[live]
            if simple:
                v[live] = p.rest + (v_live - p.rest) * keep + g_live * carry
                g[live] = g_live * fade
            else:
                awake = wake[live] <= step
                v[live] = np.where(awake, p.rest + (v_live - p.rest) * keep + g_live * carry, v_live)
                g[live] = np.where(awake, g_live * fade, g_live)
        # then this step's kicks
        kicked = stimulated[rng.random(len(stimulated)) < chance] if len(stimulated) else nobody
        v[kicked] += kick
        if step in forced_at:
            v[forced_at[step]] += kick
            kicked = np.concatenate([kicked, forced_at[step]])
        # 2. detect spikes (a frozen neuron sits at the reset voltage; in the simple case that is below the threshold)
        if whole:
            fired = np.flatnonzero(above)
            pushed = kicked[v[kicked] > p.threshold] if len(kicked) else nobody
            if len(pushed):
                fired = np.union1d(fired, pushed)
        elif everyone:
            fired = np.flatnonzero(awake_all & (v > p.threshold))
        elif simple:
            fired = live[v[live] > p.threshold]
        else:
            fired = live[awake & (v[live] > p.threshold)]
        # 3. deliver spikes sent `delay` ago; a receiver that is frozen does not take them
        arriving = waiting[step % delay] if delay else fired
        if len(arriving):
            arriving = arriving[sends[arriving]]
        if len(arriving):
            lengths = starts[arriving + 1] - starts[arriving]
            total = int(lengths.sum())
            if total:
                ends = np.cumsum(lengths)
                entries = np.arange(total) + np.repeat(starts[arriving] - (ends - lengths), lengths)
                receivers = targets[entries]
                taken = wake[receivers] <= step
                receivers = receivers[taken]
                # Add up what arrives at each receiver, in order, then add the sum to g: the same sums as the plain run.
                np.add.at(arrived, receivers, sizes[entries][taken])
                g[receivers] += arrived[receivers]
                arrived[receivers] = 0.0
                if not everyone and not bool(touched[receivers].all()):
                    touched[receivers] = True
                    live = np.flatnonzero(touched)
                    everyone = len(live) > count // 10
        if delay:
            waiting[step % delay] = fired
        # 4. reset the neurons that fired
        if len(fired):
            v[fired] = p.reset
            g[fired] = 0.0
            wake[fired] = np.where(never_frozen[fired], 0, step + frozen_for + 1)
            counts[fired] += 1
            if record:
                spikes.extend((step, int(neuron)) for neuron in fired)
    return Trial(counts, duration, spikes)


def run_trial_plain(
    network: SpikingNetwork,
    stimulated: IntArray,
    rates: FloatArray,
    duration: float,
    rng: np.random.Generator,
    silenced: IntArray | None = None,
    record: bool = False,
    forced: list[tuple[int, int]] | None = None,
) -> Trial:
    """One run from rest, updating every neuron at every step. Slow and simple: the reference for `run_trial`.

    `stimulated` are the neurons given Poisson kicks, at `rates` spikes per second each.
    `silenced` neurons send nothing. With `record`, every spike is kept as (step, neuron).
    `forced` adds kicks at chosen (step, neuron) pairs, for tests that need exact timing;
    like stimulated neurons, the neurons it names have no refractory time.

    With a refractory time that rounds to no step at all this function still freezes a neuron for one step, and
    `run_trial` does not; they agree at one step, at two, and at the published 22.
    """
    p = network.parameters
    if len(stimulated) != len(rates):
        raise ValueError("One rate is needed for each stimulated neuron.")
    steps = int(round(duration / p.step))
    delay = int(round(p.delay / p.step))
    frozen_for = int(round(p.refractory / p.step)) - 1
    keep = float(np.exp(-p.step / p.membrane))
    fade = float(np.exp(-p.step / p.synapse))
    # Exact solution of the two equations over one step: how much of g reaches v.
    carry = (fade - keep) / (1.0 - p.membrane / p.synapse)
    kick = p.weight * p.kick_factor
    chance = rates * (p.step / 1000.0)

    v = np.full(network.count, p.rest)
    g = np.zeros(network.count)
    frozen = np.zeros(network.count, dtype=np.int64)
    never_frozen = np.zeros(network.count, dtype=np.bool_)
    never_frozen[stimulated] = True
    sends = np.ones(network.count, dtype=np.bool_)
    if silenced is not None:
        sends[silenced] = False
    counts = np.zeros(network.count, dtype=np.int64)
    waiting: list[IntArray] = [np.empty(0, dtype=np.int64) for _ in range(delay)]
    spikes: list[tuple[int, int]] = []
    starts, targets = network.starts, network.targets
    sizes = network.synapses * p.weight
    forced_at: dict[int, list[int]] = {}
    for at, neuron in forced or []:
        forced_at.setdefault(at, []).append(neuron)
        never_frozen[neuron] = True

    for step in range(steps):
        # 1. integrate the neurons that are not frozen, then apply this step's kicks
        awake = frozen == 0
        v = np.where(awake, p.rest + (v - p.rest) * keep + g * carry, v)
        g = np.where(awake, g * fade, g)
        frozen = np.maximum(frozen - 1, 0)
        if len(stimulated):
            kicked = stimulated[rng.random(len(stimulated)) < chance]
            v[kicked] += kick
        if step in forced_at:
            v[forced_at[step]] += kick
        # 2. detect spikes
        fired = np.flatnonzero(awake & (v > p.threshold))
        # 3. deliver spikes sent `delay` ago; a receiver that is frozen does not take them
        arriving = waiting[step % delay] if delay else fired
        if len(arriving):
            arriving = arriving[sends[arriving]]
        if len(arriving):
            lengths = starts[arriving + 1] - starts[arriving]
            total = int(lengths.sum())
            if total:
                ends = np.cumsum(lengths)
                entries = np.arange(total) + np.repeat(starts[arriving] - (ends - lengths), lengths)
                receivers = targets[entries]
                taken = awake[receivers]
                g += np.bincount(receivers[taken], weights=sizes[entries][taken], minlength=network.count)
        if delay:
            waiting[step % delay] = fired
        # 4. reset the neurons that fired
        if len(fired):
            v[fired] = p.reset
            g[fired] = 0.0
            frozen[fired] = np.where(never_frozen[fired], 0, frozen_for)
            counts[fired] += 1
            if record:
                spikes.extend((step, int(neuron)) for neuron in fired)
    return Trial(counts, duration, spikes)


def mean_rates(
    network: SpikingNetwork,
    stimulated: IntArray,
    rates: FloatArray,
    duration: float,
    runs: int,
    seed: int,
    silenced: IntArray | None = None,
) -> FloatArray:
    """Spikes per second of every neuron, averaged over several runs with different random kicks."""
    total = np.zeros(network.count)
    for run in range(runs):
        total += run_trial(network, stimulated, rates, duration, np.random.default_rng([seed, run]), silenced).rates
    return np.asarray(total / runs, dtype=np.float64)

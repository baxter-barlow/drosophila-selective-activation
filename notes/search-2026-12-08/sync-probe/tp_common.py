"""Pulse protocols: what the steps share.

A PULSE of a channel is one spike of every sensory neuron of the channel at the same step (what a flash of light on a
genetic line does). A protocol is a list of pulses (channel, step); the brain starts at rest and nothing is random.

The DIRECT RULE says what an output does from its own synapses with the pulsed sensory neurons alone: the output is
taken out of the brain, given the summed synapses of each pulse (0.275 mV a synapse, with the sender's sign) 1.8 ms
after it, and stepped with the simulator's own update. Between resets its potential is sum of w h(t), with
h(t) = (exp(-t/20) - exp(-t/5)) / 3, so it fires when that sum passes 7 mV (Lemma 1 of the direction `timing`).
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tv_common import BASE, CHANNELS, DESCRIPTION, NAMES, network  # noqa: E402,F401

OUT = BASE / "sync-probe" / "test5"
OUTPUTS = np.array(DESCRIPTION["outputs"], dtype=np.int64)
STEP, DELAY, FROZEN, THETA, WEIGHT = 0.1, 18, 22, 7.0, 0.275
KEEP, FADE = float(np.exp(-STEP / 20.0)), float(np.exp(-STEP / 5.0))
CARRY = (FADE - KEEP) / (1.0 - 20.0 / 5.0)
SEED = 20261209


def volley_weights(net, neurons=None):
    """Signed synapse counts from each channel's pulse onto the chosen neurons (all outputs if none are given): rows neurons, columns the 212 channels."""
    rows = OUTPUTS if neurons is None else np.asarray(neurons)
    place = np.full(net.count, -1, dtype=np.int64)
    place[rows] = np.arange(len(rows))
    out = np.zeros((len(rows), len(CHANNELS)))
    for c, members in enumerate(CHANNELS):
        for i in members:
            targets = net.targets[net.starts[i]:net.starts[i + 1]]
            at = place[targets]
            np.add.at(out[:, c], at[at >= 0], net.synapses[net.starts[i]:net.starts[i + 1]][at >= 0])
    return out


def isolated(arrivals, steps):
    """Spike counts and first-spike steps of neurons each taken out of the brain.

    arrivals: {step of the pulse: array of summed weights in mV, one for each neuron}. The update is the simulator's,
    in its order: integrate, detect, take what arrives (unless frozen), reset.
    """
    n = len(next(iter(arrivals.values())))
    v, g = np.zeros(n), np.zeros(n)
    wake = np.zeros(n, dtype=np.int64)
    counts, first = np.zeros(n, dtype=np.int64), np.full(n, -1, dtype=np.int64)
    due = {s + DELAY: w for s, w in arrivals.items()}
    for step in range(steps):
        v = v * KEEP + g * CARRY
        g = g * FADE
        fired = v > THETA
        if step in due:
            g = g + np.where(wake <= step, due[step], 0.0)
        if fired.any():
            v[fired], g[fired] = 0.0, 0.0
            wake[fired] = step + FROZEN
            counts[fired] += 1
            first[fired & (first < 0)] = step
    return counts, first


def run(net, pulses, steps, jitter=None, record=False):
    """The whole brain from rest for the pulses [(channel, step)]; jitter = (sigma in ms, seed) moves every spike by its own normal draw."""
    from tln.spiking import run_trial
    kicks = []
    rng = np.random.default_rng([SEED, 77, jitter[1]]) if jitter else None
    for c, s in pulses:
        if jitter:
            moved = np.maximum(0, np.rint(s + rng.normal(0.0, jitter[0] / STEP, len(CHANNELS[c]))).astype(np.int64))
            kicks += [(int(t), int(n)) for t, n in zip(moved, CHANNELS[c])]
        else:
            kicks += [(int(s), int(n)) for n in CHANNELS[c]]
    trial = run_trial(net, np.empty(0, dtype=np.int64), np.empty(0), steps * STEP, np.random.default_rng(0), None, record, kicks)
    return trial

"""The spiking model on networks small enough to work out by hand."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tln.spiking import SpikingNetwork, SpikingParameters, build_spiking, mean_rates, run_trial, run_trial_plain


def network(connections: list[tuple[int, int, float]], count: int) -> SpikingNetwork:
    pre = np.array([c[0] for c in connections], dtype=np.int64)
    post = np.array([c[1] for c in connections], dtype=np.int64)
    synapses = np.array([c[2] for c in connections], dtype=np.float64)
    return build_spiking(count, pre, post, synapses)


ONLY_FIRST = np.array([0], dtype=np.int64)


def test_a_stimulated_neuron_spikes_at_each_kick() -> None:
    # Replays the same random numbers: every kick makes the neuron spike in the same step. This is how the project's
    # simulator behaves, not how the original does: there a kick in the step in which the neuron spikes is lost to
    # the reset (see the docstring of tln.spiking), so at 400 a second it would fire about 385 times a second.
    net = network([], 1)
    rate = np.array([400.0])
    trial = run_trial(net, ONLY_FIRST, rate, 500.0, np.random.default_rng(5), record=True)
    replay = np.random.default_rng(5)
    expected = [step for step in range(5000) if replay.random(1)[0] < 400.0 * 0.0001]
    assert [step for step, _ in trial.spikes] == expected
    assert trial.counts[0] == len(expected)
    assert 120 < len(expected) < 280
    assert trial.rates[0] == pytest.approx(len(expected) / 0.5)


def test_input_that_arrives_during_the_refractory_time_is_lost() -> None:
    # A sender spiking every 0.7 ms through 120 synapses. The spike steps of the receiver below were
    # produced by the original simulator (Brian2 2.11) set up as in the published model. Input that
    # arrives while the receiver is frozen is discarded, so it needs the full run-up again each time.
    net = network([(0, 1, 120.0)], 2)
    train = [(step, 0) for step in range(0, 300, 7)]
    trial = run_trial(net, np.empty(0, dtype=np.int64), np.empty(0), 40.0, np.random.default_rng(0), record=True, forced=train)
    assert [step for step, neuron in trial.spikes if neuron == 0] == list(range(0, 300, 7))
    assert [step for step, neuron in trial.spikes if neuron == 1] == [42, 91, 140, 189, 238, 287]


def one_early_spike(net: SpikingNetwork) -> tuple[int, int]:
    """A seed for which the stimulated neuron spikes exactly once in 40 ms, and the step of that spike."""
    for seed in range(200):
        trial = run_trial(net, ONLY_FIRST, np.array([20.0]), 40.0, np.random.default_rng(seed), record=True)
        mine = [step for step, neuron in trial.spikes if neuron == 0]
        if len(mine) == 1 and mine[0] < 100:
            return seed, mine[0]
    raise AssertionError("no suitable seed")


def test_one_strong_spike_makes_the_receiver_fire_when_the_formula_says() -> None:
    # After a spike arrives, the receiver's voltage is rest + weight * (e^(-t/20) - e^(-t/5)) / 3.
    parameters = SpikingParameters()
    synapses = 220.0
    net = network([(0, 1, synapses)], 2)
    seed, sent = one_early_spike(net)
    trial = run_trial(net, ONLY_FIRST, np.array([20.0]), 40.0, np.random.default_rng(seed), record=True)
    arrival = sent + round(parameters.delay / parameters.step)
    size = synapses * parameters.weight
    crossing = next(
        k
        for k in range(1, 400)
        if size * (math.exp(-k * 0.1 / 20.0) - math.exp(-k * 0.1 / 5.0)) / 3.0 > parameters.threshold - parameters.rest
    )
    assert [step for step, neuron in trial.spikes if neuron == 1] == [arrival + crossing]


def test_one_weaker_spike_is_not_enough() -> None:
    # The voltage peaks at 0.1575 times the weight; 150 synapses give 6.5 mV, short of the 7 mV needed.
    net = network([(0, 1, 150.0)], 2)
    seed, _ = one_early_spike(net)
    trial = run_trial(net, ONLY_FIRST, np.array([20.0]), 40.0, np.random.default_rng(seed))
    assert trial.counts[1] == 0


def test_steady_drive_fires_the_receiver_above_the_threshold_drive_only() -> None:
    # A sender at r spikes per second through s synapses holds g near s * 0.275 * r * 0.005 mV.
    # The receiver needs more than 7 mV: at 200 per second that is more than 25.5 synapses.
    # (Close below that, bunched input spikes still cause the odd spike, so the low case is well below.)
    below = mean_rates(network([(0, 1, 8.0)], 2), ONLY_FIRST, np.array([200.0]), 1000.0, 3, seed=1)
    above = mean_rates(network([(0, 1, 60.0)], 2), ONLY_FIRST, np.array([200.0]), 1000.0, 3, seed=1)
    assert below[1] == 0.0
    assert above[1] > 30.0


def test_inhibition_cancels_and_never_excites() -> None:
    cancelled = network([(0, 1, 300.0), (0, 1, -300.0)], 2)
    inhibited = network([(0, 1, -500.0)], 2)
    for net in (cancelled, inhibited):
        trial = run_trial(net, ONLY_FIRST, np.array([300.0]), 300.0, np.random.default_rng(2))
        assert trial.counts[0] > 50
        assert trial.counts[1] == 0


def test_an_inhibitory_neuron_can_hold_back_a_driven_one() -> None:
    # Neuron 0 drives neuron 2; neuron 1, also stimulated, inhibits it.
    drive = [(0, 2, 60.0)]
    free = mean_rates(network(drive, 3), np.array([0, 1], dtype=np.int64), np.array([200.0, 200.0]), 1000.0, 3, seed=3)
    held = mean_rates(network(drive + [(1, 2, -60.0)], 3), np.array([0, 1], dtype=np.int64), np.array([200.0, 200.0]), 1000.0, 3, seed=3)
    assert free[2] > 30.0
    assert held[2] < free[2] / 4


def test_a_silenced_neuron_sends_nothing() -> None:
    net = network([(0, 1, 400.0)], 2)
    rng = np.random.default_rng(4)
    assert run_trial(net, ONLY_FIRST, np.array([100.0]), 300.0, rng).counts[1] > 5
    silent = run_trial(net, ONLY_FIRST, np.array([100.0]), 300.0, np.random.default_rng(4), silenced=ONLY_FIRST)
    assert silent.counts[0] > 5 and silent.counts[1] == 0


def test_the_refractory_time_caps_the_rate() -> None:
    # A receiver driven as hard as possible cannot beat one spike per refractory time.
    net = network([(0, 1, 5000.0)], 2)
    trial = run_trial(net, ONLY_FIRST, np.array([3000.0]), 1000.0, np.random.default_rng(6))
    assert 300.0 < trial.rates[1] <= 1000.0 / 2.2 + 1.0
    # The stimulated neuron has no refractory time and goes faster.
    assert trial.rates[0] > 1000.0


def test_nothing_happens_without_a_stimulus_and_runs_repeat() -> None:
    net = network([(0, 1, 400.0), (1, 0, 400.0)], 2)
    quiet = run_trial(net, np.empty(0, dtype=np.int64), np.empty(0), 200.0, np.random.default_rng(0))
    assert quiet.counts.sum() == 0
    first = run_trial(net, ONLY_FIRST, np.array([50.0]), 200.0, np.random.default_rng(9), record=True)
    again = run_trial(net, ONLY_FIRST, np.array([50.0]), 200.0, np.random.default_rng(9), record=True)
    assert first.spikes == again.spikes


def test_the_fast_run_gives_exactly_the_spikes_of_the_plain_one() -> None:
    # Random networks with loops, inhibition, silenced neurons and several stimulated neurons.
    rng = np.random.default_rng(12)
    compared = total = 0
    for case in range(40):
        count = int(rng.integers(5, 40))
        mask = rng.random((count, count)) < 0.25
        np.fill_diagonal(mask, False)
        post, pre = np.nonzero(mask)
        sign = np.where(rng.random(count) < 0.3, -1.0, 1.0)
        synapses = rng.integers(20, 400, size=len(pre)).astype(np.float64) * sign[pre]
        net = build_spiking(count, pre.astype(np.int64), post.astype(np.int64), synapses)
        stimulated = rng.choice(count, size=int(rng.integers(1, 4)), replace=False).astype(np.int64)
        rates = rng.uniform(50.0, 400.0, size=len(stimulated))
        silenced = rng.choice(count, size=1).astype(np.int64) if case % 3 == 0 else None
        fast = run_trial(net, stimulated, rates, 150.0, np.random.default_rng(case), silenced=silenced, record=True)
        plain = run_trial_plain(net, stimulated, rates, 150.0, np.random.default_rng(case), silenced=silenced, record=True)
        assert sorted(fast.spikes) == sorted(plain.spikes)
        assert np.array_equal(fast.counts, plain.counts)
        compared += 1
        total += len(plain.spikes)
    assert compared == 40 and total > 10000


def test_the_fast_run_matches_the_plain_one_in_every_mode() -> None:
    """Small dense networks update every neuron almost at once; large sparse ones stay on touched neurons for long.

    Both are run with the published reset (the resting voltage, where frozen neurons need
    no special case) and with a reset above rest (where they do).
    """
    rng = np.random.default_rng(21)
    compared = total = spread = 0
    for case in range(24):
        sparse = case % 2 == 1
        count = 600 if sparse else int(rng.integers(8, 40))
        if sparse:
            # each neuron sends to three others not far ahead of it, so activity spreads slowly from the stimulated ones
            pre = np.repeat(np.arange(count), 3)
            post = (pre + rng.integers(1, 12, size=len(pre))) % count
        else:
            mask = rng.random((count, count)) < 0.3
            np.fill_diagonal(mask, False)
            post, pre = np.nonzero(mask)
        sign = np.where(rng.random(count) < 0.25, -1.0, 1.0)
        synapses = rng.integers(40, 300, size=len(pre)).astype(np.float64) * sign[pre]
        parameters = SpikingParameters() if case % 4 < 2 else SpikingParameters(reset=-49.5)
        net = build_spiking(count, pre.astype(np.int64), post.astype(np.int64), synapses, parameters)
        stimulated = rng.choice(count, size=int(rng.integers(1, 4)), replace=False).astype(np.int64)
        rates = rng.uniform(100.0, 400.0, size=len(stimulated))
        silenced = rng.choice(count, size=2).astype(np.int64) if case % 3 == 0 else None
        forced = [(int(rng.integers(0, 500)), int(rng.integers(0, count))) for _ in range(3)] if case % 5 == 0 else None
        fast = run_trial(net, stimulated, rates, 120.0, np.random.default_rng(case), silenced=silenced, record=True, forced=forced)
        plain = run_trial_plain(net, stimulated, rates, 120.0, np.random.default_rng(case), silenced=silenced, record=True, forced=forced)
        assert sorted(fast.spikes) == sorted(plain.spikes)
        assert np.array_equal(fast.counts, plain.counts)
        compared += 1
        total += len(plain.spikes)
        # in a sparse network the activity spread well beyond the stimulated neurons, a few neurons at a time
        spread += sparse and int((plain.counts > 0).sum()) > 20
    assert compared == 24 and total > 5000 and spread >= 6


def test_the_fast_run_matches_the_plain_one_when_updated_in_many_small_pieces(monkeypatch: pytest.MonkeyPatch) -> None:
    # The whole-brain update works through the neurons a chunk at a time; here a chunk is 7 neurons, with a ragged last one.
    monkeypatch.setattr("tln.spiking.CHUNK", 7)
    rng = np.random.default_rng(33)
    total = 0
    for case in range(10):
        count = int(rng.integers(30, 90))
        mask = rng.random((count, count)) < 0.15
        np.fill_diagonal(mask, False)
        post, pre = np.nonzero(mask)
        sign = np.where(rng.random(count) < 0.25, -1.0, 1.0)
        synapses = rng.integers(40, 300, size=len(pre)).astype(np.float64) * sign[pre]
        net = build_spiking(count, pre.astype(np.int64), post.astype(np.int64), synapses)
        stimulated = rng.choice(count, size=3, replace=False).astype(np.int64)
        rates = rng.uniform(100.0, 400.0, size=3)
        forced = [(int(rng.integers(0, 800)), int(rng.integers(0, count))) for _ in range(4)]
        fast = run_trial(net, stimulated, rates, 100.0, np.random.default_rng(case), record=True, forced=forced)
        plain = run_trial_plain(net, stimulated, rates, 100.0, np.random.default_rng(case), record=True, forced=forced)
        assert sorted(fast.spikes) == sorted(plain.spikes)
        assert np.array_equal(fast.counts, plain.counts)
        total += len(plain.spikes)
    assert total > 5000


def test_bad_input_is_rejected() -> None:
    one = np.array([0], dtype=np.int64)
    with pytest.raises(ValueError, match="same length"):
        build_spiking(2, one, np.array([0, 1], dtype=np.int64), np.array([1.0]))
    with pytest.raises(ValueError, match="outside"):
        build_spiking(2, one, np.array([7], dtype=np.int64), np.array([1.0]))
    with pytest.raises(ValueError, match="One rate"):
        run_trial(network([], 1), one, np.empty(0), 10.0, np.random.default_rng(0))

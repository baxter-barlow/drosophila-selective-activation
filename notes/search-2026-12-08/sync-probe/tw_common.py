"""The least burst that sets the switch: what the steps share.

One sensory neuron (the only one of its channel) fires k spikes at a regular interval, starting at 0.5 s, with nothing
else; the brain is watched for 3 s. The switch is ON at the end when each neuron of the pair CB0216 has 100 spikes or
more in the last second.

THE CLOSED FORM, from the synapse counts alone: each neuron of the pair taken out of the brain with only its own
synapses from that one sensory neuron (tp_common.isolated: the potential is the published neuron's response summed
over the spikes). It says SET when either neuron of the pair reaches threshold. Relays are not in it.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tp_common import WEIGHT, isolated  # noqa: E402
from tv_common import BASE, CHANNELS, NAMES, network  # noqa: E402,F401

OUT = BASE / "sync-probe" / "test8"
PAIR = (112055, 120544)                      # CB0216 of the right and of the left side
CHANNELS_USED = ("CB4149", "labial_nerve_sensory_descending")   # the two channels of one sensory neuron that wrote in the switch test
INTERVALS = (100, 67, 50, 40, 33, 25, 17, 10)                   # steps of 0.1 ms between spikes: 100 to 1000 a second
COUNTS = (3, 5, 8, 12, 20, 30, 50, 100)
START, STEPS = 5000, 30000


def sensory(name):
    members = CHANNELS[NAMES.index(name)]
    assert len(members) == 1
    return int(members[0])


def direct_synapses(net, name):
    """Signed synapse counts from the channel's one sensory neuron onto the two neurons of the pair."""
    n = sensory(name)
    t, w = net.targets[net.starts[n]:net.starts[n + 1]], net.synapses[net.starts[n]:net.starts[n + 1]]
    return np.array([float(w[t == p].sum()) for p in PAIR])


def closed_form(synapses, interval, count):
    """Does either neuron of the pair reach threshold by its direct synapses alone? (first-spike step of each, -1 for none)"""
    arrivals = {START + j * interval: WEIGHT * synapses for j in range(count)}
    counts, first = isolated(arrivals, START + count * interval + 800)
    return bool((counts > 0).any()), first

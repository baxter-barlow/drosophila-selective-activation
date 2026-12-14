"""Two quicker ways to make the runs of `tln.spiking.run_trial`, neither of which changes a single number.

`run_trial` stays the project's simulator and the reference. The two functions here do, for every neuron, the same
arithmetic in the same order, and use the random stream in the same order, so every spike falls on the same step.
The tests hold both to `run_trial` spike for spike, and `notes/simulator-speed-2026-12-09` holds them to stored
whole-brain runs.

- `run_trial_packed` is plain NumPy. It keeps the neurons touched so far side by side and updates them in place, and
  it draws the random numbers of many steps in one call (NumPy fills such a block in the order of the single calls).
- `run_trial_compiled` runs the loop of `_kernel.c`, built on first use with the system's C compiler **without fused
  multiply-add and without fast-math**. A fused multiply-add rounds once where the plain loop rounds twice, which
  changes the last bits of a potential; the build forbids it, and every newly built library is tried against
  `run_trial` on small networks before it is used.
- `run_trial_quick` takes the compiled loop if it can be built, the packed one otherwise, and `run_trial` itself for
  the cases the two do not cover (a reset voltage other than the resting voltage, a delay of no step, a neuron
  named twice among the stimulated).

What they do not cover: synapses that tire, and a delay of its own for every connection. Those variants of the model
live with the tests that use them.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import numpy.typing as npt

from tln.spiking import FloatArray, IntArray, SpikingNetwork, Trial, build_spiking, run_trial

SOURCE = Path(__file__).with_name("_kernel.c")
FLAGS = ["-O3", "-ffp-contract=off", "-fno-fast-math", "-shared", "-fPIC"]
"""The two in the middle are what keeps every bit: no fused multiply-add, no reordering."""

DRAWN_AT_ONCE = 2_000_000
"""Random numbers drawn in one call, at most."""

CHUNK = 4096
"""Neurons updated together by the packed run: small enough that their state stays in a processor's own cache."""

FIRST_BUFFER = 2_000_000
"""Spikes the compiled loop can hand back at first; if a run has more, it is made again with four times the room."""

Int32Array = npt.NDArray[np.int32]


class CompiledUnavailable(RuntimeError):
    """No C compiler was found, or the library it built does not give the spikes of `run_trial`."""


def covers(network: SpikingNetwork, stimulated: IntArray) -> bool:
    """Whether the two quicker runs are written for this case."""
    p = network.parameters
    delay = int(round(p.delay / p.step))
    return bool(p.reset == p.rest and p.rest < p.threshold and delay >= 1 and len(np.unique(stimulated)) == len(stimulated))


def _constants(network: SpikingNetwork, duration: float) -> tuple[int, int, int, float, float, float, float]:
    """Steps, delay, frozen steps, keep, fade, carry, kick: computed as `run_trial` computes them."""
    p = network.parameters
    steps = int(round(duration / p.step))
    delay = int(round(p.delay / p.step))
    frozen_for = int(round(p.refractory / p.step)) - 1
    keep = float(np.exp(-p.step / p.membrane))
    fade = float(np.exp(-p.step / p.synapse))
    carry = (fade - keep) / (1.0 - p.membrane / p.synapse)
    kick = p.weight * p.kick_factor
    return steps, delay, frozen_for, keep, fade, carry, kick


def _refuse(network: SpikingNetwork, stimulated: IntArray, rates: FloatArray) -> None:
    if len(stimulated) != len(rates):
        raise ValueError("One rate is needed for each stimulated neuron.")
    if not covers(network, stimulated):
        raise ValueError("Written for a reset at the resting voltage, a delay of at least one step, and no neuron stimulated twice.")


def _block(steps: int, stimulated: IntArray) -> int:
    return max(1, min(4096, DRAWN_AT_ONCE // max(1, len(stimulated)), max(1, steps)))


def run_trial_packed(
    network: SpikingNetwork,
    stimulated: IntArray,
    rates: FloatArray,
    duration: float,
    rng: np.random.Generator,
    silenced: IntArray | None = None,
    record: bool = False,
    forced: list[tuple[int, int]] | None = None,
) -> Trial:
    """One run from rest in plain NumPy: exactly the spikes of `run_trial`, for the cases `covers` allows."""
    _refuse(network, stimulated, rates)
    p = network.parameters
    steps, delay, frozen_for, keep, fade, carry, kick = _constants(network, duration)
    chance = rates * (p.step / 1000.0)
    rest, threshold = p.rest, p.threshold
    count = network.count
    starts, targets = network.starts, network.targets
    sizes = network.synapses * p.weight

    slot = np.full(count, -1, dtype=np.int64)  # where a neuron sits in the packed arrays
    ids = np.empty(count, dtype=np.int64)  # the neuron in each packed place
    v = np.full(count, rest)
    g = np.zeros(count)
    above = np.zeros(count, dtype=np.bool_)
    spare = np.empty(CHUNK)
    wake = np.zeros(count, dtype=np.int64)
    arrived = np.zeros(count)
    never_frozen = np.zeros(count, dtype=np.bool_)
    never_frozen[stimulated] = True
    sends = np.ones(count, dtype=np.bool_)
    if silenced is not None:
        sends[silenced] = False
    counts = np.zeros(count, dtype=np.int64)
    waiting: list[IntArray | None] = [None] * delay
    spikes: list[tuple[int, int]] = []
    held = 0

    def join(neurons: IntArray) -> None:
        nonlocal held
        fresh = np.unique(neurons[slot[neurons] < 0])
        if len(fresh):
            slot[fresh] = np.arange(held, held + len(fresh))
            ids[held : held + len(fresh)] = fresh
            held += len(fresh)

    join(np.asarray(stimulated, dtype=np.int64))
    forced_lists: dict[int, list[int]] = {}
    for at, neuron in forced or []:
        forced_lists.setdefault(int(at), []).append(int(neuron))
        never_frozen[neuron] = True
    forced_at = {at: np.array(who, dtype=np.int64) for at, who in forced_lists.items()}
    for who in forced_at.values():
        join(who)

    n_stim = len(stimulated)
    stim_slots = slot[stimulated]
    block, block_end = _block(steps, stimulated), 0
    kicks_of: dict[int, IntArray] = {}
    for step in range(steps):
        # the sensory spikes of the coming steps, drawn in the order in which run_trial draws them
        if n_stim and step == block_end:
            length = min(block, steps - step)
            hit_step, hit_neuron = np.nonzero(rng.random((length, n_stim)) < chance)
            kicks_of = {}
            if len(hit_step):
                cuts = np.flatnonzero(np.diff(hit_step)) + 1
                for a, b in zip(np.concatenate([[0], cuts]), np.concatenate([cuts, [len(hit_step)]])):
                    kicks_of[step + int(hit_step[a])] = hit_neuron[a:b]
            block_end = step + length
        # 1. the update, in place: rest + (v - rest) * keep + g * carry, then g * fade
        for a in range(0, held, CHUNK):
            b = min(a + CHUNK, held)
            v_part, g_part, spare_part = v[a:b], g[a:b], spare[: b - a]
            np.subtract(v_part, rest, out=v_part)
            np.multiply(v_part, keep, out=v_part)
            np.add(v_part, rest, out=v_part)
            np.multiply(g_part, carry, out=spare_part)
            np.add(v_part, spare_part, out=v_part)
            np.multiply(g_part, fade, out=g_part)
        # this step's kicks
        mine = kicks_of.get(step)
        if mine is not None:
            v[stim_slots[mine]] += kick
        if step in forced_at:
            v[slot[forced_at[step]]] += kick
        # 2. who is above threshold, in the order of the neurons' numbers
        np.greater(v[:held], threshold, out=above[:held])
        fired: IntArray | None = np.sort(ids[np.flatnonzero(above[:held])]) if above[:held].any() else None
        # 3. what was sent `delay` steps ago arrives; a frozen receiver does not take it
        arriving = waiting[step % delay]
        if arriving is not None:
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
                    # Add up what arrives at each receiver, in order, then add the sum to g: the sums of run_trial.
                    np.add.at(arrived, receivers, sizes[entries][taken])
                    join(receivers)
                    g[slot[receivers]] += arrived[receivers]
                    arrived[receivers] = 0.0
        waiting[step % delay] = fired
        # 4. reset the neurons that fired
        if fired is not None:
            where = slot[fired]
            v[where] = p.reset
            g[where] = 0.0
            wake[fired] = np.where(never_frozen[fired], 0, step + frozen_for + 1)
            counts[fired] += 1
            if record:
                spikes.extend((step, int(neuron)) for neuron in fired)
    return Trial(counts, duration, spikes)


_LIBRARY: ctypes.CDLL | None = None
_WHY_NOT: str | None = None


def _compiler() -> str | None:
    named = os.environ.get("CC")
    if named:
        return named
    for name in ("cc", "gcc", "clang"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _folder() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "tln-kernel"
    try:
        base.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=base):
            pass
        return base
    except OSError:
        return Path(tempfile.mkdtemp(prefix="tln-kernel-"))


def _load(path: Path) -> ctypes.CDLL:
    library = ctypes.CDLL(str(path))
    i64, i32, f64, u8 = (ctypes.POINTER(kind) for kind in (ctypes.c_int64, ctypes.c_int32, ctypes.c_double, ctypes.c_uint8))
    library.tln_run.restype = ctypes.c_int64
    whole, real = ctypes.c_int64, ctypes.c_double
    library.tln_run.argtypes = [
        whole, i64, i64, f64, whole, whole, whole,
        real, real, real, real, real, real,
        whole, i32, i32, whole, i32, i32, u8, u8, i64, whole, whole, i32, i32,
    ]  # fmt: skip
    return library


def _tried(library: ctypes.CDLL) -> bool:
    """Small networks with loops, inhibition, silenced neurons and kicks at chosen steps: the spikes of `run_trial`?"""
    rng = np.random.default_rng(20261209)
    for case in range(12):
        count = int(rng.integers(6, 40))
        mask = rng.random((count, count)) < 0.3
        np.fill_diagonal(mask, False)
        post, pre = np.nonzero(mask)
        sign = np.where(rng.random(count) < 0.3, -1.0, 1.0)
        synapses = rng.integers(20, 400, size=len(pre)).astype(np.float64) * sign[pre]
        net = build_spiking(count, pre.astype(np.int64), post.astype(np.int64), synapses)
        stimulated = rng.choice(count, size=int(rng.integers(0, 4)), replace=False).astype(np.int64)
        rates = rng.uniform(50.0, 400.0, size=len(stimulated))
        silenced = rng.choice(count, size=1).astype(np.int64) if case % 3 == 0 else None
        forced = [(int(rng.integers(0, 1500)), int(rng.integers(0, count))) for _ in range(int(rng.integers(0, 30)))]
        old = run_trial(net, stimulated, rates, 150.0, np.random.default_rng(case), silenced, True, forced)
        new = _run(library, net, stimulated, rates, 150.0, np.random.default_rng(case), silenced, True, forced)
        if old.spikes != new.spikes or not np.array_equal(old.counts, new.counts):
            return False
    return True


def library() -> ctypes.CDLL:
    """The compiled loop, built on first use and tried against `run_trial` before it is handed out."""
    global _LIBRARY, _WHY_NOT
    if _LIBRARY is not None:
        return _LIBRARY
    if _WHY_NOT is not None:
        raise CompiledUnavailable(_WHY_NOT)
    compiler = _compiler()
    if compiler is None:
        _WHY_NOT = "no C compiler found (looked at $CC, cc, gcc, clang)"
        raise CompiledUnavailable(_WHY_NOT)
    source = SOURCE.read_bytes()
    try:
        version = subprocess.run([compiler, "--version"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        version = ""
    key = hashlib.sha256(source + " ".join(FLAGS).encode() + platform.machine().encode() + version.encode()).hexdigest()[:20]
    folder = _folder()
    built, passed = folder / f"kernel-{key}.so", folder / f"kernel-{key}.tried"
    if not built.exists():
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".so", delete=False) as handle:
            scratch = Path(handle.name)
        try:
            done = subprocess.run([compiler, *FLAGS, str(SOURCE), "-o", str(scratch)], capture_output=True, text=True, timeout=600)
        except (OSError, subprocess.SubprocessError) as error:
            scratch.unlink(missing_ok=True)
            _WHY_NOT = f"the C compiler could not be run: {error}"
            raise CompiledUnavailable(_WHY_NOT) from error
        if done.returncode != 0:
            scratch.unlink(missing_ok=True)
            _WHY_NOT = f"the C compiler failed: {done.stderr.strip()[:500]}"
            raise CompiledUnavailable(_WHY_NOT)
        os.replace(scratch, built)
    candidate = _load(built)
    if not passed.exists():
        if not _tried(candidate):
            _WHY_NOT = f"the library built by {compiler} does not give the spikes of run_trial; it is not used"
            raise CompiledUnavailable(_WHY_NOT)
        passed.write_text("held against run_trial on small networks\n")
    _LIBRARY = candidate
    return candidate


def _run(
    lib: ctypes.CDLL,
    network: SpikingNetwork,
    stimulated: IntArray,
    rates: FloatArray,
    duration: float,
    rng: np.random.Generator,
    silenced: IntArray | None,
    record: bool,
    forced: list[tuple[int, int]] | None,
) -> Trial:
    p = network.parameters
    steps, delay, frozen_for, keep, fade, carry, kick = _constants(network, duration)
    chance = rates * (p.step / 1000.0)
    count = network.count
    sizes = np.ascontiguousarray(network.synapses * p.weight, dtype=np.float64)
    starts = np.ascontiguousarray(network.starts, dtype=np.int64)
    targets = np.ascontiguousarray(network.targets, dtype=np.int64)
    # The random kicks, drawn in blocks in the order in which run_trial draws them step by step.
    parts_step: list[Int32Array] = []
    parts_neuron: list[Int32Array] = []
    if len(stimulated):
        block = _block(steps, stimulated)
        for start in range(0, steps, block):
            hit_step, hit_neuron = np.nonzero(rng.random((min(block, steps - start), len(stimulated))) < chance)
            parts_step.append((hit_step + start).astype(np.int32))
            parts_neuron.append(stimulated[hit_neuron].astype(np.int32))
    random_step = np.ascontiguousarray(np.concatenate(parts_step) if parts_step else np.empty(0, dtype=np.int32), dtype=np.int32)
    random_neuron = np.ascontiguousarray(np.concatenate(parts_neuron) if parts_neuron else np.empty(0, dtype=np.int32), dtype=np.int32)
    never_frozen = np.zeros(count, dtype=np.uint8)
    never_frozen[stimulated] = 1
    for _, neuron in forced or []:
        never_frozen[neuron] = 1
    pairs = sorted({(int(at), int(neuron)) for at, neuron in forced or [] if 0 <= int(at) < steps})  # once for a neuron in a step
    forced_step = np.ascontiguousarray([at for at, _ in pairs], dtype=np.int32)
    forced_neuron = np.ascontiguousarray([neuron for _, neuron in pairs], dtype=np.int32)
    sends = np.ones(count, dtype=np.uint8)
    if silenced is not None:
        sends[silenced] = 0
    counts = np.zeros(count, dtype=np.int64)
    i64, i32, f64, u8 = (ctypes.POINTER(kind) for kind in (ctypes.c_int64, ctypes.c_int32, ctypes.c_double, ctypes.c_uint8))
    capacity = FIRST_BUFFER if record else 1
    while True:
        spike_step = np.empty(capacity, dtype=np.int32)
        spike_neuron = np.empty(capacity, dtype=np.int32)
        made = int(
            lib.tln_run(
                count, starts.ctypes.data_as(i64), targets.ctypes.data_as(i64), sizes.ctypes.data_as(f64), steps, delay, frozen_for,
                p.rest, p.threshold, keep, fade, carry, kick,
                len(random_step), random_step.ctypes.data_as(i32), random_neuron.ctypes.data_as(i32),
                len(forced_step), forced_step.ctypes.data_as(i32), forced_neuron.ctypes.data_as(i32),
                never_frozen.ctypes.data_as(u8), sends.ctypes.data_as(u8), counts.ctypes.data_as(i64),
                int(record), capacity, spike_step.ctypes.data_as(i32), spike_neuron.ctypes.data_as(i32),
            )
        )  # fmt: skip
        if made == -1:  # more spikes than the buffer holds: the kicks are kept, so the same run is made again
            capacity *= 4
            continue
        if made < 0:
            raise MemoryError("the compiled loop could not get its memory")
        break
    spikes = list(zip(spike_step[:made].tolist(), spike_neuron[:made].tolist())) if record else []
    return Trial(counts, duration, spikes)



def run_trial_compiled(
    network: SpikingNetwork,
    stimulated: IntArray,
    rates: FloatArray,
    duration: float,
    rng: np.random.Generator,
    silenced: IntArray | None = None,
    record: bool = False,
    forced: list[tuple[int, int]] | None = None,
) -> Trial:
    """One run from rest by the compiled loop: exactly the spikes of `run_trial`, for the cases `covers` allows.

    Raises `CompiledUnavailable` where no library can be built.
    """
    _refuse(network, stimulated, rates)
    if network.count >= 2**31 or int(round(duration / network.parameters.step)) >= 2**31:
        raise ValueError("Too many neurons or steps for the compiled loop.")
    return _run(library(), network, stimulated, rates, duration, rng, silenced, record, forced)


def run_trial_quick(
    network: SpikingNetwork,
    stimulated: IntArray,
    rates: FloatArray,
    duration: float,
    rng: np.random.Generator,
    silenced: IntArray | None = None,
    record: bool = False,
    forced: list[tuple[int, int]] | None = None,
) -> Trial:
    """The spikes of `run_trial` by the quickest way at hand: compiled, else packed, else `run_trial` itself."""
    if len(stimulated) != len(rates):
        raise ValueError("One rate is needed for each stimulated neuron.")
    if not covers(network, stimulated):
        return run_trial(network, stimulated, rates, duration, rng, silenced, record, forced)
    try:
        lib = library()
    except CompiledUnavailable:
        return run_trial_packed(network, stimulated, rates, duration, rng, silenced, record, forced)
    return _run(lib, network, stimulated, rates, duration, rng, silenced, record, forced)

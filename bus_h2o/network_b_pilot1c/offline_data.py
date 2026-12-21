"""Paired causal observations and retrospective Pilot 1C training archives."""

from __future__ import annotations

import hashlib
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from .accounting import AccountingSimulator, DIRECTIONS
from .features import Encoder, LOCAL
from .opponents import make_policy
from .protocol import CONTROL_STOPS, OFFLINE, analytic_own, make_tape, menu, own_skip6


ARTIFACTS = Path(__file__).with_name("diagnostics") / "artifacts"
FIELDS = ("local", "vehicles", "valid", "phi", "clock", "menu", "ref")


@dataclass
class Trajectory:
    """Rows align to decisions, with undiscounted initial costs kept separate."""

    day: int
    direction: str
    start: float
    initial: np.ndarray
    observations: list
    actions: np.ndarray
    probs: np.ndarray
    costs: np.ndarray
    dt: np.ndarray
    n_core: int

    @property
    def total(self):
        return self.initial + self.costs.sum(axis=0)


def behavior_probs(obs, feasible):
    """Restricted mixture with probability mass combined at duplicate commands."""
    own = dict(obs, can_use_cross_line=False, g_minus=None, g_plus=None, competing_eta=None)
    p = np.full(len(feasible), 0.2 / len(feasible))
    p[feasible.index(own_skip6(own))] += 0.4
    p[feasible.index(0)] += 0.2
    p[feasible.index(analytic_own(own))] += 0.2
    return p


def collect(manifest, policy=None, *, factory=None):
    """Run one physical episode, encoding L0 and L1 at each control event.

    The callable receives (observation, encoded_pair, feasible_seconds) and
    returns (chosen_seconds, probability_vector). A factory can instead bind
    the callable to the fresh simulator's causal tracker.
    """
    if (policy is None) == (factory is None):
        raise ValueError("Specify exactly one policy or factory")
    sim = AccountingSimulator(manifest)
    if factory is not None:
        policy = factory(sim.tracker)
    encoder = Encoder(sim.tracker)
    records = {d: ([], [], []) for d in DIRECTIONS}
    while True:
        obs = sim.next_decision()
        if obs is None:
            break
        if obs["stop_index"] not in CONTROL_STOPS:
            sim.apply_hold(0)
            continue
        pair = (encoder(obs, live=False), encoder(obs, live=True))
        feasible = menu(obs)
        hold, distribution = policy(obs, pair, feasible)
        chosen = feasible.index(hold)
        probs = np.zeros(7)
        if len(distribution) not in (len(feasible), 7):
            raise ValueError("Incompatible probability vector")
        probs[:len(distribution)] = distribution
        if (not abs(probs.sum() - 1) < 1e-6 or probs.min() < 0 or
                probs[chosen] <= 0 or probs[len(feasible):].any()):
            raise ValueError("Invalid probability or action outside behavior support")
        observations, indices, propensities = records[obs["line"][-2:]]
        observations.append(pair)
        indices.append(chosen)
        propensities.append(probs)
        sim.apply_hold(hold)
    trajectories = []
    for direction, labels in sim.intervals().items():
        observations, indices, propensities = records[direction]
        if len(indices) + 1 != len(labels.increments):
            raise AssertionError("Control logs and interval counts differ")
        trajectories.append(Trajectory(
            manifest.config.seed, direction, labels.boundaries[1], labels.increments[0],
            observations, np.asarray(indices, dtype=np.int64), np.asarray(propensities),
            labels.increments[1:], np.diff(labels.boundaries)[1:], labels.n_core,
        ))
    return trajectories


def save_archive(path, trajectories):
    """Persist lossless, non-pickle arrays, including masks and full propensities."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: np.asarray([getattr(t, k) for t in trajectories])
              for k in ("day", "direction", "start", "initial", "n_core")}
    arrays["offsets"] = np.cumsum([0] + [len(t.actions) for t in trajectories])
    for key in ("actions", "probs", "costs", "dt"):
        arrays[key] = np.concatenate([getattr(t, key) for t in trajectories])
    for name, values in zip(FIELDS, zip(*(obs for t in trajectories
                                         for pair in t.observations for obs in pair))):
        stacked = np.asarray(values)
        arrays[name] = stacked.reshape((-1, 2) + stacked.shape[1:])
    local = arrays["local"]
    if local.shape[1:] != (2, LOCAL) or not np.array_equal(local[:, 0], local[:, 1]):
        raise AssertionError("Both information masks must share the full published local state")
    np.savez_compressed(path, **arrays)
    idx = arrays["actions"]
    commands = arrays["menu"][np.arange(len(idx)), 0, idx]
    return dict(path=str(path.relative_to(ARTIFACTS.parent) if ARTIFACTS in path.parents else path),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), decisions=len(idx),
                days=len(set(arrays["day"])), unique_actions=np.unique(commands).tolist(),
                local_shape=list(local.shape), identical_local=True)


def load_archive(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    observations = [tuple(zip(*fields)) for fields in zip(*(arrays[k] for k in FIELDS))]
    trajectories = []
    for i, (lo, hi) in enumerate(zip(arrays["offsets"], arrays["offsets"][1:])):
        trajectories.append(Trajectory(
            int(arrays["day"][i]), str(arrays["direction"][i]), arrays["start"][i],
            arrays["initial"][i], observations[lo:hi], arrays["actions"][lo:hi],
            arrays["probs"][lo:hi], arrays["costs"][lo:hi], arrays["dt"][lo:hi],
            int(arrays["n_core"][i]),
        ))
    return trajectories


def _archive_day(job, *, teacher_arm="L_MPC_matched"):
    day, cell, seed, penalties = job
    if (day, cell) not in OFFLINE:
        raise ValueError("Archive jobs must use the assigned offline training tapes")
    tape = make_tape(day, cell)
    if penalties is None:
        rng = random.Random(f"restricted-behavior-{seed}-{day}")

        def behavior(obs, pair, feasible):
            probs = behavior_probs(obs, feasible)
            return rng.choices(feasible, weights=probs, k=1)[0], probs

        return collect(tape, behavior)

    def teacher(tracker):
        choose = make_policy(teacher_arm, tracker, penalties)

        def decide(obs, pair, feasible):
            hold = choose(obs)
            return hold, [float(a == hold) for a in feasible]

        return decide

    return collect(tape, factory=teacher)


def _teacher_stats(pairs, arm, penalties):
    """Pool directional passenger seconds within each day, then weight days equally."""
    daily = []
    for pair in pairs:
        # Recover exact integer passenger seconds on the one-second service clock.
        seconds = sum(round(float(t.total[0]) * t.n_core) for t in pair)
        daily.append(dict(day=pair[0].day, Y_core=seconds / sum(t.n_core for t in pair)))
    cost = mean(row["Y_core"] for row in daily)
    if "costs" in penalties:
        index = penalties["grid"].index(penalties["matched"])
        planned = penalties["costs"][arm.split("_")[0]][index]
        if abs(cost - planned) >= 1e-9:
            raise AssertionError(f"{arm} archive cost differs from the training price sweep")
    return dict(teacher_arm=arm, Y_core=cost, days_Y_core=daily)


def archives(penalty, seed=42, workers=8):
    """Collect behavior and both matched MPC teachers on the same 48 offline days."""
    penalties = penalty if isinstance(penalty, dict) else {"matched": penalty}
    stats = {}
    outputs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for label, filename, arm in (("offline", f"offline_{seed}.npz", None),
                                     ("teacher", "teacher.npz", "L_MPC_matched"),
                                     ("teacher_L0", "teacher_L0.npz", "L0_MPC_matched")):
            prices = penalties if arm else None
            jobs = [(day, cell, seed, prices) for day, cell in OFFLINE]
            start = perf_counter()
            pairs = list(pool.map(partial(_archive_day, teacher_arm=arm), jobs))
            trajectories = [t for pair in pairs for t in pair]
            elapsed = perf_counter() - start
            stats[label] = save_archive(ARTIFACTS / filename, trajectories)
            stats[label]["rollout_wall_s"] = elapsed
            if arm:
                stats[label].update(_teacher_stats(pairs, arm, penalties))
            outputs.append(trajectories)
    return outputs[0], outputs[1], stats

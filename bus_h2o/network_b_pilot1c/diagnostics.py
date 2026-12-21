"""Offline residual checks, frozen critic calibration and paired Panel A deviations."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import copy, deepcopy
from hashlib import sha256
from itertools import product
from random import Random
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from .accounting import AccountingSimulator
from .model import Actor, predict, tensor_batch
from .protocol import CONTROL_STOPS, FRESH_PANEL_A, HIGHLIGHTS, make_tape


BAND = 0.05
FORKS_PER_CELL = 16


def offline_residuals(model, archive_sha256):
    """Recompute the offline target at the selected final weights, without updates."""
    from .trainer import ARTIFACTS, _targets, _training_archive

    path = ARTIFACTS / "offline_42.npz"
    if sha256(path.read_bytes()).hexdigest() != archive_sha256:
        raise ValueError("Unexpected offline behavior archive for residual check")
    data = _training_archive(path)
    x = tensor_batch([pair[1] for t in data for pair in t.observations])
    reference = x[-1].numpy() == np.concatenate([t.actions for t in data])
    # The target builder updates the units buffer. Keep the deployed scale intact.
    frozen = deepcopy(model)
    target = _targets(frozen, x, data)[2][:, 0] * frozen.sd_A[0]
    residual = target.double().numpy()
    return dict(n=len(residual), n_reference=int(reference.sum()),
                mean=float(residual.mean()), sd=float(residual.std()),
                reference_mean=float(residual[reference].mean()),
                other_mean=float(residual[~reference].mean()),
                negative_fraction=float((residual < 0).mean()))


def _finish(sim, actor):
    while True:
        obs = sim.next_decision()
        if obs is None:
            return sim.intervals()
        sim.apply_hold(actor(obs))


def _suffix(sim, actor, snapshot, direction, hold):
    """Restore physical state and the causal through-load history at the fork."""
    branch = copy(sim)
    branch.restore_state(snapshot)
    continuation = Actor(branch.tracker, actor.model, live=True)
    continuation.encoder.counts = deepcopy(actor.encoder.counts)
    continuation.encoder.published = actor.encoder.published
    branch.apply_hold(hold)
    return float(_finish(branch, continuation)[direction].total[0])


def _audit_day(job, model, normalizer):
    day, cell = job
    for saved, expected in zip((model.mu, model.sd), normalizer):
        np.testing.assert_array_equal(saved.numpy(), np.asarray(expected, dtype=np.float32))
    tape = make_tape(day, cell)
    sim = AccountingSimulator(tape)
    actor = Actor(sim.tracker, model, live=True)
    costs = _finish(sim, actor)
    starts = []
    for direction, values in costs.items():
        predicted = float(actor.first[direction][0]) + values.increments[0, 0]
        starts.append(dict(day=day, cell=cell, direction=direction,
                           predicted=float(predicted), actual=float(values.total[0])))

    cfg = tape.config
    indices = [i for i, visit in enumerate(sim.log)
               if visit["stop_index"] in CONTROL_STOPS
               and cfg.warmup_seconds <= visit["decision_time"] < cfg.warmup_seconds + cfg.core_window_seconds]
    indices = {indices[i] for i in np.linspace(0, len(indices) - 1, FORKS_PER_CELL, dtype=int)}
    if len(indices) != FORKS_PER_CELL:
        raise AssertionError("Insufficient distinct decisions for prespecified forks")
    rng = Random(f"pilot1c-forks-{day}-{cell}")
    # Reproduce the on-policy prefix to each selected decision. Never let
    # either suffix advance the prefix simulator or its encoder history.
    replay = AccountingSimulator(tape)
    actor = Actor(replay.tracker, model, live=True)
    rows = []
    for i, visit in enumerate(sim.log):
        obs = replay.next_decision()
        command = actor(obs)
        if (visit["bus_id"], visit["decision_time"], visit["hold"]) != (
                obs["bus_id"], obs["time"], command):
            raise AssertionError("Frozen-policy replay drifted before a branch")
        if i in indices:
            direction = obs["line"][-2:]
            encoded = actor.encoder(obs, True)
            _, q = predict(model, encoded)
            actions, ref = encoded[-2:]
            alt = rng.choice([k for k, a in enumerate(actions) if a >= 0 and k != ref])
            a, r = int(actions[alt]), int(actions[ref])
            predicted = float(q[alt, 0] - q[ref, 0])
            snapshot = replay.clone_state()
            ya = _suffix(replay, actor, snapshot, direction, a)
            yr = _suffix(replay, actor, snapshot, direction, r)
            # All events lie on a one-second grid. Compare integer passenger
            # seconds first so exact +/-0.05 ties stay inside the closed band.
            n = costs[direction].n_core
            observed = (round(ya * n) - round(yr * n)) / n
            if command in (a, r):
                matched = ya if command == a else yr
                if abs(matched - costs[direction].total[0]) >= 1e-9:
                    raise AssertionError("Matched branch failed to reproduce frozen continuation")
            # Ties favor the reference, including zero-initialized residuals.
            regret = max(0.0, observed if predicted < 0 else -observed)
            rows.append(dict(day=day, cell=cell, direction=direction, time=obs["time"],
                             stop=obs["stop_index"], a=a, r=r, predicted=predicted,
                             actual=observed, y_a=ya, y_r=yr, regret=regret))
            if len(rows) == FORKS_PER_CELL:
                break
        replay.apply_hold(command)
    return starts, rows


def _summarize(starts, rows):
    beneficial = [row for row in rows if row["actual"] < -BAND]
    harmful = [row for row in rows if row["actual"] > BAND]
    informative = len(beneficial) + len(harmful)
    balanced = None
    if beneficial and harmful:
        balanced = (mean(row["predicted"] < 0 for row in beneficial)
                    + mean(row["predicted"] >= 0 for row in harmful)) / 2
    return dict(
        critic_mape=mean(abs(row["predicted"] - row["actual"]) / row["actual"] for row in starts),
        critic_bias=mean(row["predicted"] - row["actual"] for row in starts),
        critic_n=len(starts), critic_rows=starts,
        forks=len(rows), suffixes=2 * len(rows), band=BAND, informative=informative,
        coverage=informative / len(rows), beneficial=len(beneficial), harmful=len(harmful),
        balanced_accuracy=balanced, mean_regret=mean(row["regret"] for row in rows), fork_rows=rows,
    )


def _initialize(model, normalizer):
    global _model, _normalizer
    torch.set_num_threads(1)
    _model, _normalizer = model, normalizer


def _worker(job):
    return _audit_day(job, _model, _normalizer)


def audit(model, normalizer, workers=8):
    """Measure relative error and balanced accuracy as fractions, costs in s/pax."""
    started = perf_counter()
    frozen = deepcopy(model).cpu().eval()
    jobs = list(product(FRESH_PANEL_A, HIGHLIGHTS))
    if workers == 1:
        results = [_audit_day(job, frozen, normalizer) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), initializer=_initialize,
                                 initargs=(frozen, normalizer)) as pool:
            results = list(pool.map(_worker, jobs))
    starts = [row for critic, _ in results for row in critic]
    rows = [row for _, forks in results for row in forks]
    return dict(_summarize(starts, rows), wall_s=perf_counter() - started,
                episodes=len(jobs), prefix_replays=len(jobs))

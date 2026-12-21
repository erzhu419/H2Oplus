"""Schedule, deterministic clock and projected analytic controls."""

import hashlib
import json
from collections import Counter
from functools import lru_cache
from math import ceil

import numpy as np

from bus_h2o.network_b_pilot1c.offline_data import ARTIFACTS as PILOT_ARTIFACTS
from bus_h2o.network_b_pilot1c.opponents import make_policy as pilot_policy
from bus_h2o.network_b_pilot1c.protocol import CONTROL_STOPS, GRID, feeder_phase, project

from .protocol_p3 import ARTIFACTS, OFFLINE_P3


ARMS = ("zero", "own_skip6", "own_line_h_H", "schedule_adherence", "dispatch_stagger_static",
        "stop_phase_table", "phase_only_student", "analytic_optimal_hold", "corridor_merge_pacing")
PHASE_BINS = 24
WEIGHTS = ARTIFACTS / "phase_only_student.npz"


def _clock_grid(seconds):
    # This common subset of every menu cannot leak live gaps via the own action.
    return min(GRID, key=lambda action: abs(action - ceil(seconds)))


def _student_inputs(rows):
    phase = rows[..., 5:6] * (2 * np.pi)
    return np.concatenate([rows, np.sin(phase), np.cos(phase)], axis=-1)


def _clock_row(obs, rates, cfg):
    i, h = obs["stop_index"], obs["headway_s"]
    downstream = sum(rates[i - 2:])
    return np.asarray([*(i == j for j in CONTROL_STOPS), h / 600, feeder_phase(obs) / h,
                       sum(rates) * h / (2 * cfg.bus_capacity),
                       downstream * (1 - cfg.flexible_share) / 2 * h / cfg.bus_capacity,
                       downstream * cfg.flexible_share * h / cfg.bus_capacity], dtype=np.float32)


def tune(workers=1):
    """Distill the offline live teacher with three levels of clock resolution."""
    from sklearn.neural_network import MLPRegressor

    path = PILOT_ARTIFACTS / "teacher.npz"
    teacher_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    provenance = json.loads((PILOT_ARTIFACTS / "training.json").read_text())
    if provenance["archives"]["teacher"]["sha256"] != teacher_hash:
        raise ValueError("teacher digest differs from the Pilot archive")
    with np.load(path, allow_pickle=False) as data:
        if Counter(data["day"]) != Counter({day: 2 for day, _ in OFFLINE_P3}):
            raise ValueError("clock teacher must contain only the 48 OFFLINE days")
        idx = data["actions"]
        hold = data["menu"][np.arange(len(idx)), 1, idx]
        # Extract stop, H, feeder phase and the three published rate terms only.
        local = data["local"][:, 1]
        rows = np.column_stack((local[:, 4:10], local[:, 16:19]))
    if not np.all((hold >= 0) & (hold <= 60)):
        raise ValueError("invalid teacher commands")
    headway = np.rint(rows[:, 4] * 600).astype(int)
    stop = rows[:, :4].argmax(axis=1) + 2
    phase_seconds = np.rint(rows[:, 5] * headway).astype(int) - 1
    phase = phase_seconds * PHASE_BINS // headway
    table = {}
    static = {}
    for h in sorted(set(headway)):
        for i in CONTROL_STOPS:
            key = f"{i}/{h}"
            mask = (stop == i) & (headway == h)
            static[key] = _clock_grid(hold[mask].mean())
            table[key] = []
            for b in range(PHASE_BINS):
                sample = hold[mask & (phase == b)]
                table[key].append(_clock_grid(sample.mean()) if len(sample) else static[key])

    model = MLPRegressor(hidden_layer_sizes=(48, 48), activation="relu", solver="adam",
                         batch_size=256, max_iter=120, random_state=42, learning_rate_init=0.002,
                         tol=1e-5, n_iter_no_change=12)
    inputs = _student_inputs(rows)
    model.fit(inputs, hold / 60)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    np.savez(WEIGHTS, *[x for pair in zip(model.coefs_, model.intercepts_) for x in pair])
    student = dict(sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(), epochs=model.n_iter_,
                   rmse_s=float(np.sqrt(np.mean((60 * model.predict(inputs) - hold)**2))))
    return dict(days=[day for day, _ in OFFLINE_P3], teacher_sha256=teacher_hash, rows=len(hold),
                dispatch_stagger_static=static, phase_bins=PHASE_BINS, stop_phase_table=table,
                phase_only_student=student)


@lru_cache(maxsize=1)
def _weights(digest):
    if hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() != digest:
        raise ValueError("phase-only student weights differ from the fitted model")
    with np.load(WEIGHTS, allow_pickle=False) as archive:
        return tuple(archive[f"arr_{j}"] for j in range(6))


def make_policy(arm, tracker, fit=None, donor=None):
    if arm not in ARMS:
        raise ValueError(f"unknown D0 arm {arm}")
    if arm in ("zero", "own_skip6", "own_line_h_H", "analytic_optimal_hold", "corridor_merge_pacing"):
        return pilot_policy(arm, tracker, {})
    if arm == "schedule_adherence":
        published = {bus: times.copy() for bus, times in tracker.eta.items()}

        def schedule(obs):
            if obs["stop_index"] not in CONTROL_STOPS:
                return 0
            due = published[obs["bus_id"]][obs["stop_index"]]
            return project(obs, due - obs["time"])

        return schedule

    if arm == "phase_only_student":
        w0, b0, w1, b1, w2, b2 = _weights(fit[arm]["sha256"])
        rates, cfg = tracker.local_rates, tracker.config

        def student(obs):
            if obs["stop_index"] not in CONTROL_STOPS:
                return 0
            x = _student_inputs(_clock_row(obs, rates, cfg))
            hidden = np.maximum(0, x @ w0 + b0)
            hidden = np.maximum(0, hidden @ w1 + b1)
            return _clock_grid(60 * (hidden @ w2 + b2).item())

        return student

    table = fit[arm]

    def lookup(obs):
        i = obs["stop_index"]
        if i not in CONTROL_STOPS:
            return 0
        h = int(obs["headway_s"])
        values = table[f"{i}/{h}"]
        if arm == "dispatch_stagger_static":
            return values
        b = int((feeder_phase(obs) - 1) * PHASE_BINS // h)
        return values[b]

    return lookup

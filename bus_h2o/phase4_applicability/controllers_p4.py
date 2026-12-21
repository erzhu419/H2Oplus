"""Frozen and occupancy-aware MPC pairs and the shared mask-dropout diagnostic."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cached_property
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from bus_h2o.network_b.manifest import NetworkBManifest
from bus_h2o.network_b_pilot1c.checks import verify_training
from bus_h2o.network_b_pilot1c.features import Encoder
from bus_h2o.network_b_pilot1c.model import Actor, ResidualQ
from bus_h2o.network_b_pilot1c.opponents import paths
from bus_h2o.network_b_pilot1c.protocol import CONTROL_STOPS, OFFLINE, menu
from bus_h2o.network_b_pilot1c.trainer import _load, _student_logits
from bus_h2o.phase3_comparators.d1_mpc import corridor_s5fix, make_policy
from bus_h2o.route_a_control_screen.run_network_b_screen import sequence_costs
from .fast import FastSimulator
from .protocol_p4 import ARTIFACTS, LAYOUTS, SEEDS, TRAINING, VAL_ALLOCATION, VAL_SHA256, make_tape_p4

FROZEN = ("L0_MPC_p4", "L_MPC_p4", "BC_MPC_student_L1")
CAP = ("L0_MPC_cap", "L_MPC_cap")
DROP = "BC_drop_insupport"
STEPS = (1500, 3000)


def frozen_student(seed=42):
    binding = verify_training(TRAINING)
    if tuple(t["seed"] for t in binding["training"]) != SEEDS or seed not in SEEDS:
        raise ValueError("invalid Pilot training seeds")
    record = next(row for row in binding["training"] if row["seed"] == seed)
    return _load(record["checkpoints"]["BC_MPC_student"])


def berth_cost(intervals, capacity, start, releases):
    """Additional bus-seconds in a first-free-berth queue for each path.

    Each non-focal interval retains its predicted dwell. A focal bus already
    in service occupies one space through its proposed release. Return total
    delay, including delays to the focal bus at downstream stops.
    """
    free = np.full((capacity, len(releases)), -np.inf)
    delay = np.zeros(len(releases))
    for arrival, end in sorted([*intervals, (start, None)], key=lambda pair: pair[0]):
        waiting = np.maximum(0., free[0] - arrival)
        delay += waiting
        free[0] = (releases if end is None else end) + waiting
        free.sort(axis=0)
    return delay


def capacity_policy(tracker, live):
    """Use a timetable rival for L0 and causal service forecasts for L."""
    if live and not tracker.cross:
        raise ValueError("live MPC requires rival telemetry")
    published = {b: d.copy() for b, d in tracker.eta.items()}
    counts = {line: [] for line in tracker.by_line}
    cfg = tracker.config

    def choose(obs):
        i, line, bus = obs["stop_index"], obs["line"], obs["bus_id"]
        if i not in CONTROL_STOPS:
            return 0
        if not live:
            obs = dict(obs, can_use_cross_line=False, competing_eta=None, g_minus=None, g_plus=None)
        if obs["premerge"]:
            counts[line].append(obs["onboard"])
        history, prior = counts[line], cfg.through_load
        scale = (prior + sum(history[1:])) / (prior * len(history)) if history and prior else 1.
        stages = corridor_s5fix(obs, tracker, published[bus], scale)
        options = paths(menu(obs), len(stages), False)
        cost = sequence_costs(stages, options, obs["onboard"], obs["capacity"], False, 4).mean(axis=1)
        shifts = options.cumsum(axis=1)
        now = obs["time"]
        for j in range(i, 6):
            if j < 3:
                continue
            base = now + published[bus][j] - published[bus][i]
            dwell = tracker.dwell[j]
            intervals = []
            for route, vehicles in tracker.by_line.items():
                if route[1:] != line[1:] or cfg.independent_lanes and route != line:
                    continue
                source = tracker.eta if route == line or live else published
                for vehicle in vehicles:
                    end = source[vehicle].get(j)
                    if vehicle == bus or end is None or end < now or end - dwell > base + 300:
                        continue
                    intervals.append((end - dwell, end))
            if intervals:
                delay = berth_cost(intervals, cfg.berths_per_lane, base - dwell,
                                   base + shifts[:, j-i] + int(getattr(cfg, "parking", False)))
                cost += max(1, obs["onboard"]) * delay
        return int(options[cost.argmin(), 0])
    return choose


def bind(arm, tracker, model=None, live=True):
    tracker = getattr(tracker, "policy_view", tracker)
    if arm in FROZEN[:2]:
        actor = make_policy(arm, tracker)
    elif arm in CAP:
        actor = capacity_policy(tracker, arm == CAP[1])
    elif arm in (FROZEN[2], DROP) and model is not None:
        actor = Actor(tracker, model, live if arm == DROP else True)
    else:
        raise ValueError("missing model or unknown controller")
    return lambda obs: 0 if obs["bus_id"].startswith("recovery_") else actor(obs)


class _TrainingTape(NetworkBManifest):
    """Cache only the immutable manifest digest for repeated validation."""
    @cached_property
    def sha256(self):
        return super().sha256


def _layout(job, allocation):
    pair, (f, b) = job
    if pair not in allocation or (f, b) not in LAYOUTS:
        raise ValueError("unassigned student episode")
    m = make_tape_p4(*pair, layout="panel4b", flexible_share=f, berth_capacity=b)
    return _TrainingTape(m.config, m.trips, m.passengers)


def _teach(job):
    tape = _layout(job, OFFLINE)
    sim = FastSimulator(tape, forecast_mode="link_one")
    teacher = bind("L_MPC_p4", sim.tracker)
    encode = Encoder(sim.tracker)
    rows, labels = [], []

    def record(obs):
        hold = teacher(obs)
        if obs["stop_index"] in CONTROL_STOPS:
            rows.extend((encode(obs, False), encode(obs, True)))
            labels.append(rows[-1][-2].tolist().index(hold))
        return hold

    sim.run(record, ledger=False)
    return [np.stack(field).reshape((-1, 2) + field[0].shape) for field in zip(*rows)] + [np.asarray(labels)]


def _save(model, seed, step, directory):
    path = directory / f"{DROP}_{seed}_{step}.pt"
    torch.save(model.state_dict(), path)
    return dict(file=path.name, sha256=sha256(path.read_bytes()).hexdigest())


def load_dropout(checkpoint):
    path = ARTIFACTS / checkpoint["file"]
    if sha256(path.read_bytes()).hexdigest() != checkpoint["sha256"]:
        raise ValueError("dropout checkpoint digest mismatch")
    model = ResidualQ()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval()


def _fit(seed, data, directory=ARTIFACTS):
    started = perf_counter()
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = ResidualQ()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS[-1], eta_min=.0001)
    curve = []
    for step in range(1, STEPS[-1] + 1):
        idx = torch.randint(len(data[-1]), (256,))
        mask = torch.randint(2, (256,))
        logits = _student_logits(model, [x[idx, mask] for x in data[:-1]])
        loss = F.cross_entropy(logits, data[-1][idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        decay.step()
        if step in STEPS:
            curve.append(dict(step=step, checkpoint=_save(model, seed, step, directory), batch_ce=loss.item()))
    return dict(seed=seed, train_s=perf_counter()-started, curve=curve)


def _prepare(fits):
    global _candidates
    torch.set_num_threads(1)
    _candidates = [load_dropout(c["checkpoint"]) for fit in fits for c in fit["curve"]]


@torch.inference_mode()
def _validate(job):
    tape = _layout(job, VAL_ALLOCATION)
    scores = []
    for model in _candidates:
        pair = []
        for live in (False, True):
            sim = FastSimulator(tape, forecast_mode="link_one")
            pair.append(sim.run(bind(DROP, sim.tracker, model, live), ledger=False)["Y_core"])
        scores.append(pair)
    return scores


def _collect(workers):
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("invalid fast worker count")
    torch.set_num_threads(1)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        rows = list(pool.map(_teach, product(OFFLINE, LAYOUTS)))
    data = [torch.from_numpy(np.concatenate(field)) for field in zip(*rows)]
    counts = [len(r[-1]) for r in rows]
    del rows
    return data, counts, started


def train(workers=6):
    data, counts, started = _collect(workers)
    ledger = dict(teacher="L_MPC_p4", teacher_days=[d for d, _ in OFFLINE], layouts=LAYOUTS,
                  teacher_episodes=len(counts), teacher_rows=sum(counts), per_episode=counts,
                  teacher_s=perf_counter()-started, steps=STEPS, batch_size=256, workers=workers,
                  validation_sha256=VAL_SHA256, torch_threads=1, torch_version=str(torch.__version__))
    print("Teacher rows", sum(counts), flush=True)
    fits = []
    for seed in SEEDS:
        fits.append(_fit(seed, data))
        print("Fit", seed, flush=True)
    del data
    validation = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_prepare, initargs=(fits,)) as pool:
        scores = np.asarray(list(pool.map(_validate, product(VAL_ALLOCATION, LAYOUTS))))
    for record, pair in zip((c for f in fits for c in f["curve"]), scores.mean(axis=0)):
        record.update(Y_core_L0=float(pair[0]), Y_core_L1=float(pair[1]), mean=float(pair.mean()))
    for fit in fits:
        fit["selected"] = min(fit["curve"], key=lambda c: c["mean"])["step"]
    ledger.update(fits=fits, validation_episodes=scores.size, validation_s=perf_counter()-validation,
                  total_s=perf_counter()-started)
    np.save(ARTIFACTS / "validation.npy", scores)
    (ARTIFACTS / "training.json").write_text(json.dumps(ledger, indent=2) + "\n")
    return ledger


def verify_repeat(workers=6):
    """Recollect labels and verify all six checkpoint bytes without replacing any model."""
    reference = json.loads((ARTIFACTS / "training.json").read_text())
    data, counts, started = _collect(workers)
    if counts != reference["per_episode"] or [f["seed"] for f in reference["fits"]] != list(SEEDS):
        raise ValueError("incompatible teacher ledger")
    receipt = dict(workers=workers, teacher_rows=sum(counts), teacher_s=perf_counter()-started, fits=[])
    print("Repeat teacher rows", sum(counts), flush=True)
    with TemporaryDirectory(prefix="phase4-repeat-") as temp:
        for expected in reference["fits"]:
            fit = _fit(expected["seed"], data, Path(temp))
            if len(fit["curve"]) != len(expected["curve"]) or any(
                    row["checkpoint"] != ref["checkpoint"] or row["batch_ce"] != ref["batch_ce"]
                    for row, ref in zip(fit["curve"], expected["curve"])):
                raise ValueError(f"dropout fit mismatch for seed {fit['seed']}")
            receipt["fits"].append(fit)
            print("Verified seed", fit["seed"], flush=True)
    (ARTIFACTS / "repeat.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify-repeat", action="store_true")
    args = parser.parse_args()
    (verify_repeat if args.verify_repeat else train)(args.workers)

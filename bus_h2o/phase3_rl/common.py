"""Common simulation, immutable pilot inputs, checkpoint and resource accounting."""

import gc
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b_pilot1c import checks, trainer
from bus_h2o.network_b_pilot1c.features import Encoder
from bus_h2o.network_b_pilot1c.model import Actor, ResidualQ
from .protocol_rl import CONTROL_STOPS, SEEDS, VAL_P3, make_tape

DIAGNOSTICS = Path(__file__).parent / "diagnostics"
ARTIFACTS = DIAGNOSTICS / "artifacts"
OFFLINE_PATH = trainer.ARTIFACTS / "offline_42.npz"
OFFLINE_SHA256 = "f44b207221490c59b1dcba16ccc6393662202e26e9e6fae3c1cf4d8909978d3f"
FROZEN = {"RL1_hybrid": "RL1_hybrid", "BC_MPC_student_L1": "BC_MPC_student",
          "ArchB_drop_L1": "ArchB_drop"}
MAX_WORKERS = 8


def worker_init():
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    torch.set_num_threads(1)
    setup(42)


def run_pool(fn, jobs, workers=MAX_WORKERS, wave_size=None):
    """Bound both process count and lifetime on long, resumable experiments."""
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError("Expected one to eight workers")
    jobs = list(jobs)
    wave_size = wave_size or 32 * workers
    for start in range(0, len(jobs), wave_size):
        wave = jobs[start:start + wave_size]
        with ProcessPoolExecutor(max_workers=min(workers, len(wave)),
                                 initializer=worker_init) as pool:
            futures = [pool.submit(fn, job) for job in wave]
            for future in as_completed(futures):
                yield future.result()
        gc.collect()


def setup(seed):
    if seed not in SEEDS:
        raise ValueError("Unexpected training seed")
    trainer._setup(seed)
    np.random.seed(seed)


class Ledger:
    """Count charged training data once and every selection rollout separately."""

    def __init__(self):
        self.start = perf_counter()
        self.updates = 0
        self.stages = {s: dict(episodes=0, vehicle_seconds=0, decisions=0)
                       for s in ("offline", "online", "validation")}

    def add(self, stage, vehicle_seconds, decisions, episodes=1):
        row = self.stages[stage]
        row["episodes"] += int(episodes)
        row["vehicle_seconds"] += round(float(vehicle_seconds))
        row["decisions"] += int(decisions)

    def record(self):
        return dict(stages={k: dict(v) for k, v in self.stages.items()},
                    gradient_updates=int(self.updates), wall_s=perf_counter() - self.start)


def pilot_records():
    """Reverify the on-disk binding before each frozen checkpoint load."""
    return checks.verify_training(trainer.ARTIFACTS / "training.json")


def offline_data(ledger):
    if sha256(OFFLINE_PATH.read_bytes()).hexdigest() != OFFLINE_SHA256:
        raise ValueError("Frozen archive changed")
    data = trainer._training_archive(OFFLINE_PATH)
    ledger.add("offline", sum(t.total[3] for t in data) * 3600,
               sum(len(t.actions) for t in data), episodes=len(data) // 2)
    return data


def policy(model, tracker, live=True):
    """Deploy a causal deterministic policy. Pilot residuals retain the reference tie rule."""
    if isinstance(model, ResidualQ) and not hasattr(model, "probabilities"):
        return Actor(tracker, model, live)
    encoder = Encoder(tracker)

    @torch.no_grad()
    def choose(obs):
        if obs["stop_index"] not in CONTROL_STOPS:
            return 0
        row = encoder(obs, live)
        x = tuple(torch.as_tensor(v).unsqueeze(0) for v in row)
        probs = model.probabilities(x)
        j = int(probs[0].argmax())
        action = int(row[-2][j])
        if action < 0:
            raise AssertionError("Selected padded action")
        return action

    return choose


def decisions(sim):
    return sum(v["stop_index"] in CONTROL_STOPS for v in sim.log)


@torch.no_grad()
def validate(model, ledger, live=True):
    """Only the 32 allocated validation days are visible to selection."""
    scores = []
    training = model.training
    model.eval()
    for day, cell in VAL_P3:
        sim = FastSimulator(make_tape(day, cell), forecast_mode="link_one")
        scores.append(sim.run(policy(model, sim.tracker, live))["Y_core"])
        ledger.add("validation", sim.bus_seconds, decisions(sim))
    model.train(training)
    return float(np.mean(scores))


def write_json(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def finish(arm, seed, model, ledger, details):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS / f"{seed}_{arm}.pt"
    tmp = path.with_suffix(".partial")
    torch.save(model.state_dict(), tmp)
    tmp.replace(path)
    row = dict(arm=arm, seed=seed, checkpoint=path.name,
               sha256=sha256(path.read_bytes()).hexdigest(), resources=ledger.record(),
               details=details)
    write_json(path.with_suffix(".json"), row)
    print(seed, arm, "completed in %.1fs" % row["resources"]["wall_s"], flush=True)
    return row


def load_model(arm, seed):
    if arm in FROZEN:
        saved = next(t for t in pilot_records()["training"] if t["seed"] == seed)
        return trainer._load(saved["checkpoints"][FROZEN[arm]])
    if arm.startswith("ArchA_intercept"):
        from .d4_offline_hybrid import ArchAIntercept
        model = ArchAIntercept()
    elif arm.startswith(("WangSun", "Li2026")):
        from .d3_transit_marl import build
        model = build(arm)
    else:
        from .standard import build
        model = build(arm)
    path = ARTIFACTS / f"{seed}_{arm}.pt"
    record = json.loads(path.with_suffix(".json").read_text())
    if sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError("Checkpoint digest mismatch")
    weights = torch.load(path, weights_only=True, map_location="cpu")
    if not all(torch.isfinite(v).all() for v in weights.values()):
        raise ValueError(f"Nonfinite weights in {path.name}")
    model.load_state_dict(weights)
    return model.eval()

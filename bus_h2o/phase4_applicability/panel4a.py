"""Stage 4.2 registered designs, frozen deployment and resumable integer ledgers."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import cached_property
import gc
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import random
from time import monotonic
from typing import NamedTuple

THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
for variable in THREADS:
    os.environ[variable] = "1"

import torch

from bus_h2o.network_b.fast_sim import _LAUNCH
from bus_h2o.network_b.manifest import NetworkBManifest
from bus_h2o.network_b_pilot1c import trainer
from bus_h2o.network_b_pilot1c.checks import verify_training
from bus_h2o.network_b_pilot1c.model import Actor
from bus_h2o.network_b_pilot1c.opponents import _DonorTracker
from bus_h2o.network_b_pilot1c.protocol import HIGHLIGHTS, menu, own_skip6
from bus_h2o.phase3_comparators import d1_mpc, d2_classical, fit_students
from bus_h2o.phase3_comparators.protocol_p3 import ARTIFACTS as COMPARATORS
from bus_h2o.phase3_rl import common as rl
from bus_h2o.route_a_control_screen.network_b_live import _premature, _visits
from .controllers_p4 import load_dropout
from .fast import FastSimulator
from .physics import recovery_metrics, with_recovery
from .protocol_p4 import (ARTIFACTS, CELLS, DIAGNOSTICS, DONOR_P4, FRESH_DEV_P4,
                          PANEL_4A, SEEDS, TRAINING, make_tape_p4)

CACHE = ARTIFACTS / "panel4a"
HEADWAYS = (180, 360, 600)
M0, M1 = "L0_MPC_p4", "L_MPC_p4"
B0, B1 = "BC_MPC_student_L0", "BC_MPC_student_L1"
D0, D1 = "BC_drop_insupport_L0", "BC_drop_insupport_L1"
A0, A1 = "ArchB_drop_L0", "ArchB_drop_L1"
P4, P8 = "one_move_MPC_p4", "one_move_MPC_p8"
LASK, TREE, FIX = "Laskaris_2018_merge", "GBDT_MPC_student_L1", "L_MPC_s5fix"
SHUFFLE = "_shuffled"
MS, BS = M1 + SHUFFLE, B1 + SHUFFLE
RL = ("WSRL_hybrid", "IQL_offline", "WangSun2021_AsyncGraph_welfare_240",
      "Li2026_GraphMultiLine_welfare_240")
MULTI = (B0, B1, D0, D1, A0, A1, BS, *RL)
CORE = ("zero", "own_skip6", M0, M1, P4, P8, LASK, B0, B1, D0, D1, A1)
REFERENCE = (*CORE, FIX, TREE, MS, BS)
SELECTED = (TREE, FIX, A0, *RL, MS, BS)
NOISE_ARMS = (M0, M1, P8, LASK, B0, B1)
ASYNC_ARMS = (*NOISE_ARMS, A1)
FIXED_ARMS = ("zero", "own_skip6", *ASYNC_ARMS)


class Cell(NamedTuple):
    h: int
    sigma: float
    rho: float
    p: float
    mode: str = "baseline"


def recurring(c):
    h, regime, rho, p = c
    return Cell(h, int(regime.split("_")[1]), rho, p)


BRIDGE = tuple(map(recurring, CELLS))
STRESS = tuple(map(recurring, HIGHLIGHTS))
SURFACE = tuple(Cell(h, h // 5, r, p) for h, r, p in PANEL_4A)
ANCHORS = tuple(c for c in SURFACE if (c.h != 360 and c.rho != 2 and c.p in (.6, 1.4))
                or c == Cell(360, 72, 2., 1.))
SHOULDER = tuple(c for c in SURFACE if c.p == 1.15)
CUBE = tuple(c for c in SURFACE if c not in ANCHORS + SHOULDER)
CHALLENGE = ANCHORS + tuple(c for c in SURFACE if c.rho == .5 and
                            (c.p == 1.15 or c.p == 1. and c.h != 180))
LADDER = tuple(Cell(h, h * ratio, r, p) for h, ratio, r, p in
               product(HEADWAYS, (0., .125, .2), (.5, 2.), (.6, 1.)))
FIXED = tuple(Cell(h, h // 5, r, 1., "480") for h, r in product(HEADWAYS, (.5, 2.)))
TIMING = STRESS + (Cell(360, 75, 2., 1.),)
MODES = ("baseline", "async_signals", "feeder_jitter", "both")
ASYNC = tuple(c._replace(mode=mode) for c, mode in product(TIMING, MODES))
DESIGNS = {"bridge": (BRIDGE, REFERENCE), "A1": (ANCHORS, CORE), "A2": (CUBE, CORE),
           "A3": (SHOULDER, CORE), "challenge": (CHALLENGE, SELECTED),
           "noise": (LADDER, NOISE_ARMS), "fixed": (FIXED, FIXED_ARMS),
           "timing": (ASYNC, ASYNC_ARMS)}


def keys(arm):
    return tuple(f"{arm}@{s}" for s in SEEDS) if arm in MULTI else (arm,)


def schedule():
    """Union controller keys before dispatching a manifest to its sole writer."""
    plan = {}
    for cells, arms in DESIGNS.values():
        for c in cells:
            plan.setdefault(c, {}).update(dict.fromkeys(k for a in arms for k in keys(a)))
    return {c: tuple(v) for c, v in plan.items()}


PLAN = schedule()


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def frozen_inputs(load=False):
    """P2-3E-01 precedes all checkpoint reads, even on warm starts."""
    pilot = verify_training(TRAINING)
    stage = json.loads((DIAGNOSTICS / "stage41_physics_native_report.json").read_text())["scientific_evidence"]
    if (pilot["contract_sha256"] != stage["pilot_contract"]
            or pilot["training_sha256"] != stage["pilot_training"]):
        raise ValueError("Pilot contract or training changed since Stage 4.1")
    fits = stage["training"]["fits"]
    if any(tuple(r["seed"] for r in group) != SEEDS for group in (fits, pilot["training"])):
        raise ValueError("incomplete frozen seeds")
    models, hashes = {}, {}

    def check(path, expected):
        if file_sha(path) != expected:
            raise ValueError(f"changed frozen checkpoint {path.name}")
        hashes[path.name] = expected

    for row, fit in zip(pilot["training"], fits):
        seed = row["seed"]
        for name, arm in ((B0, B0), ("BC_MPC_student", B1), ("ArchB_drop", A1)):
            ck = row["checkpoints"][name]
            check(trainer.ARTIFACTS / ck["file"], ck["sha256"])
            if load:
                models[arm, seed] = trainer._load(ck)
        selected, = (v for v in fit["curve"] if v["step"] == fit["selected"])
        ck = selected["checkpoint"]
        check(ARTIFACTS / ck["file"], ck["sha256"])
        if load:
            models[D1, seed] = load_dropout(ck)

    tree = json.loads((COMPARATORS / "trees.json").read_text())[TREE]
    check(COMPARATORS / f"{TREE}_{tree['step']}.npz", tree["sha256"])
    param = json.loads((COMPARATORS / "d2.json").read_text())["selected"][LASK]
    if param != 2.:
        raise ValueError("unexpected Phase 3 merge rule")
    if load:
        models[TREE] = fit_students.load_student(TREE, tree["step"], tree["sha256"])
        models[LASK] = {"selected": {LASK: param}}

    # Only the training identities in the published report authorize RL deployment.
    reported = json.loads((rl.DIAGNOSTICS / "phase3_d3_d4_report.json").read_text())["fits"]
    for arm, seed in product(RL, SEEDS):
        record, = (r["training"] for r in reported[arm] if r["seed"] == seed)
        path = rl.ARTIFACTS / f"{seed}_{arm}.pt"
        if (record["arm"], record["seed"], record["checkpoint"]) != (arm, seed, path.name):
            raise ValueError("wrong RL checkpoint assignment")
        check(path, record["sha256"])
        if load:
            models[arm, seed] = rl.load_model(arm, seed)

    root = Path(__file__).resolve().parents[1]
    sources = {str(path.relative_to(root)): file_sha(path) for folder, files in (
        ("phase4_applicability", "panel4a protocol_p4 fast physics controllers_p4"),
        ("phase3_comparators", "d1_mpc d2_classical fit_students"),
        ("phase3_rl", "common standard d3_transit_marl"),
        ("network_b_pilot1c", "opponents checks"),
        ("route_a_control_screen", "network_b_live"))
        for path in (root / folder / (name + ".py") for name in files.split())}
    return models, dict(contract_sha256=pilot["contract_sha256"], training_sha256=pilot["training_sha256"],
                        checkpoints=hashes, source_sha256=sources, merge_parameter=param,
                        torch=str(torch.__version__))


class Tape(NetworkBManifest):
    @cached_property
    def sha256(self):
        return super().sha256


def tape(day, cell, donor=False):
    if type(day) is not int or day not in FRESH_DEV_P4 or cell not in PLAN:
        raise ValueError("unregistered Panel 4A recipient or cell")
    if donor:
        if MS not in PLAN[cell]:
            raise ValueError("no registered shuffle")
        day = DONOR_P4[FRESH_DEV_P4.index(day)]
    m = make_tape_p4(day, cell[:4], signals=cell.mode in ("async_signals", "both"),
                     feeder_jitter_s=30 if cell.mode in ("feeder_jitter", "both") else 0,
                     fixed_hourly_demand=480. if cell.mode == "480" else None)
    return Tape(m.config, m.trips, m.passengers)


def noise_counts(m, c):
    """One draw per core launch. Count ties of rounded residuals within a day."""
    rng = random.Random(f"branch-v1-{m.config.seed}")
    counts, clipped = Counter(), 0
    for trip in m.trips:
        if m.config.warmup_seconds <= trip.depart_time < m.config.warmup_seconds + m.config.core_window_seconds:
            raw = 2 * round(c.sigma * rng.gauss(0, 1) / 2)
            delay = int(trip.delay_s)
            if delay != min(250 if c.h == 600 else 150, max(-90, raw)):
                raise ValueError("unexpected core innovation")
            counts[delay] += 1
            clipped += raw != delay
    n = sum(counts.values())
    return dict(n=n, sum_s=sum(k*v for k, v in counts.items()),
                sum_s2=sum(k*k*v for k, v in counts.items()), clipped=clipped,
                tied_pairs=sum(v*(v-1)//2 for v in counts.values()), pairs=n*(n-1)//2)


def bind(models, arm, seed, tracker, donor=None):
    if tracker.forecast_mode != "link_one" or not tracker.cross or tracker.config.nominal_load != 40:
        raise ValueError("wrong information set")
    if arm == "zero":
        return lambda obs: 0
    if arm == "own_skip6":
        return own_skip6
    if arm in d1_mpc.ARMS:
        return d1_mpc.make_policy(arm, tracker, donor=donor)
    if arm == LASK:
        return d2_classical.make_policy(arm, tracker, models[LASK])
    if arm == TREE:
        return fit_students.TreeActor(tracker, models[TREE], True)
    if arm in RL:
        return rl.policy(models[arm, seed], tracker)
    shared = {D0: D1, A0: A1}.get(arm, arm)
    return Actor(tracker, models[shared, seed], arm.endswith("_L1"), donor=donor)


def integer(value):
    if abs(round(value) - value) > 1e-7:
        raise ValueError("noninteger service ledger")
    return round(value)


def ledger(sim, result):
    if (result["missed_alightings"] or result["teleports"] or _premature(_visits(result))
            or any(v["hold"] not in menu(v) for v in result["log"])):
        raise ValueError("invalid physical service or action")
    row = dict(bus_seconds=integer(sim.bus_seconds), berth_delay_s=integer(sim.berth_wait_seconds),
               denied_people=len(sim.denials), repeat_denied=sum(v > 1 for v in sim.denials.values()))
    for group, tag in (("core", "core"), ("background", "bg")):
        n = row["N_" + tag] = result["N_" + group]
        for field in ("denials", "completed"):
            row[field + "_" + tag] = result[field + "_" + group]
        for field in ("W", "V"):
            row[field + "_" + tag] = integer(result[field + "_" + group] * n)
        if (2*row["W_" + tag] + row["V_" + tag]) / n != result["Y_" + group]:
            raise ValueError("cost reconciliation failed")
    if row["denials_core"] + row["denials_bg"] != sum(sim.denials.values()):
        raise ValueError("denial reconciliation failed")
    return row


def recover(sim, original, extended):
    """Continue a drained engine, hiding all extra trips until the original horizon."""
    horizon = sim.manifest.config.horizon_s
    if sim.now != horizon or sim.events or sim.launched or sim.visits:
        raise ValueError("recovery requires a drained original horizon")
    before = dict(original, log=list(sim.log),
                  passenger_ledger=(sim.boarded.copy(), sim.alighted.copy(), sim.denials.copy()))
    extra = extended.trips[len(sim.trips):]
    if len(extra) != 80 or extended.passengers != sim.manifest.passengers:
        raise ValueError("wrong recovery service")
    sim.manifest = extended
    for t in extra:
        sim.trips[t.bus_id] = t
        sim.tracker.by_line[t.line].append(t.bus_id)
        sim.tracker.launch(t, t.depart_time)
        sim._schedule(t.depart_time, _LAUNCH, t.bus_id)
    after = sim.run(lambda obs: 0, ledger=False)
    after["passenger_ledger"] = sim.boarded, sim.alighted, sim.denials
    metrics = recovery_metrics(before, after, horizon)
    clearance = metrics["clearance_s"]
    return dict(ledger(sim, after), clearance_time_s=None if clearance is None else integer(clearance))


@torch.inference_mode()
def episode(models, key, m, donor, extended):
    arm, _, number = key.partition("@")
    seed = int(number) if number else None
    rival = None
    if arm.endswith(SHUFFLE):
        arm = arm[:-len(SHUFFLE)]
        other = FastSimulator(donor)
        rival = other.tracker = _DonorTracker(donor, "link_one")
        other.run(bind(models, arm, seed, rival), ledger=False)
        del other
    sim = FastSimulator(m)
    result = sim.run(bind(models, arm, seed, sim.tracker, rival), ledger=False)
    row = ledger(sim, result)
    if extended:
        row["recovery"] = recover(sim, result, extended)
    return row


def header(day, c, generation):
    m = tape(day, c)
    donor = tape(day, c, donor=True) if MS in PLAN[c] else None
    if donor and [(t.bus_id, t.depart_time) for t in donor.trips] != [
            (t.bus_id, t.depart_time) for t in m.trips]:
        raise ValueError("donor roster or dispatch mismatch")
    extended = with_recovery(m) if c.p == 1.4 else None
    info = dict(day=day, cell=list(c), manifest_sha256=m.sha256, generation=generation,
                donor_day=donor.config.seed if donor else None, donor_sha256=donor.sha256 if donor else None,
                extended_sha256=extended.sha256 if extended else None, noise=noise_counts(m, c))
    return info, m, donor, extended


def read_cache(path, info, allowed, resume=False):
    """Verify the manifest, generation and each completed controller independently."""
    rows = {}
    with path.open("r+b" if resume else "rb") as stream:
        first = stream.readline()
        if not first.endswith(b"\n") or json.loads(first) != info:
            raise ValueError("incompatible cache header")
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                break
            if resume and not line.endswith(b"\n"):
                stream.truncate(start)
                break
            key, row, checksum = json.loads(line)
            if (not line.endswith(b"\n") or key not in allowed or key in rows
                    or checksum != digest([info, key, row])):
                raise ValueError("invalid or duplicate controller ledger")
            rows[key] = row
    if not resume and rows.keys() != set(allowed):
        raise ValueError("incomplete controller ledger")
    return rows


def _batch(job):
    day, c, generation = job
    info, m, donor, extended = header(day, c, generation)
    path = CACHE / generation / (m.sha256 + ".jsonl")
    if not path.exists():
        with path.open("x") as stream:
            print(json.dumps(info), file=stream)
    done = read_cache(path, info, PLAN[c], resume=True)
    with path.open("a") as stream:
        for key in PLAN[c]:
            if key in done:
                continue
            row = episode(_models, key, m, donor, extended)
            print(json.dumps([key, row, digest([info, key, row])], allow_nan=False),
                  file=stream, flush=True)
    gc.collect()
    return len(PLAN[c]) - len(done)


def worker_init():
    for key in THREADS:
        os.environ[key] = "1"
    torch.set_num_threads(1)


def run(workers=8):
    global _models
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("expected 1 to 8 workers")
    worker_init()
    _models, inputs = frozen_inputs(load=True)
    generation = digest(inputs)
    folder = CACHE / generation
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
    jobs = [(d, c, generation) for c in PLAN for d in FRESH_DEV_P4]
    total = sum(len(PLAN[c]) for _, c, _ in jobs)
    print(generation, len(jobs), "manifests", total, "episodes", flush=True)
    start = monotonic()
    count = 0
    gc.collect()
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_init) as pool:
        tasks = {pool.submit(_batch, job): job for job in jobs}
        for i, future in enumerate(as_completed(tasks), 1):
            try:
                count += future.result()
            except Exception:
                print("Failed", tasks[future], flush=True)
                for task in tasks:
                    task.cancel()
                raise
            if i % 16 == 0 or i == len(jobs):
                print(i, "/", len(jobs), "manifests,", count, "new episodes,",
                      round(monotonic()-start), "s", flush=True)
                gc.collect()
    gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    run(**vars(parser.parse_args()))

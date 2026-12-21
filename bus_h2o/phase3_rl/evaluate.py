"""Frozen, paired Phase 3 panels, native checks, fork audit and CPU latency."""

import argparse
import json
import warnings
from functools import lru_cache
from hashlib import sha256
from itertools import product
from time import perf_counter, perf_counter_ns

import numpy as np
import torch

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b_pilot1c import opponents, trainer
from bus_h2o.network_b_pilot1c.features import Encoder
from bus_h2o.network_b_pilot1c.model import ResidualQ
from bus_h2o.network_b_pilot1c.protocol import own_skip6
from .audits import AUDIT_ARMS, audit_day, parity
from .common import (
    ARTIFACTS, FROZEN, MAX_WORKERS, decisions, load_model, pilot_records, policy, run_pool,
    write_json,
)
from .protocol_rl import (
    CELLS, CONTROL_STOPS, FRESH_DEV_BLOCK_1, FRESH_DEV_BLOCK_2, FRESH_DEV_P3, FRESH_PANEL_A,
    HIGHLIGHTS, SEEDS, make_tape, menu,
)
from .standard import CAL, CQL, ENSEMBLE, IQL, QR, RLPD, WSRL
from .train import D3, D4, read_record

PLANNERS = ("L_MPC_matched", "L0_MPC_matched", "one_move_MPC")
ARMS = (*PLANNERS, *FROZEN, *D4, *D3)
POLICIES = tuple((arm, seed) for arm in ARMS for seed in ((None,) if arm in PLANNERS else SEEDS))
NATIVE_D4 = (IQL, CQL, CAL, WSRL, RLPD, ENSEMBLE, QR)
PANEL = ARTIFACTS / "panel"


def native_arms(training):
    """Prespecify two winners before inspecting either evaluation block."""
    def best(names):
        return min(names, key=lambda name: training[name, 42]["details"]["validation"])

    return "ArchA_intercept_L1", best(NATIVE_D4), best(D3)


def frozen_records():
    return {(arm, seed): read_record(arm, seed) for arm, seed in product(D3 + D4, SEEDS)}


@lru_cache(maxsize=8)
def _frozen(arm, seed):
    return load_model(arm, seed)


def bind(arm, seed, sim):
    if arm in PLANNERS:
        return opponents.make_policy(arm, sim.tracker, pilot_records()["prices"])
    return policy(_frozen(arm, seed), sim.tracker, live=arm != "ArchA_intercept_L0")


@lru_cache(maxsize=8)
def _trace(arm, seed):
    """Specialize only the tensor calculation, retaining scalar pilot tie breaking."""
    model = _frozen(arm, seed)
    residual = isinstance(model, ResidualQ)
    method = "advantages" if residual else "probabilities"
    # The deployment shapes never vary. ETA ranks and masks stay tensor inputs.
    x = (torch.zeros(1, 19), torch.zeros(1, 8, 7), torch.ones(1, 8, dtype=torch.bool),
         torch.zeros(1, 7, 9), torch.zeros(1, 2), torch.arange(7)[None], torch.zeros(1, dtype=torch.long))
    args = (*x[:4], x[6]) if residual else (x,)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        traced = torch.jit.trace_module(model, {method: args}, check_trace=False)
    return getattr(traced, method), getattr(model, method), residual


def _panel_policy(arm, seed, sim):
    if arm in PLANNERS:
        return bind(arm, seed, sim)
    tensor_call, eager, residual = _trace(arm, seed)
    encoder = Encoder(sim.tracker)
    checked = 0

    def choose(obs):
        nonlocal checked
        if obs["stop_index"] not in CONTROL_STOPS:
            return 0
        row = encoder(obs, live=arm != "ArchA_intercept_L0")
        x = tuple(torch.as_tensor(v).unsqueeze(0) for v in row)
        args = (*x[:4], x[6]) if residual else (x,)
        raw = tensor_call(*args)
        if checked < 2:
            if not torch.equal(raw, eager(*args)):
                raise AssertionError("Panel inference differs from eager inference")
            checked += 1
        menu_values, ref = row[-2:]
        if residual:
            scores = raw[0, :, 0].numpy()
            k = int(np.argmin(np.where(menu_values >= 0, scores, np.inf)))
            if scores[k] == scores[ref]:
                k = ref
        else:
            k = int(raw[0].argmax())
        if menu_values[k] < 0:
            raise AssertionError("Infeasible panel decision")
        return int(menu_values[k])

    return choose


def metrics(result):
    """Preserve exact integer seconds for passenger-weighted pooling."""
    fields = ("N", "Y", "completed", "R", "denials")
    row = {f"{f}_{g}": result[f"{f}_{g}"] for f, g in product(fields, ("core", "background"))}
    for g in ("core", "background"):
        row["seconds_" + g] = round(row["N_" + g] * row["Y_" + g])
        if row["seconds_" + g] / row["N_" + g] != row["Y_" + g]:
            raise AssertionError("Noninteger passenger ledger")
    row["Y_all"] = ((row["seconds_core"] + row["seconds_background"])
                    / (row["N_core"] + row["N_background"]))
    if row["Y_all"] != result["Y_combined"]:
        raise AssertionError("Passenger ledger mismatch")
    if result["teleports"] or result["missed_alightings"]:
        raise AssertionError("Unclean physical service")
    return dict(row, bus_hours=result["bus_hours"],
                vehicle_seconds=round(3600 * result["bus_hours"]))


@torch.inference_mode()
def trial(arm, seed, day):
    if (arm, seed) not in POLICIES or day not in FRESH_DEV_P3:
        raise ValueError("Unauthorized frozen trial")
    rows = []
    for cell in CELLS:
        start = perf_counter()
        sim = FastSimulator(make_tape(day, cell), forecast_mode="link_one")
        result = sim.run(_panel_policy(arm, seed, sim))
        rows.append(dict(day=day, cell=cell, manifest_sha256=result["manifest_sha256"],
                         decisions=decisions(sim), **metrics(result), wall_s=perf_counter()-start))
    return rows


def latency(arm, seed, n=1000):
    """Time the pilot observation read, encoding, feasible action and scalar extraction."""
    if (arm, seed) not in POLICIES or torch.get_num_threads() != 1:
        raise ValueError("Expected a frozen policy and a single CPU thread")
    samples = []
    start = perf_counter()
    for day, cell in product(FRESH_PANEL_A, HIGHLIGHTS):
        sim = FastSimulator(make_tape(day, cell), forecast_mode="link_one")
        actor = bind(arm, seed, sim)
        while len(samples) <= n:
            obs = sim.next_decision()
            if obs is None:
                break
            if obs["stop_index"] in CONTROL_STOPS:
                tic = perf_counter_ns()
                bus = sim.pending[0]
                live = sim.tracker.observe(sim.trips[bus], sim.position[bus], sim.now,
                                           len(sim.riders[bus]), sum(1 for _ in sim._eligible(bus)))
                hold = actor(live)
                samples.append(perf_counter_ns() - tic)
                if hold not in menu(obs):
                    raise AssertionError("Infeasible timed selection")
            sim.apply_hold(own_skip6(obs))
        if len(samples) == n+1:
            break
    if len(samples) != n+1:
        raise ValueError("Insufficient latency samples")
    ms = np.asarray(samples[1:]) / 1e6
    return dict(n=n, cold=samples[0]/1e6, wall_s=perf_counter()-start,
                unit="ms", batch_size=1, threads=1, samples_ns=samples[1:],
                max=float(ms.max()), missed_one_second=int((ms >= 1000).sum()),
                **{f"p{k}": float(np.percentile(ms, k)) for k in (50, 95, 99)})


def jobs(winners):
    for arm, day, cell in product(winners, FRESH_DEV_BLOCK_1[:2], HIGHLIGHTS):
        yield parity, (arm, day, cell)
    for arm, seed, day, cell in product(AUDIT_ARMS, SEEDS, FRESH_PANEL_A + FRESH_DEV_BLOCK_1,
                                        HIGHLIGHTS):
        yield audit_day, (arm, seed, day, cell)
    for day in FRESH_DEV_P3:
        for arm, seed in POLICIES:
            yield trial, (arm, seed, day)
    for arm, seed in POLICIES:
        yield latency, (arm, seed)


def path_for(func, args):
    fields = [str(CELLS.index(v)) if isinstance(v, tuple) else str(v) for v in args]
    return PANEL / ("_".join([func.__name__, *fields]) + ".json")


def panel_manifest(training):
    """Include frozen input hashes, planner prices and the prespecified native choices."""
    pilot = pilot_records()
    checkpoints = {record["checkpoint"]: record["sha256"] for record in training.values()}
    for t in pilot["training"]:
        for key in FROZEN.values():
            ck = t["checkpoints"][key]
            if sha256((trainer.ARTIFACTS / ck["file"]).read_bytes()).hexdigest() != ck["sha256"]:
                raise ValueError(f"Pilot checkpoint mismatch for {key}")
            checkpoints[ck["file"]] = ck["sha256"]
    return dict(checkpoints=checkpoints, prices=pilot["prices"],
                contract_sha256=pilot["contract_sha256"], native_arms=list(native_arms(training)))


def _same_caps(training):
    """Reuse a common deterministic trajectory only when all actor tensors match."""
    def state(arm, seed):
        path = ARTIFACTS / training[arm, seed]["checkpoint"]
        return torch.load(path, weights_only=True, map_location="cpu")

    same = {}
    for arm, seed in product(D3, SEEDS):
        if arm.endswith("_240"):
            prefix = arm[:-4] + "_72"
            a, b = state(prefix, seed), state(arm, seed)
            if (a.keys() == b.keys() and all(a[k].dtype == b[k].dtype and torch.equal(a[k], b[k])
                                             for k in a)):
                same[arm, seed] = prefix
    return same


def _generation(manifest):
    return sha256(json.dumps(manifest, sort_keys=True).encode()).digest()


def _checksum(path, generation):
    return sha256(generation + path.name.encode() + path.read_bytes()).hexdigest()


def _complete(path, generation):
    try:
        return path.with_suffix(".sha256").read_text().strip() == _checksum(path, generation)
    except FileNotFoundError:
        return False


def verify_panel(training):
    manifest = panel_manifest(training)
    if json.loads((PANEL / "checkpoints.json").read_text()) != manifest:
        raise ValueError("Frozen panel manifest mismatch")
    generation = _generation(manifest)
    for fn, args in jobs(manifest["native_arms"]):
        path = path_for(fn, args)
        if not _complete(path, generation):
            raise ValueError(f"Missing or invalid panel result {path.name}")
    return manifest


def _run(batch):
    """Use one day's tapes across policies and persist every finished policy separately."""
    generation, tasks, same = batch
    for i, (fn, args) in enumerate(tasks, 1):
        path = path_for(fn, args)
        if fn is trial and args[:2] in same:
            # POLICIES puts each 72 row first, including within a restarted day.
            source = same[args[:2]]
            shared = path_for(trial, (source, *args[1:]))
            if not _complete(shared, generation):
                raise ValueError(f"Missing verified prefix {shared.name}")
            result = [dict(row, reused_from=source, wall_s=0.)
                      for row in json.loads(shared.read_text())]
        else:
            result = fn(*args)
        write_json(path, result)
        path.with_suffix(".sha256").write_text(_checksum(path, generation) + "\n")
        if fn is trial and i % 12 == 0:
            print(f"Day {args[-1]} completed {i}/{len(tasks)} pending policies", flush=True)
    return len(tasks)


def evaluate(workers=MAX_WORKERS, resume=False):
    training = frozen_records()
    manifest = panel_manifest(training)
    generation = _generation(manifest)
    PANEL.mkdir(exist_ok=True, parents=True)
    lock = PANEL / "checkpoints.json"
    if resume and lock.exists() and json.loads(lock.read_text()) != manifest:
        raise ValueError("Frozen inputs changed. Re-run the panel without --resume.")
    write_json(lock, manifest)
    same = _same_caps(training)
    tasks = [(fn, args) for fn, args in jobs(manifest["native_arms"])
             if not resume or not _complete(path_for(fn, args), generation)]
    print("Native selections", manifest["native_arms"], "pending tasks", len(tasks),
          "identical D3 caps", len(same), flush=True)
    done = 0
    for stage in (parity, audit_day, FRESH_DEV_BLOCK_1, FRESH_DEV_BLOCK_2, latency):
        if isinstance(stage, tuple):
            batches = [(generation, [(fn, args) for fn, args in tasks
                                      if fn is trial and args[-1] == day], same) for day in stage]
        else:
            batches = [(generation, [(fn, args)], {}) for fn, args in tasks if fn is stage]
        for count in run_pool(_run, [b for b in batches if b[1]], workers):
            done += count
            if count > 1 or done % 12 == 0 or done == len(tasks):
                print(f"Completed {done}/{len(tasks)} pending frozen tasks", flush=True)
    verify_panel(training)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, MAX_WORKERS+1), default=MAX_WORKERS)
    parser.add_argument("--resume", action="store_true")
    evaluate(**vars(parser.parse_args()))

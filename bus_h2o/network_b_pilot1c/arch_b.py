"""Paired-branch simulator RL with frozen continuations and common random numbers.

Only ONLINE traffic supplies fitting labels. Every intervention, including the
reference and the greedy command, runs to the physical horizon. Deployment uses
the ordinary ResidualQ actor without a simulator or a search teacher.
"""

from concurrent.futures import ProcessPoolExecutor
from copy import copy, deepcopy
from dataclasses import replace
from hashlib import sha256
from itertools import product
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .accounting import AccountingSimulator, DIRECTIONS, direction_costs
from .features import Encoder
from .model import Actor, ResidualQ, predict, tensor_batch
from .protocol import CONTROL_STOPS, ONLINE, ONLINE_TRAIN_SEEDS, VALIDATION, make_tape, own_skip6
from .trainer import ARTIFACTS, _checkpoint, _setup, _step

ARMS = ("ArchB_L0", "ArchB_L1", "ArchB_plain", "ArchB_drop")
ITERATIONS, DAYS, STRATA = 3, 8, 8
UPDATES, BATCH, VALIDATE_EVERY = 3000, 64, 1000
TEMPERATURE, CE_WEIGHT, AUX_WEIGHT = .25, .10, .10


def schedule():
    days = tuple(day for day, _ in ONLINE)
    if days != ONLINE_TRAIN_SEEDS or len(set(days)) != ITERATIONS * DAYS:
        raise ValueError("ArchB requires the 24 unique assigned ONLINE days")
    batches = tuple(ONLINE[i:i+DAYS] for i in range(0, len(days), DAYS))
    factorial = set(product((360, 600), (.5, 2.), (.6, 1.)))
    for batch in batches:
        if {(h, rho, p) for _, (h, _, rho, p) in batch} != factorial:
            raise ValueError("Every ArchB iteration requires the complete H x rho x pressure grid")
    return batches


def paired_differences(costs, ref):
    """Subtract one actual reference rollout, in physical units, before scaling."""
    totals = np.asarray(costs, dtype=np.float64)
    if totals.ndim != 2 or totals.shape[1] != 4 or not np.isfinite(totals).all():
        raise ValueError("Expected finite four-head branch costs")
    return totals - totals[ref]


def stationary_targets(delta, bg_ratio):
    """Price all passenger time in seconds per core passenger, preserving raw ledgers."""
    target = np.array(delta, dtype=np.float64, copy=True)
    target[..., 0] += np.asarray(bg_ratio, dtype=np.float64)[..., None] * target[..., 1]
    return target


class _Frozen:
    """A single frozen actor for one day, with shared per-visit mask draws."""

    def __init__(self, model, name, tape, seed, iteration):
        self.model = model.eval()
        self.initial = iteration == 1
        self.restricted = name == "ArchB_L0"
        self.drop = name == "ArchB_drop"
        if self.drop:
            rng = np.random.default_rng([seed, tape.config.seed])
            self.masks = {(t.bus_id, i): bool(rng.integers(2))
                          for t in tape.trips for i in CONTROL_STOPS}
        self.cache = {}

    def live(self, obs):
        if self.drop:
            return self.masks[obs["bus_id"], obs["stop_index"]]
        return not self.restricted

    def choose(self, row):
        # Cache only byte-identical observations under the same frozen weights.
        key = b"".join(v.tobytes() for v in row)
        if key not in self.cache:
            j, _ = predict(self.model, row, scores_only=True)
            self.cache[key] = int(row[-2][j])
        return self.cache[key]

    def continuation(self, encoder, obs):
        if obs["stop_index"] not in CONTROL_STOPS:
            return 0
        if self.initial:
            return own_skip6(obs)
        return self.choose(encoder(obs, self.live(obs)))


def _snapshot(sim, encoder):
    """Copy both the pending physical event and its causal through-load history."""
    branch = copy(sim)
    branch.__dict__ = sim.clone_state()
    history = copy(encoder)
    history.tracker = branch.tracker
    history.counts = deepcopy(encoder.counts)
    return branch, history


def _fork(sim, encoder, actor, row, direction):
    """Fork the pending decision and its through-load history, never the policy."""
    actions, ref = row[-2:]
    prefix_seconds = sim.bus_seconds + sum(sim.now - t for t in sim.launched.values())
    totals, seconds, steps = [], [], []
    for hold in actions[actions >= 0]:
        branch, history = _snapshot(sim, encoder)
        branch.apply_hold(int(hold))
        while True:
            obs = branch.next_decision()
            if obs is None:
                break
            branch.apply_hold(actor.continuation(history, obs))
        branch._reconcile()
        cost = direction_costs(branch.manifest, direction, (), branch.boarded,
                               branch.alighted, branch.retired_at)
        totals.append(cost.total)
        seconds.append(branch.bus_seconds - prefix_seconds)
        steps.append(len(branch.log) - len(sim.log))
    delta = np.zeros((len(actions), 4))
    delta[:len(totals)] = paired_differences(totals, ref)
    return delta, totals, seconds, steps, float(cost.n_bg) / cost.n_core, int(prefix_seconds)


def _directions(tape):
    """Factor one full day into disjoint physical systems after drawing all shocks.

    Routes, platform queues, tracker features and costs are direction-local.
    Both interacting lines remain together. The untouched direction follows
    its base path once, so only affected vehicle-seconds are charged per fork.
    """
    stops = [{s for t in tape.trips if t.line.endswith(d) for s in t.stops} for d in DIRECTIONS]
    if stops[0] & stops[1] or any(len({line[-2:] for line in p.eligible_lines}) != 1
                                for p in tape.passengers):
        raise ValueError("Cross-direction interactions require joint simulation")
    for d in DIRECTIONS:
        yield d, replace(tape, trips=tuple(t for t in tape.trips if t.line.endswith(d)),
                         passengers=tuple(p for p in tape.passengers if p.eligible_lines[0].endswith(d)))


def _direction(tape, direction, actor):
    day = tape.config.seed
    cfg = tape.config
    sim = AccountingSimulator(tape)
    encoder = Encoder(sim.tracker)
    base = []
    states, deltas, records, matched = [], [], [], []
    first, sampled = {}, set()

    def sample(pending, history, obs, row, command, slot):
        # Only dropout stores a second channel. The restricted twin never
        # constructs a live encoding, even in the counterfactual suffix.
        if actor.drop:
            states.append((history(obs, False), history(obs, True)))
        else:
            states.append((row,))
        delta, totals, seconds, steps, ratio, prefix = _fork(pending, history, actor, row, direction)
        deltas.append(delta)
        matched.append(totals[list(row[-2]).index(command)])
        records.append(dict(day=day, time=pending.now, direction=direction, stop=obs["stop_index"],
                            slot=slot, live=actor.live(obs), command=command, bg_ratio=ratio,
                            prefix_vehicle_seconds=prefix, vehicle_seconds=seconds, decision_steps=steps))

    while True:
        obs = sim.next_decision()
        if obs is None:
            break
        stop = obs["stop_index"]
        if stop not in CONTROL_STOPS:
            sim.apply_hold(0)
            continue
        row = encoder(obs, actor.live(obs))
        command = own_skip6(obs) if actor.initial else actor.choose(row)
        base.append((row[0], row[4]))
        slot = int((sim.now - cfg.warmup_seconds) * STRATA // cfg.core_window_seconds)
        key = (direction, stop, slot)
        if 0 <= slot < STRATA and key not in sampled:
            # Select the second visit in a single base pass. Keep a snapshot
            # of the first visit only until a second visit arrives.
            if key in first:
                del first[key]
                sample(sim, encoder, obs, row, command, slot)
                sampled.add(key)
            else:
                first[key] = (*_snapshot(sim, encoder), obs, row, command, slot)
        sim.apply_hold(command)
    if len(sampled) + len(first) != STRATA * len(CONTROL_STOPS):
        raise AssertionError("Missing a direction, stop or time stratum")
    for visit in first.values():
        sample(*visit)
    costs = sim.intervals()[direction]
    for total in matched:
        np.testing.assert_allclose(total, costs.total, rtol=0, atol=1e-9)
    # The separate mean critic learns complete directional returns at every
    # base control event. It shares no actor parameters or branch labels.
    mc = np.cumsum(costs.increments[:0:-1], axis=0)[::-1].copy()
    return states, deltas, records, (*tensor_batch(base), torch.from_numpy(mc)), sim.bus_seconds, len(sim.log)


def _collect(model, name, seed, job, iteration=1):
    day, cell = job
    if job not in ONLINE or day not in ONLINE_TRAIN_SEEDS or name not in ARMS:
        raise ValueError("ArchB accepts assigned ONLINE jobs and its own arms only")
    start = perf_counter()
    tape = make_tape(day, cell)
    actor = _Frozen(model, name, tape, seed, iteration)
    east, west = [_direction(part, d, actor) for d, part in _directions(tape)]
    states, deltas, records = [a+b for a, b in zip(east[:3], west[:3])]
    base = tuple(torch.cat(v) for v in zip(east[3], west[3]))
    base_seconds = east[4] + west[4]
    suffix_seconds = sum(sum(r["vehicle_seconds"]) for r in records)
    stats = dict(day=day, cell=cell, manifest_sha256=tape.sha256, base_episodes=1,
                 fork_states=len(states), suffixes=sum(len(r["decision_steps"]) for r in records),
                 direction_vehicle_seconds=dict(zip(DIRECTIONS, (east[4], west[4]))),
                 base_vehicle_seconds=base_seconds, base_decision_steps=east[5]+west[5],
                 suffix_vehicle_seconds=suffix_seconds,
                 suffix_decision_steps=sum(sum(r["decision_steps"]) for r in records),
                 equivalent_episodes=1 + suffix_seconds / base_seconds,
                 live_states=sum(r["live"] for r in records), wall_s=perf_counter()-start)
    print(f"{seed} {name} day {day} {stats['suffixes']} suffixes in {stats['wall_s']:.1f}s",
          flush=True)
    return states, deltas, records, base, stats


def _welfare_by_slot(menus, deltas, ratios, slots):
    """Compare objectives on identical ONLINE actions, including both window edges."""
    raw = np.asarray(deltas)
    stationary = stationary_targets(raw, ratios)

    def best_hold(cost):
        cost = np.where(menus >= 0, cost, np.inf)
        # Menus are ascending. Ignore division noise in tied passenger seconds.
        best = (cost <= cost.min(axis=1, keepdims=True) + 1e-9).argmax(axis=1)
        return menus[np.arange(len(menus)), best]

    core, total = best_hold(raw[:, :, 0]), best_hold(stationary[:, :, 0])
    affected = (raw[:, :, 1] != 0.).any(axis=1)
    results = []
    for slot in range(STRATA):
        rows = slots == slot
        results.append(dict(slot=slot, states=int(rows.sum()), background_affected=int(affected[rows].sum()),
                            different_hold=int((core[rows] != total[rows]).sum()),
                            core_hold_s=float(core[rows].mean()), stationary_hold_s=float(total[rows].mean())))
    return results


def _ledger(seed, name, iteration, states, deltas, records):
    path = ARTIFACTS / f"{seed}_{name}_{iteration}_forks.npz"
    arrays = {key: np.asarray([r[key] for r in records]) for key in records[0]
              if key not in ("vehicle_seconds", "decision_steps")}
    menus = np.stack([s[0][-2] for s in states])
    for key in ("vehicle_seconds", "decision_steps"):
        rows = np.zeros_like(menus)
        rows[menus >= 0] = np.concatenate([r[key] for r in records])
        arrays[key] = rows
    refs = np.array([s[0][-1] for s in states])
    max_ref = float(np.abs(np.asarray(deltas)[np.arange(len(states)), refs]).max())
    if max_ref != 0.:
        raise AssertionError("Nonzero reference counterfactual")
    np.savez_compressed(path, **arrays, menu=menus, ref=refs, delta=deltas)
    return dict(ledger=path.name, ledger_sha256=sha256(path.read_bytes()).hexdigest(),
                welfare_by_slot=_welfare_by_slot(menus, deltas, arrays["bg_ratio"], arrays["slot"]),
                reference_abs_max=max_ref)


def _actor_loss(model, inputs, targets):
    local, vehicles, valid, phi, _, menu, ref = inputs
    d = model.advantages(local, vehicles, valid, phi, ref)
    feasible = menu >= 0
    errors = (d[feasible] - targets[feasible]).square()
    mse = errors[:, 0].mean() + AUX_WEIGHT * errors[:, 1:].mean()
    welfare = targets[:, :, 0]
    best = welfare.masked_fill(~feasible, torch.inf).amin(1)
    worst = welfare.masked_fill(~feasible, -torch.inf).amax(1)
    softmin = F.softmax((-welfare / TEMPERATURE).masked_fill(~feasible, -torch.inf), dim=1)
    logp = F.log_softmax((-d[:, :, 0] / TEMPERATURE).masked_fill(~feasible, -torch.inf), dim=1)
    ce = -(softmin * logp.masked_fill(~feasible, 0.)).sum(1)
    return mse + CE_WEIGHT * ((worst - best).clamp_max(2.) * ce).mean()


def _fit(model, buffer, base, name):
    states = [row for rows, _ in buffer for row in rows]
    x = tensor_batch([row for channel in zip(*states) for row in channel])
    n = len(states)
    target_raw = np.concatenate([targets for _, targets in buffer])
    valid = x[-2][:n].numpy() >= 0
    scale = target_raw[valid].std(axis=0).clip(1e-6)
    model.sd_A.copy_(torch.from_numpy(scale))
    target = torch.as_tensor(target_raw / scale, dtype=torch.float32)
    # Compute scales once per physical state. Both dropout channels inherit
    # the same target and sampling weight from their shared branch event.
    recency = [.5 ** k for k in reversed(range(len(buffer)))]
    weights = torch.cat([torch.full((len(rows),), w) for (rows, _), w in zip(buffer, recency)])
    draws = torch.multinomial(weights.repeat(len(states[0])), UPDATES * BATCH, replacement=True)
    local, clock, mc = (torch.cat(arrays) for arrays in zip(*base))
    model.mu.copy_(mc.mean(0))
    model.sd.copy_(mc.std(0, unbiased=False).clamp_min(1e-6))
    values = (mc.float() - model.mu) / model.sd
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    anneal = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, UPDATES-1, eta_min=1e-4)
    history, validation_s = [], 0.
    best = float("inf")
    model.train()
    for step, rows in enumerate(draws.view(UPDATES, BATCH), 1):
        loss = _actor_loss(model, tuple(v.index_select(0, rows) for v in x), target[rows % n])
        j = torch.randint(len(mc), (BATCH,))
        mean, _ = model.values(local[j], clock[j])
        loss = loss + F.mse_loss(mean, values[j])
        _step(loss, optimizer, model)
        if step < UPDATES:
            anneal.step()
        if step % VALIDATE_EVERY == 0 or step == UPDATES:
            start = perf_counter()
            result = _validate(model, name)
            history.append(dict(step=step, **result))
            if result["validation"] < best:
                best, selected = result["validation"], step
                saved = deepcopy(model.state_dict())
            validation_s += perf_counter() - start
            model.train()
    # Freeze the best checkpoint of this iteration as the next continuation.
    model.load_state_dict(saved)
    validation_totals = {key: sum(row[key] for row in history) for key in (
        "validation_episodes", "validation_vehicle_seconds", "validation_decision_steps")}
    return dict(steps=UPDATES, loss=float(loss.detach()), sd_delta=scale.tolist(),
                buffer_states=n, sampling_weights=recency, critic_examples=len(mc),
                validation=best, best_step=selected, validation_history=history,
                validation_s=validation_s, **validation_totals)


def _validate(model, name):
    scores, seconds, steps = [], 0., 0
    masks = (False, True) if name == "ArchB_drop" else (name != "ArchB_L0",)
    for day, cell in VALIDATION:
        tape = make_tape(day, cell)
        for live in masks:
            sim = AccountingSimulator(tape)
            scores.append(sim.run(Actor(sim.tracker, model.eval(), live))["Y_core"])
            seconds += sim.bus_seconds
            steps += len(sim.log)
    return dict(validation=float(np.mean(scores)), validation_episodes=len(scores),
                validation_vehicle_seconds=seconds, validation_decision_steps=steps)


def _train(job):
    seed, name = job
    start = perf_counter()
    _setup(seed)
    model = ResidualQ(use_quad_prior=name != "ArchB_plain")
    best = float("inf")
    iterations, buffer, base = [], [], []
    for iteration, jobs in enumerate(schedule(), 1):
        tic = perf_counter()
        states, deltas, records, resources = [], [], [], []
        for day in jobs:
            rows, costs, log, mc, stats = _collect(model, name, seed, day, iteration)
            states.extend(rows)
            deltas.extend(costs)
            records.extend(log)
            base.append(mc)
            resources.append(stats)
        collected = perf_counter()
        buffer.append((states, stationary_targets(deltas, [r["bg_ratio"] for r in records])))
        totals = {k: sum(r[k] for r in resources) for k in (
            "base_episodes", "fork_states", "suffixes", "base_vehicle_seconds", "base_decision_steps",
            "suffix_vehicle_seconds", "suffix_decision_steps", "equivalent_episodes", "live_states")}
        for k in ("vehicle_seconds", "decision_steps"):
            totals[k] = totals["base_" + k] + totals["suffix_" + k]
        record = dict(iteration=iteration, days=[day for day, _ in jobs], resources=resources,
                      rollout_s=collected-tic, **totals,
                      **_ledger(seed, name, iteration, states, deltas, records))
        fit_start = perf_counter()
        record.update(_fit(model, buffer, base, name))
        record["fit_s"] = perf_counter() - fit_start - record["validation_s"]
        if record["validation"] < best:
            best, selected = record["validation"], iteration
            weights = deepcopy(model.state_dict())
        record["wall_s"] = perf_counter() - tic
        iterations.append(record)
        print(f"{seed} {name} iteration {iteration} step {record['best_step']} "
              f"validation={record['validation']:.4f}",
              flush=True)
    model.load_state_dict(weights)
    checkpoint = _checkpoint(model, ARTIFACTS / f"{seed}_{name}.pt")
    return dict(arm=name, normalization=[model.mu.tolist(), model.sd.tolist()],
                best_iteration=selected, best_step=iterations[selected-1]["best_step"],
                validation=best, checkpoint=checkpoint,
                iterations=iterations, wall_s=perf_counter()-start)


def train_branches(training, workers):
    """Fit each seed and continuation independently. Only merge frozen results."""
    jobs = [(t["seed"], name) for t in training for name in ARMS]
    with ProcessPoolExecutor(max_workers=min(12, workers, len(jobs))) as pool:
        results = dict(zip(jobs, pool.map(_train, jobs)))
    for t in training:
        t["arch_b"] = [results[t["seed"], name] for name in ARMS]
        t["checkpoints"].update({r["arm"]: r["checkpoint"] for r in t["arch_b"]})

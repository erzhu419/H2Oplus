"""Lower-expectile continuation offline and cumulative online trajectory replay."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from bus_h2o.network_b.fast_sim import FastSimulator
from .model import Actor, ResidualQ, predict, tensor_batch
from .offline_data import collect, load_archive
from .protocol import GRID, OFFLINE, ONLINE, VALIDATION, make_tape, own_skip6

ARTIFACTS = Path(__file__).with_name("diagnostics") / "artifacts"
WARM = ("RL0_hybrid", "RL1_hybrid", "RL1_hybrid_plain", "RL_drop")
COLD = ("RL1_online24", "RL1_scratch72")
STUDENT = "BC_MPC_student"
RESTRICTED_STUDENT = "BC_MPC_student_L0"
STUDENTS = (STUDENT, RESTRICTED_STUDENT)
ALPHAS = (0.01, 0.05)
OFFLINE_STEPS, BATCH, ONLINE_STEPS = 10000, 256, 150
STUDENT_EVERY = 2000
REFRESH = 500
IQL_TAU = .25


def returns(costs, dt, continuation, horizon=600.):
    """Physical-time trace and undiscounted MC on one complete direction."""
    mc = np.cumsum(costs[::-1], axis=0)[::-1]
    trace = costs.copy()
    decay = np.exp(-np.asarray(dt) / horizon)
    for k in range(len(trace)-2, -1, -1):
        trace[k] += (1 - decay[k]) * continuation[k+1] + decay[k] * trace[k+1]
    return trace, mc


def normalization(trajectories):
    mc = np.concatenate([np.cumsum(t.costs[::-1], axis=0) for t in trajectories])
    return mc.mean(0).tolist(), mc.std(0).clip(1e-6).tolist()


def behavior_targets(q, probs, costs, terminal, normalizer):
    """Legacy behavior-policy reference for the normalization test only."""
    mu, sd = map(torch.as_tensor, normalizer)
    future = (q * probs.unsqueeze(-1)).sum(1).roll(-1, 0)
    future[terminal] = -mu / sd
    return costs / sd + future


def conservative(q, actions, menu, tau=1.):
    costs = q.masked_fill((menu < 0).unsqueeze(-1), torch.inf)
    data = q[torch.arange(len(actions)), actions]
    return (tau * torch.logsumexp(-costs / tau, 1) + data).mean()


def expectile_loss(prediction, target, tau=IQL_TAU):
    residual = target - prediction
    return (torch.where(residual >= 0, tau, 1 - tau) * residual.square()).mean()


def _step(loss, optimizer, model, *, clip=True):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if clip:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()


def _live(name):
    return name not in ("RL0_hybrid", RESTRICTED_STUDENT, "ArchB_L0")


def _score(model, name):
    masks = (False, True) if name in ("RL_drop", "ArchB_drop") else (_live(name),)
    values = []
    for day, cell in VALIDATION:
        tape = make_tape(day, cell)
        for live in masks:
            sim = FastSimulator(tape, forecast_mode="link_one")
            policy = own_skip6 if model is None else Actor(sim.tracker, model, live)
            values.append(sim.run(policy)["Y_core"])
    return float(np.mean(values))


def _checkpoint(model, path):
    # Include the cold-start fallback so reloads reproduce batch zero exactly.
    buf = BytesIO()
    torch.save(dict(quad=model.use_quad_prior, reference_only=model.reference_only,
                    weights=model.state_dict()), buf)
    path.write_bytes(buf.getvalue())
    return dict(file=path.name, sha256=sha256(buf.getvalue()).hexdigest())


def _load(checkpoint):
    content = (ARTIFACTS / checkpoint["file"]).read_bytes()
    if sha256(content).hexdigest() != checkpoint["sha256"]:
        raise ValueError("checkpoint digest mismatch")
    saved = torch.load(BytesIO(content), map_location="cpu", weights_only=True)
    model = ResidualQ(saved["quad"])
    model.load_state_dict(saved["weights"])
    model.reference_only = saved["reference_only"]
    return model.eval()


def load_policies(training):
    policies = {}
    for arm, record in training["checkpoints"].items():
        model = _load(record)
        if arm in ("RL_drop", "ArchB_drop"):
            policies[arm + "_L0"] = model, False
            policies[arm + "_L1"] = model, True
        else:
            policies[arm] = model, _live(arm)
    return policies


def _setup(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def _new_model(name, norm):
    model = ResidualQ(name != "RL1_hybrid_plain")
    model.mu.copy_(torch.as_tensor(norm[0]))
    model.sd.copy_(torch.as_tensor(norm[1]))
    return model


def _one_step(costs, values):
    """The final cost includes the tail. Never bootstrap across a direction."""
    result = costs.copy()
    result[:-1] += values[1:]
    return result


@torch.no_grad()
def _physical_targets(model, x, trajectories, *, new_start=None):
    """Freeze all targets in physical units before drawing any minibatches.

    The critic uses mask-independent local information. In the offline
    dropout table both masks therefore share exactly the same baseline.
    new_start is the first newly collected trajectory, or None offline.
    """
    n = sum(len(t.actions) for t in trajectories)
    mean, lower = model.values(x[0][:n], x[4][:n])
    mu, sd = model.mu.numpy(), model.sd.numpy()
    baseline, expectile = [(v.numpy() * sd + mu) for v in (mean, lower)]
    traces, means, advantages = [], [], []
    offset = 0
    for i, t in enumerate(trajectories):
        rows = slice(offset, offset + len(t.actions))
        # Center on the same value function used for continuation. Otherwise
        # an expectile-minus-mean gap shifts even the reference action target.
        continuation = baseline if new_start is not None and i >= new_start else expectile
        if new_start is not None and i < new_start:
            # Old actions were collected by an earlier policy. Rebootstrap
            # each next state with today's values, dropping the stale suffix.
            trace = _one_step(t.costs, continuation[rows])
            target_mean = _one_step(t.costs, baseline[rows])
        else:
            trace, target_mean = returns(t.costs, t.dt, continuation[rows])
        traces.append(trace)
        means.append(target_mean)
        advantages.append(trace - continuation[rows])
        offset = rows.stop
    return np.concatenate(means), np.concatenate(traces), np.concatenate(advantages)


def _targets(model, x, trajectories, *, new_start=None):
    means, trace, advantage = _physical_targets(model, x, trajectories, new_start=new_start)
    mu, sd = model.mu.numpy(), model.sd.numpy()
    scale = advantage.std(axis=0).clip(1e-6)
    model.sd_A.copy_(torch.from_numpy(scale))
    return tuple(torch.as_tensor(v, dtype=torch.float32) for v in
                 ((means-mu)/sd, (trace-mu)/sd, advantage/scale))


@torch.no_grad()
def _reference_check(model, x, trajectories, *, new_start=None):
    """Core target minus the exact zero prediction in s/pax, before scaling."""
    if not trajectories:
        return dict(n_reference=0, reference_mean=None, reference_mismatched_mean=None)
    _, trace, advantage = _physical_targets(model, x, trajectories, new_start=new_start)
    n = len(trace)
    reference = x[-1][:n].numpy() == np.concatenate([t.actions for t in trajectories])
    # Compare the former subtraction with identical rows, traces and weights.
    mean, _ = model.values(x[0][:n], x[4][:n])
    baseline = (mean * model.sd + model.mu)[:, 0].numpy()
    mismatched = trace[:, 0] - baseline
    return dict(n_reference=int(reference.sum()),
                reference_mean=float(advantage[reference, 0].mean()) if reference.any() else None,
                reference_mismatched_mean=float(mismatched[reference].mean()) if reference.any() else None)


def _student_logits(model, inputs):
    local, vehicles, valid, phi, _, menu, ref = inputs
    d = model.advantages(local, vehicles, valid, phi, ref)
    return (-d[:, :, 0]).masked_fill(menu < 0, -torch.inf)


@torch.no_grad()
def _student_metrics(model, x, actions):
    """Score the full teacher archive at the final update, before checkpoint selection."""
    logits = torch.cat([_student_logits(model, tuple(v[i:i+BATCH] for v in x))
                        for i in range(0, len(actions), BATCH)])
    # The centered reference logit is exactly zero. Match the actor's tie break.
    best, predicted = logits.max(1)
    predicted = torch.where(best == 0., x[-1], predicted)
    holds = x[-2][torch.arange(len(actions)), predicted]
    commands, counts = holds.unique(return_counts=True)
    histogram = {str(a): 0 for a in GRID}
    histogram.update({str(int(a)): int(n) for a, n in zip(commands, counts)})
    return dict(ce=float(F.cross_entropy(logits, actions)),
                train_acc=int((predicted == actions).sum()) / len(actions),
                train_command_counts=histogram)


def _loss(model, inputs, chosen, targets, j, alpha=None):
    if targets is None:
        return F.cross_entropy(_student_logits(model, inputs), chosen)
    local, vehicles, valid, phi, clock, menu, ref = inputs
    d = model.advantages(local, vehicles, valid, phi, ref)
    mean, lower = model.values(local, clock)
    y_mean, y_lower, y_adv = targets
    value_loss = F.mse_loss(mean, y_mean[j]) + expectile_loss(lower, y_lower[j])
    policy_loss = F.mse_loss(d[torch.arange(len(j)), chosen], y_adv[j])
    if alpha is not None:
        policy_loss = policy_loss + alpha * conservative(d, chosen, menu)
    return value_loss + policy_loss


def _training_archive(path):
    data = load_archive(path)
    if tuple(t.day for t in data) != tuple(day for day, _ in OFFLINE for _ in range(2)):
        raise ValueError("Unexpected offline training days")
    return data


def _offline(job):
    name, seed, alpha, archive, norm = job
    start = perf_counter()
    _setup(seed)
    model = _new_model(name, norm)
    student = name in STUDENTS
    if student:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, OFFLINE_STEPS - 1), eta_min=1e-4)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    data = _training_archive(archive)
    actions = torch.from_numpy(np.concatenate([t.actions for t in data]))
    pairs = [p for t in data for p in t.observations]
    channels = (0, 1) if name == "RL_drop" else (int(_live(name)),)
    x = tensor_batch([p[mask] for mask in channels for p in pairs])
    validation_history = []
    validation_s = 0.
    best = float("inf")
    targets = None
    for step in range(OFFLINE_STEPS):
        if not student and step % REFRESH == 0:
            targets = _targets(model, x, data)
        j = torch.randint(len(actions), (BATCH,))
        row = j if len(channels) == 1 else j + len(actions) * torch.randint(2, (BATCH,))
        inputs = tuple(v.index_select(0, row) for v in x)
        loss = _loss(model, inputs, actions[j], targets, j, alpha)
        _step(loss, optimizer, model, clip=not student)
        if student:
            if (step + 1) % STUDENT_EVERY == 0 or step + 1 == OFFLINE_STEPS:
                tic = perf_counter()
                score = _score(model, name)
                validation_s += perf_counter() - tic
                validation_history.append(dict(step=step+1, validation=score,
                                               lr=optimizer.param_groups[0]["lr"]))
                if score < best:
                    best, best_step, weights = score, step+1, deepcopy(model.state_dict())
            if step + 1 < OFFLINE_STEPS:
                schedule.step()
    elapsed = perf_counter() - start - validation_s
    if student:
        metrics = _student_metrics(model, x, actions)
        model.load_state_dict(weights)
        score = best
        details = dict(validation_history=validation_history, best_step=best_step,
                       validation_s=validation_s, **metrics)
    else:
        score = _score(model, name)
        details = _reference_check(model, x, data)
    checkpoint = _checkpoint(model, ARTIFACTS / f"{seed}_{name}_pre_{alpha}.pt")
    print(f"{seed} {name} alpha={alpha} validation={score:.4f} in {elapsed:.1f}s", flush=True)
    return dict(arm=name, alpha=alpha, validation=score, train_s=elapsed, steps=OFFLINE_STEPS,
                sd_A=None if student else model.sd_A.tolist(), wall_s=perf_counter()-start,
                checkpoint=checkpoint, loss=float(loss.detach()), **details)


def exploratory(greedy, n, epsilon):
    probs = np.full(n, epsilon / n)
    probs[greedy] += 1 - epsilon
    return probs


def _rollout(model, name, rng, day, cell, eps):
    # Keep the realized observation mask as part of the behavior history.
    masks = {"EB": [], "WB": []}

    def policy(obs, pair, menu):
        live = int(rng.integers(2)) if name == "RL_drop" else int(_live(name))
        masks[obs["line"][-2:]].append(live)
        if model is None:
            greedy = menu.index(own_skip6(obs))
        else:
            greedy, _ = predict(model, pair[live], scores_only=True)
        probs = exploratory(greedy, len(menu), eps)
        return int(rng.choice(menu, p=probs)), probs

    logs = collect(make_tape(day, cell), policy)
    return [(t, masks[t.direction]) for t in logs]


def _online(job):
    name, seed, warm, norm = job
    start = perf_counter()
    _setup(seed)
    model = _load(warm).train() if warm else _new_model(name, norm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    schedule = OFFLINE + ONLINE if name == "RL1_scratch72" else ONLINE
    rng = np.random.default_rng(seed)
    history, ledger, replay = [], [], []
    # A cold model has random action scores until its first online fit.
    initial_policy = None if name in COLD else model
    initial = best = _score(initial_policy, name)
    best_batch, best_start, best_end, weights = 0, 0, 0, deepcopy(model.state_dict())
    x = None
    for batch, eps in enumerate(np.linspace(.10, .02, len(schedule)//4)):
        tic = perf_counter()
        logs = []
        policy = initial_policy if batch == 0 else model
        for day, cell in schedule[4*batch:4*batch+4]:
            logs.extend(_rollout(policy, name, rng, day, cell, eps))
        collected = perf_counter()
        new = tensor_batch([pair[m] for t, masks in logs for pair, m in zip(t.observations, masks)])
        new_start = len(replay)
        offset = 0
        for t, masks in logs:
            size = len(t.actions)
            menus = new[-2][offset:offset+size].numpy()
            ledger.append(np.column_stack((np.full(size, t.day), np.full(size, t.direction == "WB"),
                                           t.dt, masks, menus, t.actions, t.probs, t.costs)))
            offset += size
            replay.append(t)
        x = new if x is None else tuple(torch.cat(pair) for pair in zip(x, new))
        actions = torch.from_numpy(np.concatenate([t.actions for t in replay]))
        targets = _targets(model, x, replay, new_start=new_start)
        for _ in range(ONLINE_STEPS):
            j = torch.randint(len(actions), (BATCH,))
            inputs = tuple(v.index_select(0, j) for v in x)
            loss = _loss(model, inputs, actions[j], targets, j)
            _step(loss, optimizer, model)
        trained = perf_counter()
        score = _score(model, name)
        if score < best:
            best, best_batch, weights = score, batch+1, deepcopy(model.state_dict())
            best_start, best_end = new_start, len(replay)
        history.append(dict(batch=batch+1, eps=float(eps), validation=score, decisions=offset,
                            replay_decisions=len(actions), sd_A=model.sd_A.tolist(),
                            rollout_s=collected-tic, train_s=trained-collected, loss=float(loss.detach()),
                            validation_s=perf_counter()-trained, days=[t.day for t, _ in logs[::2]],
                            active_bus_hours=sum(float(t.total[3]) for t, _ in logs)))
        print(f"{seed} {name} batch {batch+1} validation={score:.4f}", flush=True)
    model.load_state_dict(weights)
    model.reference_only = name in COLD and best_batch == 0
    reference = _reference_check(model, x, replay[:best_end], new_start=best_start)
    ckpt = _checkpoint(model, ARTIFACTS / f"{seed}_{name}.pt")
    path = ARTIFACTS / f"{seed}_{name}_online.npz"
    rows = np.concatenate(ledger)
    np.savez_compressed(path, day=rows[:, 0], westbound=rows[:, 1], dt=rows[:, 2],
                        live=rows[:, 3], menu=rows[:, 4:11], action_index=rows[:, 11],
                        probs=rows[:, 12:19], costs=rows[:, 19:])
    executed = rows[np.arange(len(rows)), 4+rows[:, 11].astype(int)]
    return dict(arm=name, checkpoint=ckpt, best_batch=best_batch, validation=best, batches=history,
                initial_validation=initial, reference_only=model.reference_only,
                steps=ONLINE_STEPS*len(history), wall_s=perf_counter()-start, decisions=len(rows),
                unique_actions=len(np.unique(executed)), ledger=path.name,
                ledger_sha256=sha256(path.read_bytes()).hexdigest(), **reference)


def train_replicates(seeds, workers):
    """Schedule independent fits in one bounded pool, with no evaluation input."""
    start = perf_counter()
    offline = ARTIFACTS / "offline_42.npz"
    norm = normalization(_training_archive(offline))
    cold, pre, warm, selected = {}, {}, {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for seed in seeds:
            cold[seed] = [pool.submit(_online, (a, seed, None, norm)) for a in reversed(COLD)]
            jobs = [(name, seed, a, offline, norm) for name in WARM for a in ALPHAS]
            jobs.append((STUDENT, seed, None, ARTIFACTS / "teacher.npz", norm))
            jobs.append((RESTRICTED_STUDENT, seed, None, ARTIFACTS / "teacher_L0.npz", norm))
            pre[seed] = [pool.submit(_offline, job) for job in jobs]
        for seed in seeds:
            results = [f.result() for f in pre[seed]]
            selected[seed] = {
                name: min((r for r in results if r["arm"] == name), key=lambda r: r["validation"])
                for name in (*WARM, *STUDENTS)}
            warm[seed] = [pool.submit(_online, (a, seed, selected[seed][a]["checkpoint"], norm))
                          for a in WARM]
        for seed in seeds:
            winners = selected[seed]
            online = [f.result() for f in warm[seed] + cold[seed]]
            checkpoints = {r["arm"]: r["checkpoint"] for r in online}
            checkpoints["RL1_offline_only"] = winners["RL1_hybrid"]["checkpoint"]
            checkpoints.update({a: winners[a]["checkpoint"] for a in STUDENTS})
            yield dict(seed=seed, normalization=norm, offline=[f.result() for f in pre[seed]],
                       online=online, checkpoints=checkpoints,
                       selected_alpha={a: winners[a]["alpha"] for a in WARM},
                       wall_s=perf_counter()-start)


def train(seed, workers=10):
    """Fit a single training seed with the same schedule as the replicated design."""
    result, = train_replicates([seed], workers)
    return result

"""Cost learning with a behavior continuation offline and frozen physical-time batches online."""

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
from .protocol import OFFLINE, ONLINE, VALIDATION, make_tape

ARTIFACTS = Path(__file__).with_name("diagnostics") / "artifacts"
WARM = ("RL0_hybrid", "RL1_hybrid", "RL1_hybrid_plain", "RL_drop")
COLD = ("RL1_online24", "RL1_scratch72")
STUDENT = "BC_MPC_student"
ALPHAS = (0.05, 0.2)
OFFLINE_STEPS, BATCH, ONLINE_STEPS = 10000, 256, 500


def returns(costs, dt, expected_q, horizon=600.):
    """One complete direction only. expected_q[k] is under the logged mixture at k."""
    mc = np.cumsum(costs[::-1], axis=0)[::-1]
    trace = costs.copy()
    decay = np.exp(-np.asarray(dt) / horizon)
    for k in range(len(trace)-2, -1, -1):
        trace[k] += (1 - decay[k]) * expected_q[k+1] + decay[k] * trace[k+1]
    return trace, mc


def normalization(trajectories):
    mc = np.concatenate([np.cumsum(t.costs[::-1], axis=0) for t in trajectories])
    return mc.mean(0).tolist(), mc.std(0).clip(1e-6).tolist()


def behavior_targets(q, probs, costs, terminal, normalizer):
    """One-step fitted cost target with no wraparound at direction boundaries."""
    mu, sd = map(torch.as_tensor, normalizer)
    future = (q * probs.unsqueeze(-1)).sum(1).roll(-1, 0)
    future[terminal] = -mu / sd
    return costs / sd + future


def conservative(q, actions, menu, tau=1.):
    costs = q.masked_fill((menu < 0).unsqueeze(-1), torch.inf)
    data = q[torch.arange(len(actions)), actions]
    return (tau * torch.logsumexp(-costs / tau, 1) + data).mean()


def _opt(model):
    return torch.optim.Adam(model.parameters(), lr=3e-4)


def _step(loss, optimizer):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def _score(model, name):
    masks = (False, True) if name == "RL_drop" else (name != "RL0_hybrid",)
    values = []
    for day, cell in VALIDATION:
        tape = make_tape(day, cell)
        for live in masks:
            sim = FastSimulator(tape, forecast_mode="link_one")
            values.append(sim.run(Actor(sim.tracker, model, live))["Y_core"])
    return float(np.mean(values))


def _checkpoint(model, path):
    # Save only numeric weights and architecture choice, without optimizer state.
    buf = BytesIO()
    torch.save(dict(quad=model.use_quad_prior, weights=model.state_dict()), buf)
    path.write_bytes(buf.getvalue())
    return dict(file=path.name, sha256=sha256(buf.getvalue()).hexdigest())


def _load(checkpoint):
    content = (ARTIFACTS / checkpoint["file"]).read_bytes()
    if sha256(content).hexdigest() != checkpoint["sha256"]:
        raise ValueError("checkpoint digest mismatch")
    saved = torch.load(BytesIO(content), map_location="cpu", weights_only=True)
    model = ResidualQ(saved["quad"])
    model.load_state_dict(saved["weights"])
    return model.eval()


def load_policies(training):
    policies = {}
    for arm, record in training["checkpoints"].items():
        model = _load(record)
        if arm == "RL_drop":
            policies["RL_drop_L0"] = model, False
            policies["RL_drop_L1"] = model, True
        else:
            policies[arm] = model, arm != "RL0_hybrid"
    return policies


def _setup(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


@torch.no_grad()
def _frozen_q(model, x):
    return torch.cat([model(*(v[j:j+1024] for v in x)) for j in range(0, len(x[0]), 1024)])


def _offline(job):
    name, seed, alpha, archive, norm = job
    start = perf_counter()
    _setup(seed)
    model = ResidualQ(name != "RL1_hybrid_plain")
    optimizer = _opt(model)
    data = load_archive(archive)
    actions = torch.from_numpy(np.concatenate([t.actions for t in data]))
    probs = torch.tensor(np.concatenate([t.probs for t in data]), dtype=torch.float32)
    costs = torch.tensor(np.concatenate([t.costs for t in data]), dtype=torch.float32)
    terminal = torch.zeros(len(costs), dtype=torch.bool)
    terminal[np.cumsum([len(t.actions) for t in data])-1] = True
    pairs = [p for t in data for p in t.observations]
    channels = (0, 1) if name == "RL_drop" else (int(name != "RL0_hybrid"),)
    x = tensor_batch([p[mask] for mask in channels for p in pairs])
    idx = torch.arange(BATCH)
    student = name == STUDENT
    for step in range(OFFLINE_STEPS):
        if not student and step % 250 == 0:
            # Freeze the whole table for 250 updates. Dropout continuation
            # integrates over both masks, independent at each next decision.
            frozen = _frozen_q(model, x).view(len(channels), len(costs), 7, 4).mean(0)
            target = behavior_targets(frozen, probs, costs, terminal, norm)
        j = torch.randint(len(actions), (BATCH,))
        row = j if len(channels) == 1 else j + len(actions) * torch.randint(2, (BATCH,))
        inputs = tuple(v.index_select(0, row) for v in x)
        q = model(*inputs)
        if student:
            logits = (-q[:, :, 0]).masked_fill(inputs[-2] < 0, -torch.inf)
            loss = F.cross_entropy(logits, actions[j])
        else:
            loss = F.mse_loss(q[idx, actions[j]], target[j])
            loss = loss + alpha * conservative(q, actions[j], inputs[-2])
        _step(loss, optimizer)
    elapsed = perf_counter() - start
    score = _score(model, name)
    checkpoint = _checkpoint(model, ARTIFACTS / f"{seed}_{name}_pre_{alpha}.pt")
    print(f"{seed} {name} alpha={alpha} validation={score:.4f} in {elapsed:.1f}s", flush=True)
    return dict(arm=name, alpha=alpha, validation=score, train_s=elapsed, steps=OFFLINE_STEPS,
                wall_s=perf_counter()-start, checkpoint=checkpoint, loss=float(loss.detach()))


def exploratory(greedy, n, epsilon):
    probs = np.full(n, epsilon / n)
    probs[greedy] += 1 - epsilon
    return probs


def _rollout(model, name, rng, day, cell, eps):
    # Keep the realized observation mask as part of the behavior history.
    masks = {"EB": [], "WB": []}

    def policy(obs, pair, menu):
        live = int(rng.integers(2)) if name == "RL_drop" else int(name != "RL0_hybrid")
        masks[obs["line"][-2:]].append(live)
        greedy, _ = predict(model, pair[live])
        probs = exploratory(greedy, len(menu), eps)
        return int(rng.choice(menu, p=probs)), probs

    logs = collect(make_tape(day, cell), policy)
    return [(t, masks[t.direction]) for t in logs]


def _online(job):
    name, seed, warm, norm = job
    start = perf_counter()
    _setup(seed)
    model = _load(warm) if warm else ResidualQ()
    optimizer = _opt(model)
    schedule = OFFLINE + ONLINE if name == "RL1_scratch72" else ONLINE
    rng = np.random.default_rng(seed)
    mu, sd = map(np.asarray, norm)
    history, ledger = [], []
    best = float("inf")
    idx = torch.arange(BATCH)
    for batch, eps in enumerate(np.linspace(.10, .02, len(schedule)//4)):
        tic = perf_counter()
        logs = []
        for day, cell in schedule[4*batch:4*batch+4]:
            logs.extend(_rollout(model, name, rng, day, cell, eps))
        collected = perf_counter()
        x = tensor_batch([pair[m] for t, masks in logs for pair, m in zip(t.observations, masks)])
        q = _frozen_q(model, x).numpy() * sd + mu
        targets, mc, offset = [], [], 0
        for t, masks in logs:
            size = len(t.actions)
            expected = (q[offset:offset+size] * t.probs[:, :, None]).sum(axis=1)
            trace, full = returns(t.costs, t.dt, expected)
            targets.append((trace-mu)/sd)
            mc.append((full-mu)/sd)
            menus = x[-2][offset:offset+size].numpy()
            ledger.append(np.column_stack((np.full(size, t.day), np.full(size, t.direction == "WB"),
                                           t.dt, masks, menus, t.actions, t.probs, t.costs)))
            offset += size
        y, full = [torch.tensor(np.concatenate(v), dtype=torch.float32) for v in (targets, mc)]
        actions = torch.from_numpy(np.concatenate([t.actions for t, _ in logs]))
        for _ in range(ONLINE_STEPS):
            j = torch.randint(len(actions), (BATCH,))
            pred = model(*(v.index_select(0, j) for v in x))[idx, actions[j]]
            loss = .75 * F.mse_loss(pred, y[j]) + .25 * F.mse_loss(pred, full[j])
            _step(loss, optimizer)
        trained = perf_counter()
        score = _score(model, name)
        if score < best:
            best, best_batch, weights = score, batch+1, deepcopy(model.state_dict())
        history.append(dict(batch=batch+1, eps=float(eps), validation=score, decisions=len(actions),
                            rollout_s=collected-tic, train_s=trained-collected, loss=float(loss.detach()),
                            validation_s=perf_counter()-trained, days=[t.day for t, _ in logs[::2]],
                            active_bus_hours=sum(float(t.total[3]) for t, _ in logs)))
        print(f"{seed} {name} batch {batch+1} validation={score:.4f}", flush=True)
    model.load_state_dict(weights)
    ckpt = _checkpoint(model, ARTIFACTS / f"{seed}_{name}.pt")
    path = ARTIFACTS / f"{seed}_{name}_online.npz"
    rows = np.concatenate(ledger)
    np.savez_compressed(path, day=rows[:, 0], westbound=rows[:, 1], dt=rows[:, 2],
                        live=rows[:, 3], menu=rows[:, 4:11], action_index=rows[:, 11],
                        probs=rows[:, 12:19], costs=rows[:, 19:])
    executed = rows[np.arange(len(rows)), 4+rows[:, 11].astype(int)]
    return dict(arm=name, checkpoint=ckpt, best_batch=best_batch, validation=best, batches=history,
                steps=ONLINE_STEPS*len(history), wall_s=perf_counter()-start, decisions=len(rows),
                unique_actions=len(np.unique(executed)), ledger=path.name,
                ledger_sha256=sha256(path.read_bytes()).hexdigest())


def train(seed, workers=10):
    """All candidates receive the same budget. Only validation welfare selects winners."""
    start = perf_counter()
    offline, teacher = ARTIFACTS / "offline_42.npz", ARTIFACTS / "teacher.npz"
    norm = normalization(load_archive(offline))
    jobs = [(name, seed, a, offline, norm) for name in WARM for a in ALPHAS]
    jobs.append((STUDENT, seed, None, teacher, norm))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cold = [pool.submit(_online, (arm, seed, None, norm)) for arm in reversed(COLD)]
        pre = list(pool.map(_offline, jobs))
        selected = {name: min((r for r in pre if r["arm"] == name), key=lambda r: r["validation"])
                    for name in (*WARM, STUDENT)}
        online = list(pool.map(_online, [(a, seed, selected[a]["checkpoint"], norm) for a in WARM]))
        online.extend(f.result() for f in cold)
    checkpoints = {r["arm"]: r["checkpoint"] for r in online}
    checkpoints.update(RL1_offline_only=selected["RL1_hybrid"]["checkpoint"],
                       BC_MPC_student=selected[STUDENT]["checkpoint"])
    return dict(seed=seed, normalization=norm, offline=pre, online=online, checkpoints=checkpoints,
                selected_alpha={a: selected[a]["alpha"] for a in WARM}, wall_s=perf_counter()-start)

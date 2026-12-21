"""Train the additional Phase 3 students without any development or donor tapes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json

import numpy as np
import torch
from torch.nn import functional as F

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b_pilot1c.features import Encoder
from bus_h2o.network_b_pilot1c.model import Actor, ResidualQ, tensor_batch
from bus_h2o.network_b_pilot1c.offline_data import ARTIFACTS as PILOT, FIELDS
from bus_h2o.network_b_pilot1c.opponents import make_policy
from bus_h2o.network_b_pilot1c.protocol import CONTROL_STOPS
from bus_h2o.network_b_pilot1c.trainer import _student_logits

from .protocol_p3 import ARTIFACTS, LAYOUTS, OFFLINE_P3, VAL_P3, make_tape_p3

BC = ("BC_insupport_L0", "BC_insupport_L1", "BC_drop_insupport")
TREES = ("GBDT_MPC_student_L0", "GBDT_MPC_student_L1")
STEPS = (1500, 3000)
ROUNDS = (20, 50)


def _teach(job):
    day_cell, layout, live = job
    if day_cell not in OFFLINE_P3:
        raise ValueError("teacher training requires an assigned offline day")
    tape = make_tape_p3(*day_cell, layout=layout)
    sim = FastSimulator(tape, forecast_mode="link_one")
    choose = make_policy(("L0", "L")[live] + "_MPC_matched", sim.tracker, {"matched": 4})
    encoder = Encoder(sim.tracker)
    rows, labels = [], []

    def record(obs):
        hold = choose(obs)
        if obs["stop_index"] in CONTROL_STOPS:
            pair = (encoder(obs, False), encoder(obs, True))
            labels.append(pair[live][-2].tolist().index(hold))
            rows.append(pair)
        return hold

    sim.run(record)
    return [np.asarray(v) for v in zip(*(row for pair in rows for row in pair))] + [np.asarray(labels)]


def collect(workers):
    """One causal rollout of each matching teacher on every layout and training day."""
    with ProcessPoolExecutor(workers) as pool:
        for live in range(2):
            data = list(pool.map(_teach, product(OFFLINE_P3, LAYOUTS, [live])))
            fields = [np.concatenate(v) for v in zip(*data)]
            arrays = {key: a.reshape((-1, 2) + a.shape[1:]) for key, a in zip(FIELDS, fields)}
            np.savez(ARTIFACTS / f"layouts{live}.npz", **arrays, actions=fields[-1],
                     days=[d for d, _ in OFFLINE_P3], layouts=list(LAYOUTS))
            print("Archived teacher", live, len(fields[-1]), flush=True)


def _fit_bc(name):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    live = int(name != BC[0])
    with np.load(ARTIFACTS / f"layouts{live}.npz") as data:
        if list(data["days"]) != [d for d, _ in OFFLINE_P3] or list(data["layouts"]) != list(LAYOUTS):
            raise ValueError("unsupported layouts or days")
        inputs = [torch.from_numpy(data[k]) for k in FIELDS]
        labels = torch.from_numpy(data["actions"])
    model = ResidualQ()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS[-1], eta_min=.0001)
    for step in range(1, STEPS[-1] + 1):
        idx = torch.randint(len(labels), (256,))
        mask = torch.randint(2, (256,)) if name == BC[2] else live
        logits = _student_logits(model, [x[idx, mask] for x in inputs])
        loss = F.cross_entropy(logits, labels[idx])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        decay.step()
        if step in STEPS:
            torch.save(model.state_dict(), ARTIFACTS / f"{name}_{step}.pt")
    return len(labels)


def tabular(local, vehicles, valid, phi):
    """Same mapping for a batch or a single row. Keep the nearest selected token per quota."""
    parts = [local]
    for block in (slice(0, 4), slice(4, 8)):
        x, ok = vehicles[..., block, :], valid[..., block]
        parts.extend((ok.sum(-1, keepdims=True), x[..., 0, :],
                      (x * ok[..., None]).sum(-2), np.where(ok, x[..., 0], 10.).min(-1, keepdims=True)))
    parts.append(phi.reshape(phi.shape[:-2] + (-1,)))
    return np.concatenate(parts, axis=-1)


class CompactTrees:
    """Vectorized batch-one traversal of bounded numeric sklearn histograms."""

    def __init__(self, arrays):
        self.__dict__.update(arrays)

    @classmethod
    def export(cls, model):
        # sklearn stores one tree per class per boosting iteration, in that order.
        trees = [t.nodes for iteration in model._predictors for t in iteration]
        features, thresholds, left, right, values, roots = [], [], [], [], [], []
        for tree in trees:
            offset = len(features)
            roots.append(offset)
            features.extend(tree["feature_idx"])
            thresholds.extend(tree["num_threshold"])
            values.extend(tree["value"])
            # A leaf stays at itself during remaining vectorized depth steps.
            for edges, key in ((left, "left"), (right, "right")):
                edges.extend(offset + np.where(tree["is_leaf"], np.arange(len(tree)), tree[key]))
        return cls(dict(feature=np.asarray(features, int), threshold=np.asarray(thresholds),
                        left=np.asarray(left, int), right=np.asarray(right, int),
                        value=np.asarray(values), roots=np.asarray(roots),
                        depth=model.max_depth, base=model._baseline_prediction.ravel(),
                        classes=model.classes_))

    def scores(self, x):
        nodes = self.roots
        for _ in range(int(self.depth)):
            nodes = np.where(x[self.feature[nodes]] <= self.threshold[nodes],
                             self.left[nodes], self.right[nodes])
        return self.base + self.value[nodes].reshape(-1, len(self.classes)).sum(0)

    def action(self, row):
        scores = self.scores(tabular(*row[:4]))
        options = row[-2][self.classes]
        return int(options[np.argmax(np.where(options >= 0, scores, -np.inf))])


class TreeActor:
    def __init__(self, tracker, model, live):
        self.encoder, self.model, self.live = Encoder(tracker), model, live

    def __call__(self, obs):
        if obs["stop_index"] not in CONTROL_STOPS:
            return 0
        return self.model.action(self.encoder(obs, self.live))


def _fit_tree(name):
    from sklearn.ensemble import HistGradientBoostingClassifier
    live = int(name == TREES[1])
    key = ("teacher_L0", "teacher")[live]
    source = PILOT / (key + ".npz")
    expected = json.loads((PILOT / "training.json").read_text())["archives"][key]
    if sha256(source.read_bytes()).hexdigest() != expected["sha256"]:
        raise ValueError("teacher archive digest mismatch")
    with np.load(source) as data:
        if list(data["day"]) != [d for d, _ in OFFLINE_P3 for _ in range(2)]:
            raise ValueError("teacher archive day mismatch")
        x = tabular(*(data[k][:, live] for k in FIELDS[:4]))
        y = data["actions"]
    model = HistGradientBoostingClassifier(max_depth=4, max_leaf_nodes=12, random_state=42,
                                           early_stopping=False, warm_start=True)
    for rounds in ROUNDS:
        model.set_params(max_iter=rounds).fit(x, y)
        compact = CompactTrees.export(model)
        np.testing.assert_allclose([compact.scores(v) for v in x[:256]],
                                   model.decision_function(x[:256]), atol=1e-10)
        np.savez(ARTIFACTS / f"{name}_{rounds}.npz", **vars(compact))
    return len(y)


def load_student(name, step, digest):
    path = ARTIFACTS / (f"{name}_{step}" + (".pt" if name in BC else ".npz"))
    if digest != sha256(path.read_bytes()).hexdigest():
        raise ValueError("Phase 3 student digest mismatch")
    if name in TREES:
        with np.load(path) as arrays:
            return CompactTrees(dict(arrays))
    model = ResidualQ()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def _validate(job):
    day_cell, layout = job
    if day_cell not in VAL_P3:
        raise ValueError("selection requires assigned Phase 3 validation day")
    tape = make_tape_p3(*day_cell, layout=layout)
    scores = {}
    for key, model in _candidates.items():
        name, step = key
        if name in TREES and layout != "coupled":
            continue
        for live in ([False, True] if name == BC[2] else [name.endswith("_L1")]):
            sim = FastSimulator(tape, forecast_mode="link_one")
            cls = TreeActor if name in TREES else Actor
            scores[name, step, live] = sim.run(cls(sim.tracker, model, live))["Y_core"]
    return scores


def fit(workers, group):
    global _candidates
    torch.set_num_threads(1)
    names, fit_one, choices, suffix = ((TREES, _fit_tree, ROUNDS, ".npz") if group == "trees"
                                       else (BC, _fit_bc, STEPS, ".pt"))
    with ProcessPoolExecutor(min(workers, len(names))) as pool:
        counts = dict(zip(names, pool.map(fit_one, names)))
    digests = {(n, k): sha256((ARTIFACTS / f"{n}_{k}{suffix}").read_bytes()).hexdigest()
               for n, k in product(names, choices)}
    _candidates = {key: load_student(*key, digest) for key, digest in digests.items()}
    layouts = ("coupled",) if names == TREES else tuple(LAYOUTS)
    with ProcessPoolExecutor(workers) as pool:
        scores = list(pool.map(_validate, product(VAL_P3, layouts)))
    result = {}
    for name in names:
        history = {k: float(np.mean([v for row in scores for (n, s, _), v in row.items()
                                     if (name, k) == (n, s)])) for k in choices}
        best = min(choices, key=history.get)
        result[name] = dict(rows=counts[name], validation_Y_core=history, layouts=layouts,
                            step=best, sha256=digests[name, best])
    (ARTIFACTS / (group + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "trees", "support"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    ARTIFACTS.mkdir(exist_ok=True, parents=True)
    if args.stage == "collect":
        collect(args.workers)
    else:
        fit(args.workers, args.stage)

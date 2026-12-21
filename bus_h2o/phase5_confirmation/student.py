"""Run the frozen BC loop in a private namespace, with every RL entry blocked."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import random
from types import FunctionType, MappingProxyType

import numpy as np
import torch

from bus_h2o.network_b_pilot1c import protocol as pilot, trainer
from .provenance import (ART, B0, B1, MANIFEST, PACKAGE, PILOT, SEEDS, WEIGHTS, canonical,
                         digest, file_sha, require, runtime, strict, verify_inputs)

ALIASES = MappingProxyType({B0: (B0, "teacher_L0.npz", False),
                            B1: ("BC_MPC_student", "teacher.npz", True)})
JOBS = tuple((s, arm) for s in SEEDS for arm in (B0, B1))
STEPS = (2000, 4000, 6000, 8000, 10000)


def guard(seed, public, internal, filename, live):
    require(type(seed) is int and (seed, public) in JOBS and type(live) is bool
            and (internal, filename, live) == ALIASES[public] and internal in trainer.STUDENTS
            and trainer._live(internal) is live and (trainer.BATCH, trainer.OFFLINE_STEPS,
            trainer.STUDENT_EVERY) == (256, 10000, 2000), "student binding")
    return PILOT / filename


def validate_menu(menu, actions):
    require(actions.dtype == np.int64 and menu.shape == (len(actions), 7)
            and np.all((0 <= actions) & (actions < 7))
            and np.all(menu[np.arange(len(actions)), actions] >= 0), "invalid chosen menu slot")


def archives():
    require([d for d, _ in pilot.OFFLINE] == list(range(11001, 11049))
            and Counter(c for _, c in pilot.OFFLINE) == Counter({c: 3 for c in pilot.CELLS})
            and [d for d, _ in pilot.VALIDATION] == list(range(11201, 11209))
            and [(d, c) for d, c in pilot.VALIDATION if c in pilot.HIGHLIGHTS]
            == [(11203, pilot.HIGHLIGHTS[1])], "assigned panels")
    for filename in ("teacher.npz", "teacher_L0.npz", "offline_42.npz"):
        with np.load(PILOT / filename, allow_pickle=False) as data:
            require(data["day"].tolist() == [d for d, _ in pilot.OFFLINE for _ in range(2)]
                    and data["direction"].tolist() == ["EB", "WB"] * 48
                    and np.diff(data["offsets"]).tolist() ==
                    [8 * (12600 // c[0]) for _, c in pilot.OFFLINE for _ in range(2)]
                    and len(data["actions"]) == 21504, "trajectory census")
            for mask in (0, 1):
                validate_menu(data["menu"][:, mask], data["actions"])
            if filename.startswith("teacher"):
                require(np.array_equal(data["probs"], np.eye(7)[data["actions"]]), "hard labels")
    norm = list(trainer.normalization(trainer._training_archive(PILOT / "offline_42.npz")))
    require(norm == strict((PILOT / "training.json").read_bytes())["training"][0]["normalization"],
            "normalization drift")
    return norm


def evaluate(model, live):
    values, actions = [], []
    for day, cell in pilot.VALIDATION:
        sim = trainer.FastSimulator(pilot.make_tape(day, cell), forecast_mode="link_one")
        actor = trainer.Actor(sim.tracker, model, live)
        commands = []

        def policy(obs):
            hold = actor(obs)
            require(hold in pilot.menu(obs), "invalid command")
            if obs["stop_index"] in pilot.CONTROL_STOPS:
                commands.append(hold)
            return hold

        values.append(sim.run(policy)["Y_core"])
        require(len(commands) == 16 * (12600 // cell[0]), "validation opportunities")
        actions.append(commands)
    return dict(episodes=values, validation=float(np.mean(values)), actions_sha256=digest(actions),
                representative=[a[:8] + a[-8:] for a in actions])


def forbidden(*args, **kwargs):
    raise AssertionError("TD or online branch reached")


def student_loop(seed, public, internal, filename, live, norm):
    archive = guard(seed, public, internal, filename, live)
    random.seed(seed)
    np.random.seed(seed)
    trainer._setup(seed)
    evaluations = []

    def score(model, name):
        require(name == internal and model.use_quad_prior and not model.reference_only,
                "unexpected actor")
        evaluations.append(evaluate(model, live))
        return evaluations[-1]["validation"]

    shapes = {}

    def save(model, path):
        require(path.parent == WEIGHTS and not path.exists(), "checkpoint collision")
        shapes.update({k: list(v.shape) for k, v in model.state_dict().items()})
        return trainer._checkpoint(model, path)

    # Reuse the actual bytecode, with no writes or monkeypatches in Pilot.
    env = dict(vars(trainer), ARTIFACTS=WEIGHTS, _score=score, _checkpoint=save,
               _targets=forbidden, _physical_targets=forbidden, _online=forbidden,
               _reference_check=forbidden, _rollout=forbidden, collect=forbidden,
               train_replicates=forbidden, print=lambda *a, **kw: None)
    loop = FunctionType(trainer._offline.__code__, env)
    result = loop((internal, seed, None, archive, norm))
    history = result["validation_history"]
    require(len(evaluations) == 5 and tuple(r["step"] for r in history) == STEPS
            and result["sd_A"] is None and result["alpha"] is None, "student path")
    for row, evaluation in zip(history, evaluations):
        require(row["validation"] == evaluation["validation"], "validation trace")
        row.update(evaluation)
    best = min(history, key=lambda r: (r["validation"], r["step"]))
    require(best["step"] == result["best_step"] and best["validation"] == result["validation"],
            "selection mismatch")
    return dict(seed=seed, public=public, internal=internal, teacher=filename, live=live,
                alpha=None, best_step=best["step"], validation=best["validation"], history=history,
                checkpoint=result["checkpoint"], shapes=shapes, normalization_sha256=digest(norm))


def receipt(seed, arm):
    return ART / f"fit_{seed}_{arm}.json"


def _fit(job):
    seed, arm, norm = job
    row = student_loop(seed, arm, *ALIASES[arm], norm)
    with receipt(seed, arm).open("xb") as out:
        out.write(canonical(row))
    return seed, arm


def train():
    require(not MANIFEST.exists() and not (ART / "inputs.json").exists(), "already trained")
    WEIGHTS.mkdir(exist_ok=True, parents=True)
    require(not any(WEIGHTS.iterdir()) and WEIGHTS.resolve() == WEIGHTS, "nonempty output")
    inventory = runtime()
    inputs = verify_inputs()
    norm = archives()
    record = dict(inputs=inputs, runtime=inventory, normalization=norm,
                  training_code={p: file_sha(PACKAGE / p) for p in ("student.py", "provenance.py")})
    with (ART / "inputs.json").open("xb") as out:
        out.write(canonical(record))
    with ProcessPoolExecutor(max_workers=8) as pool:
        for i, _ in enumerate(pool.map(_fit, [(s, a, norm) for s, a in JOBS]), 1):
            print(f"Completed {i}/20", flush=True)

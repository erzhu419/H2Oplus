"""Replay trajectories and independently audit paired-branch simulator RL."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .accounting import AccountingSimulator, DIRECTIONS
from .protocol import CONTROL_STOPS, GRID, OFFLINE, ONLINE, feeder_action, make_tape, menu, own_skip6

ROOT = Path(__file__).with_name("diagnostics")
ARTIFACTS = ROOT / "artifacts"
# Keep the audit specification independent of the trainer's schedule and targets.
FACTORIAL = set(product((360, 600), (0.5, 2.0), (0.6, 1.0)))
SLOTS = 8
STRATA = set(product(DIRECTIONS, CONTROL_STOPS, range(SLOTS)))


def verify_archives(archives):
    """Check the three actual input files against the frozen training manifest."""
    files = {"offline": "offline_42.npz", "teacher": "teacher.npz", "teacher_L0": "teacher_L0.npz"}
    if set(archives) != set(files):
        raise ValueError("Expected behavior and both matched teacher archives")
    for label, filename in files.items():
        path = ARTIFACTS / filename
        record = archives[label]
        if (record["path"] != str(path.relative_to(ROOT))
                or sha256(path.read_bytes()).hexdigest() != record["sha256"]):
            raise ValueError(f"Archive digest or path mismatch for {filename}")
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["day"], [d for d, _ in OFFLINE for _ in DIRECTIONS])
            local = data["local"]
            if local.shape != (record["decisions"], 2, 19) or not np.isfinite(local).all():
                raise AssertionError(f"Invalid local state for {filename}")
            if local[:, 0].tobytes() != local[:, 1].tobytes():
                raise AssertionError(f"Mismatched local state for {filename}")
            vehicles, valid = data["vehicles"], data["valid"]
            if (vehicles.shape != (len(local), 2, 8, 7) or valid.shape != vehicles.shape[:-1]
                    or valid.dtype != bool or vehicles[:, :, :4, 2].any()
                    or not np.array_equal(vehicles[:, :, 4:, 2], valid[:, :, 4:])):
                raise AssertionError(f"Invalid 4+4 vehicle slots for {filename}")
            for field in (vehicles, valid):
                if field[:, 0, :4].tobytes() != field[:, 1, :4].tobytes():
                    raise AssertionError(f"Mismatched own-line slots or mask for {filename}")


def _check_day(tape, data, day, cold_start):
    sim = AccountingSimulator(tape)
    positions = {d: np.flatnonzero((data["day"] == day) & (data["westbound"] == (d == "WB")))
                 for d in ("EB", "WB")}
    events = {d: iter(rows) for d, rows in positions.items()}

    def replay(obs):
        if obs["stop_index"] not in CONTROL_STOPS:
            return 0
        index = next(events[obs["line"][-2:]])
        choices = data["menu"][index]
        if tuple(choices[choices >= 0]) != menu(obs):
            raise AssertionError("Recorded menu differs from replay")
        if cold_start and choices[data["probs"][index].argmax()] != own_skip6(obs):
            raise AssertionError("Cold-start exploration was not centered on own_skip6")
        return choices[int(data["action_index"][index])]

    sim.run(replay)
    initial = {}
    for direction, labels in sim.intervals().items():
        rows = positions[direction]
        np.testing.assert_array_equal(data["dt"][rows], np.diff(labels.boundaries)[1:])
        np.testing.assert_array_equal(data["costs"][rows], labels.increments[1:])
        initial[direction] = dict(start=float(labels.boundaries[1]), costs=labels.increments[0].tolist())
    return initial, sim.bus_seconds / 3600


def _load(record):
    path = ARTIFACTS / record["ledger"]
    if sha256(path.read_bytes()).hexdigest() != record["ledger_sha256"]:
        raise ValueError(f"Online ledger digest mismatch for {path.name}")
    with np.load(path, allow_pickle=False) as raw:
        return dict(raw)


def _arm(record):
    data = _load(record)
    n = record["decisions"]
    probs = data["probs"]
    np.testing.assert_allclose(probs.sum(1), 1., atol=1e-12, rtol=0)
    np.testing.assert_array_equal(probs > 0, data["menu"] >= 0)
    if len(probs) != n or not np.all(probs[np.arange(n), data["action_index"].astype(int)] > 0):
        raise AssertionError("Unsampled action or missing decision")
    initial = {}
    arm = record["arm"]
    cold = arm in ("RL1_online24", "RL1_scratch72")
    cells = dict(OFFLINE + ONLINE if arm == "RL1_scratch72" else ONLINE)
    if (set(data["day"]) != set(cells)
            or [d for b in record["batches"] for d in b["days"]] != list(cells)):
        raise ValueError(f"Unexpected online traffic schedule for {arm}")
    for i, batch in enumerate(record["batches"]):
        mask = np.isin(data["day"], batch["days"])
        p = probs[mask]
        expected = batch["eps"] / (p > 0).sum(1)
        np.testing.assert_allclose(p.max(1), expected + 1 - batch["eps"], rtol=0, atol=1e-12)
        residual = p.copy()
        residual[np.arange(len(p)), p.argmax(1)] -= 1 - batch["eps"]
        np.testing.assert_allclose(residual, (p > 0)*expected[:, None], atol=1e-12, rtol=0)
        hours = 0.
        for day in batch["days"]:
            initial[day], fleet = _check_day(make_tape(day, cells[day]), data, day, cold and i == 0)
            hours += fleet
        if abs(hours-batch["active_bus_hours"]) >= 1e-9:
            raise AssertionError("Incomplete fleet hours in online history")
    return initial, dict(arm=record["arm"], days=len(initial), decisions=n,
                         ledger_sha256=record["ledger_sha256"], live_fraction=float(data["live"].mean()))


@lru_cache(maxsize=len(ONLINE))
def _tape_info(day, cell):
    """Reconstruct only authorized exogenous inputs, without rolling out a policy."""
    tape = make_tape(day, cell)
    ratios = {}
    for direction in DIRECTIONS:
        people = [p for p in tape.passengers if p.eligible_lines[0].endswith(direction)]
        core = sum(p.cohort_tag == "core" for p in people)
        ratios[direction] = (len(people) - core) / core
    return (tape.config, tape.sha256, sum(len(t.stops)-1 for t in tape.trips),
            len(tape.trips) * len(CONTROL_STOPS), ratios)


def _fork_day(data, day, cell, record):
    cfg, digest, base_steps, critic_rows, ratios = _tape_info(day, cell)
    if (record["day"], tuple(record["cell"]), record["manifest_sha256"]) != (day, cell, digest):
        raise ValueError(f"Unexpected paired-branch tape for day {day}")
    rows = np.flatnonzero(data["day"] == day)
    geometry = set(zip(*(data[k][rows] for k in ("direction", "stop", "slot"))))
    if len(rows) != len(STRATA) or geometry != STRATA:
        raise AssertionError(f"Incomplete direction, stop or time coverage on day {day}")
    clock = data["time"][rows]
    np.testing.assert_array_equal(clock, np.floor(clock))
    slots = (clock - cfg.warmup_seconds) * SLOTS // cfg.core_window_seconds
    np.testing.assert_array_equal(slots, data["slot"][rows])
    np.testing.assert_array_equal(data["bg_ratio"][rows], [ratios[d] for d in data["direction"][rows]])
    base = record["direction_vehicle_seconds"]
    if set(base) != set(DIRECTIONS) or sum(base.values()) != record["base_vehicle_seconds"]:
        raise AssertionError(f"Directional fleet times do not sum to the base on day {day}")
    # The fork ledger stores the reference, not raw headways. Reconstruct
    # the rest of the common menu from the service clock and stop.
    for i in rows:
        obs = dict(headway_s=cfg.headway_s, time=data["time"][i], stop_index=data["stop"][i])
        holds = data["menu"][i]
        reference = holds[data["ref"][i]]
        expected = sorted({*GRID, reference, feeder_action(obs) or 0})
        if not 0 <= reference <= 60 or data["command"][i] not in expected:
            raise AssertionError(f"Invalid branch command on day {day}")
        np.testing.assert_array_equal(holds, expected + [-1] * (len(holds) - len(expected)))
        greedy = expected.index(data["command"][i])
        if (data["prefix_vehicle_seconds"][i] + data["vehicle_seconds"][i, greedy]
                != base[data["direction"][i]]):
            raise AssertionError(f"Greedy fork does not recover the directional fleet time on day {day}")
    base_seconds = record["base_vehicle_seconds"]
    if not np.isfinite(base_seconds) or base_seconds <= 0:
        raise AssertionError(f"Invalid fleet time on day {day}")
    seconds = int(data["vehicle_seconds"][rows].sum())
    counts = dict(base_episodes=1, base_vehicle_seconds=base_seconds, base_decision_steps=base_steps,
                  fork_states=len(rows), live_states=int(data["live"][rows].sum()),
                  suffixes=int((data["menu"][rows] >= 0).sum()), suffix_vehicle_seconds=seconds,
                  suffix_decision_steps=int(data["decision_steps"][rows].sum()),
                  equivalent_episodes=1 + seconds / base_seconds)
    np.testing.assert_equal({k: record[k] for k in counts}, counts, err_msg=f"Day {day}")
    return counts, critic_rows


def _fork_arrays(data, arm, iteration):
    n = len(FACTORIAL) * len(STRATA)
    for key in ("day", "time", "direction", "stop", "slot", "live", "command", "ref",
                "menu", "vehicle_seconds", "decision_steps", "prefix_vehicle_seconds", "bg_ratio", "delta"):
        shape = (n, 7, 4) if key == "delta" else (n, 7) if key in (
            "menu", "vehicle_seconds", "decision_steps") else (n,)
        if data[key].shape != shape or (key != "direction" and not np.isfinite(data[key]).all()):
            raise ValueError(f"Invalid {key} in paired-branch ledger")
    if any(data[key].dtype.kind not in "iu" for key in ("menu", "ref", "command")):
        raise ValueError("Branch commands and indices must be integers")
    masks = {False, True} if arm == "ArchB_drop" else {arm != "ArchB_L0"}
    if data["live"].dtype.kind != "b" or set(data["live"]) != masks:
        raise AssertionError(f"Unexpected masks in {arm}")
    if np.any((data["ref"] < 0) | (data["ref"] >= 7)):
        raise AssertionError("Reference index out of range")
    ref = (np.arange(n), data["ref"])
    if iteration == 1:
        np.testing.assert_array_equal(data["command"], data["menu"][ref])
    valid = data["menu"] >= 0
    delta = data["delta"]
    np.testing.assert_array_equal(delta[ref], 0.)
    np.testing.assert_array_equal(delta[~valid], 0.)
    for key in ("vehicle_seconds", "decision_steps"):
        np.testing.assert_array_equal(data[key], np.floor(data[key]))
        np.testing.assert_array_equal(data[key] > 0, valid)
        np.testing.assert_array_equal(data[key][~valid], 0)
    # Every branch finishes the same visits. Reconstruct both full bus-hour
    # totals before subtraction to match the exact floating point operation.
    np.testing.assert_array_equal(data["decision_steps"], valid * data["decision_steps"][ref][:, None])
    prefix = data["prefix_vehicle_seconds"]
    np.testing.assert_array_equal(prefix, np.floor(prefix))
    if (prefix < 0).any():
        raise AssertionError("Negative fleet time before a fork")
    hours = (prefix[:, None] + data["vehicle_seconds"]) / 3600
    np.testing.assert_array_equal(delta[:, :, 3][valid], (hours - hours[ref][:, None])[valid])
    targets = delta.copy()
    targets[:, :, 0] += data["bg_ratio"][:, None] * delta[:, :, 1]
    np.testing.assert_array_equal(targets[ref], 0.)
    interior = delta[:, :, 1] == 0.
    np.testing.assert_array_equal(targets[:, :, 0][interior], delta[:, :, 0][interior])
    return targets[valid]


def _fork_arm(seed, record):
    arm, rounds = record["arm"], record["iterations"]
    if [r["iteration"] for r in rounds] != [1, 2, 3]:
        raise ValueError(f"Missing or repeated policy iterations for {arm}")
    buffer, critic_rows = [], 0
    for i, r in enumerate(rounds, 1):
        days = ONLINE[8*(i-1):8*i]
        if {(h, rho, pressure) for _, (h, _, rho, pressure) in days} != FACTORIAL:
            raise ValueError("ONLINE block does not cover the H x rho x pressure factorial")
        if (r["ledger"] != f"{seed}_{arm}_{i}_forks.npz" or len(r["resources"]) != 8
                or r["days"] != [d for d, _ in days] or r["reference_abs_max"] != 0.):
            raise ValueError(f"Unexpected ledger for {seed} {arm} iteration {i}")
        data = _load(r)
        buffer.append(_fork_arrays(data, arm, i))
        np.testing.assert_array_equal(r["sampling_weights"], [.25, .5, 1.][-i:])
        scale = np.concatenate(buffer).std(axis=0).clip(1e-6)
        np.testing.assert_array_equal(r["sd_delta"], scale)
        counts = []
        for (day, cell), resource in zip(days, r["resources"]):
            daily, examples = _fork_day(data, day, cell, resource)
            counts.append(daily)
            critic_rows += examples
        totals = {k: sum(row[k] for row in counts) for k in counts[0]}
        for key in ("vehicle_seconds", "decision_steps"):
            totals[key] = totals["base_" + key] + totals["suffix_" + key]
        expected = dict(totals, critic_examples=critic_rows,
                        buffer_states=len(buffer) * totals["fork_states"])
        np.testing.assert_equal({k: r[k] for k in expected}, expected, err_msg=r["ledger"])
        history = r["validation_history"]
        if [v["step"] for v in history] != [1000, 2000, 3000]:
            raise ValueError("Missing paired-branch validation checkpoint")
        best = min(history, key=lambda v: v["validation"])
        np.testing.assert_equal((r["best_step"], r["validation"]), (best["step"], best["validation"]))
        for key in ("validation_episodes", "validation_vehicle_seconds", "validation_decision_steps"):
            np.testing.assert_equal(r[key], sum(v[key] for v in history))
        np.testing.assert_array_equal([v["validation_episodes"] for v in history],
                                      16 if arm == "ArchB_drop" else 8)
    best = min(rounds, key=lambda r: r["validation"])
    np.testing.assert_equal((record["best_iteration"], record["best_step"], record["validation"]),
                            (best["iteration"], best["best_step"], best["validation"]))
    return dict(arm=arm, ledgers=len(rounds), reference_abs_max=0., stationary_reference_abs_max=0.,
                target_heads=["Y_stationary", "bg", "u", "B"],
                cumulative_sd_delta=[r["sd_delta"] for r in rounds],
                **{key: sum(r[key] for r in rounds) for key in totals})


def verify_forks(training):
    """Check recorded labels and accounting separately from trajectory replay."""
    records = training["arch_b"]
    arms = {"ArchB_L0", "ArchB_L1", "ArchB_plain", "ArchB_drop"}
    if len(records) != len(arms) or {r["arm"] for r in records} != arms:
        raise ValueError("Expected all four paired-branch arms")
    return [_fork_arm(training["seed"], r) for r in records]


def verify(training):
    start = perf_counter()
    initial = {}
    results = []
    arms = {"RL0_hybrid", "RL1_hybrid", "RL1_hybrid_plain", "RL_drop", "RL1_online24", "RL1_scratch72"}
    if len(training["online"]) != len(arms) or {r["arm"] for r in training["online"]} != arms:
        raise ValueError("Expected all six online trajectory arms")
    with ProcessPoolExecutor(max_workers=6) as pool:
        for starts, row in pool.map(_arm, training["online"]):
            for day, pair in starts.items():
                if initial.setdefault(day, pair) != pair:
                    raise AssertionError("Inconsistent pre-decision costs on identical traffic day")
            results.append(row)
    forks = verify_forks(training)
    return dict(seed=training["seed"], passed=True, episodes=sum(r["days"] for r in results),
                decisions=sum(r["decisions"] for r in results), initial_by_day=initial,
                heads=["Y", "bg", "u", "B"], arms=results, arch_b=forks, wall_s=perf_counter()-start)


if __name__ == "__main__":
    records = json.loads((ARTIFACTS / "training.json").read_text())
    verify_archives(records["archives"])
    print("Three training archives, SHA-256 digests, identical local states and own-line slots PASS")
    audits = [verify(training) for training in records["training"]]
    (ROOT / "online_audit.json").write_text(json.dumps(audits, allow_nan=False, indent=2) + "\n")
    for audit in audits:
        states = sum(r["fork_states"] for r in audit["arch_b"])
        suffixes = sum(r["suffixes"] for r in audit["arch_b"])
        print(f"Seed {audit['seed']} PASS, {audit['episodes']} episodes, {audit['decisions']} decisions, "
              f"paired-branch simulator RL {states} states and {suffixes} suffixes")

"""Independently replay recorded actions, including the pre-decision part of each direction."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .accounting import AccountingSimulator
from .protocol import CONTROL_STOPS, OFFLINE, ONLINE, make_tape, menu

ROOT = Path(__file__).with_name("diagnostics")
ARTIFACTS = ROOT / "artifacts"


def _check_day(tape, data, day):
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
        return choices[int(data["action_index"][index])]

    sim.run(replay)
    initial = {}
    for direction, labels in sim.intervals().items():
        rows = positions[direction]
        np.testing.assert_array_equal(data["dt"][rows], np.diff(labels.boundaries)[1:])
        np.testing.assert_array_equal(data["costs"][rows], labels.increments[1:])
        initial[direction] = dict(start=float(labels.boundaries[1]), costs=labels.increments[0].tolist())
    return initial, sim.bus_seconds / 3600


def _arm(record):
    path = ARTIFACTS / record["ledger"]
    if sha256(path.read_bytes()).hexdigest() != record["ledger_sha256"]:
        raise ValueError("Online ledger digest mismatch")
    with np.load(path, allow_pickle=False) as raw:
        data = dict(raw)
    n = record["decisions"]
    probs = data["probs"]
    np.testing.assert_allclose(probs.sum(1), 1., atol=1e-12, rtol=0)
    np.testing.assert_array_equal(probs > 0, data["menu"] >= 0)
    if len(probs) != n or not np.all(probs[np.arange(n), data["action_index"].astype(int)] > 0):
        raise AssertionError("Unsampled action or missing decision")
    initial = {}
    cells = dict(OFFLINE + ONLINE)
    for batch in record["batches"]:
        mask = np.isin(data["day"], batch["days"])
        p = probs[mask]
        expected = batch["eps"] / (p > 0).sum(1)
        np.testing.assert_allclose(p.max(1), expected + 1 - batch["eps"], rtol=0, atol=1e-12)
        residual = p.copy()
        residual[np.arange(len(p)), p.argmax(1)] -= 1 - batch["eps"]
        np.testing.assert_allclose(residual, (p > 0)*expected[:, None], atol=1e-12, rtol=0)
        hours = 0.
        for day in batch["days"]:
            initial[day], fleet = _check_day(make_tape(day, cells[day]), data, day)
            hours += fleet
        if abs(hours-batch["active_bus_hours"]) >= 1e-9:
            raise AssertionError("Incomplete fleet hours in online history")
    return initial, dict(arm=record["arm"], days=len(initial), decisions=n,
                         ledger_sha256=record["ledger_sha256"], live_fraction=float(data["live"].mean()))


def verify(training):
    start = perf_counter()
    initial = {}
    results = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for starts, row in pool.map(_arm, training["online"]):
            for day, pair in starts.items():
                if initial.setdefault(day, pair) != pair:
                    raise AssertionError("Inconsistent pre-decision costs on identical traffic day")
            results.append(row)
    return dict(seed=training["seed"], passed=True, episodes=sum(r["days"] for r in results),
                decisions=sum(r["decisions"] for r in results), initial_by_day=initial,
                heads=["Y", "bg", "u", "B"], arms=results, wall_s=perf_counter()-start)


if __name__ == "__main__":
    records = json.loads((ARTIFACTS / "training.json").read_text())
    audits = [verify(training) for training in records["training"]]
    (ROOT / "online_audit.json").write_text(json.dumps(audits, allow_nan=False, indent=2) + "\n")
    for audit in audits:
        print(audit["seed"], audit["episodes"], audit["decisions"], "PASS")

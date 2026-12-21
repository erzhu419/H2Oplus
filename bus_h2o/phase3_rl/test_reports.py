"""Report integrity checks that need no simulator, checkpoint or panel files."""

import json

import numpy as np
import pytest

from . import evaluate as ev, report, results
from .common import Ledger
from .train import D3


def test_pytest_result_requires_a_complete_green_run():
    verified = results.pytest_result("....  [100%]\n70 passed in 39.52s\n")
    assert verified["passed"] == 70 and verified["failed"] == 0
    for log in ("", "1 failed, 69 passed in 3.00s", "70 passed, 1 skipped in 1.00s"):
        with pytest.raises(ValueError):
            results.pytest_result(log)


def test_validate_cap_and_early_stopping():
    ledger = Ledger()
    ledger.add("online", 10, 168 * 448, episodes=168)
    ledger.add("validation", 10, 160 * 448, episodes=160)
    ledger.updates = 1176
    history = [dict(episodes=n, validation=v)
               for n, v in zip((24, 48, 72, 120, 168), (7., 6., 6., 6., 8.))]
    details = dict(cap=240, episodes=168, history=history, validation=6.,
                   best_episode=48, stopped_early=True)
    record = dict(arm=D3[1], resources=ledger.record(), details=details)
    results._check_training(record)
    with pytest.raises(ValueError):
        results._check_training(dict(record, arm=D3[0]))
    details["history"][-1]["validation"] = 5.
    with pytest.raises(ValueError):
        results._check_training(record)


def test_trial_and_latency_require_raw_evidence():
    row = ev.metrics(dict(N_core=2, N_background=1, Y_core=2.5, Y_background=7.,
                          completed_core=2, completed_background=0, R_core=1., R_background=0.,
                          denials_core=0, denials_background=1, teleports=0, missed_alightings=0,
                          Y_combined=4., bus_hours=1.))
    results._check_trial(row)
    with pytest.raises(ValueError):
        results._check_trial(dict(row, seconds_background=8))
    samples = np.arange(1, 1001)
    timing = dict(n=1000, samples_ns=samples.tolist(), batch_size=1, threads=1, unit="ms",
                  **{f"p{k}": np.percentile(samples / 1e6, k) for k in (50, 95, 99)})
    results._check_latency(timing)
    with pytest.raises(ValueError):
        results._check_latency(dict(timing, p50=timing["p99"]))


def test_table_roundtrip_and_tampering():
    # Exercise every display path with in-memory fixtures only.
    fits = {arm: [] for arm in ev.ARMS}
    for arm, seed in ev.POLICIES:
        ledger = Ledger().record()
        ledger["stages"]["evaluation"] = dict(episodes=256, reused_episodes=0)
        ledger.update(fit_and_selection_wall_s=0., total_vehicle_seconds=0, total_decisions=0)
        scores = dict.fromkeys(results.METRICS + results.WEIGHTED, 1.)
        scores["totals"] = dict(N_core=2, N_background=1, N_all=3,
                                seconds_core=2, seconds_background=1, seconds_all=3)
        fit = dict(arm=arm, seed=seed, resources=ledger, scores=dict.fromkeys(results.SLICES, scores),
                   latency_ms=dict(p50=.1000, p95=.2000, p99=.3000))
        if arm in ev.AUDIT_ARMS:
            audit = dict(dict.fromkeys(results.AUDIT_FIELDS, .125),
                         critic_n=16, forks=128, informative=60, stationary_informative=80)
            fit["audit"] = dict.fromkeys(("panel_a", "block1", "pooled"), audit)
        if arm in D3:
            fit["training"] = dict(details=dict(validation=1., best_episode=72, stopped_early=True))
        if arm in ev.NATIVE_D4:
            fit["training"] = dict(details=dict(validation=1., selected=dict(stage="offline")))
        fits[arm].append(fit)
    trial = dict(arm=D3[0], version="SUMO 1.25.0", day=13001, cell=ev.HIGHLIGHTS[0],
                 stop_visits=3, passenger_ids_reconciled=2, different_visits=0,
                 different_passengers=0, delta_Y_core=0., exact=True)
    native = dict(trials=[trial], d4_candidates=ev.NATIVE_D4, exact=1, episodes=1,
                  max_abs_delta_Y_core=0., visit_differences=0, passenger_differences=0)
    data = dict(fits=fits, aggregate=results._aggregate(fits), native=native, paired_day_cells=256,
                protocol=dict(offline_sha256="fixture", contract_sha256="a" * 64,
                              workers=1, torch="test", cpu="test"),
                pytest=results.pytest_result("1 passed in 0.10s"))
    text = report.markdown(data)
    assert "verify_training()" in text and data["protocol"]["contract_sha256"] in text
    assert f"candidate order selected `{ev.NATIVE_D4[0]}`" in text
    assert "WSRL retained its offline IQL checkpoint" in text
    saved = json.loads(json.dumps(data))
    assert report.verify_tables(saved, text)["tables"] == 9
    for modified in (text.replace("| 0.3000 |", "| 0.3001 |", 1), text.rstrip().rsplit("\n", 1)[0]):
        with pytest.raises(ValueError):
            report.verify_tables(saved, modified)
    saved["fits"][D3[0]][0]["scores"]["pooled"]["Y_all"] = 2.
    with pytest.raises(ValueError):
        report.verify_tables(saved, text)

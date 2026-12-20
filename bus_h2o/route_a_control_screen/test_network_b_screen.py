"""Regression checks for the full-depth Network B screen and paired transfer."""

import json
import random
import sys
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
import pytest

if __package__ == "route_a_control_screen":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bus_h2o.network_b.manifest import ServiceTracker
from . import run_network_b_screen as screen


@pytest.mark.parametrize("headway,sigma", [(360, 45), (360, 75), (600, 75), (600, 120)])
def test_recurring_clock_and_physical_support(headway, sigma):
    seed = 9801
    tape = screen.make_tape(seed, .5, 1., f"sigma_{sigma}", True, headway)
    twin = screen.make_tape(seed, .5, 1., f"sigma_{sigma}", False, headway)
    assert tape.trips == twin.trips
    rng = random.Random(f"branch-v1-{seed}")
    for trip in tape.trips:
        if 1800 <= trip.depart_time < 9000:
            high = 150 if headway == 360 else 250
            assert trip.delay_s == max(-90, min(high, 2 * round(sigma * rng.gauss(0, 1) / 2)))
        else:
            assert trip.delay_s == 0
        assert tape.config.travel_s(1, trip.delay_s) == tape.config.travel_s(2, trip.delay_s) >= 70


@pytest.mark.parametrize("arm", screen.SENSORS)
def test_unchanged_observations_hide_demand_and_unlaunched_delays(arm):
    traces = []
    for pressure, regime in ((.6, "sigma_75"), (1., "sigma_120")):
        tape = screen.make_tape(9801, .5, pressure, regime, True, 600)
        tracker = ServiceTracker(tape, can_use_cross_line=arm == "L_MPC")
        choose = screen.make_policy(arm, tracker, 1.)
        published = {b: d.copy() for b, d in tracker.eta.items()}
        # Only undisturbed launches and fixed observed loads reach either policy.
        prefix = []
        for trip in tape.trips:
            if trip.depart_time >= 1800:
                break
            tracker.launch(trip, trip.depart_time)
            now = trip.depart_time + 250
            obs = tracker.observe(trip, 2, now, 12, 0)
            stages = screen.corridor(obs, tracker, published[trip.bus_id])
            action = choose(obs)
            tracker.depart(trip, 2, now + action)
            prefix.append((obs, stages, action))
        assert choose.depths == [4] * len(prefix)
        traces.append(prefix)
    assert traces[0] == traces[1]


def test_restricted_arm_rejects_live_tracker():
    tape = screen.make_tape(9801, .5, 1., "sigma_120", True, 600)
    with pytest.raises(ValueError, match="visibility"):
        screen.make_policy("L0_MPC", ServiceTracker(tape, can_use_cross_line=True))


def test_displaced_boardings_charge_net_alighting_and_following_gap():
    # No seat shortage or flexible demand. The through-rider alighting cost
    # cancels across vehicles. The displaced boarding shortens follower dwell
    # and lengthens the gap to the next nominal departure.
    stop = screen.Stop(270, 500, 150, 220, .01, 0., 0., 10., 0, 0., 0., 360)
    paths = [(0,), (30,), (60,)]
    values = screen.sequence_costs([stop], paths, 12., 50., False, 1.)
    for i, (a,) in enumerate(paths):
        r = .01 * screen.RATE
        follower = -2.5 * r * a
        back = 500 + screen.ERROR + follower - a
        expected = ((12 + r * a / 2) * a + r * (270**2 + back**2 + (360 - follower)**2)
                    + 2.5 * r**2 * (270 + a - back)**2)
        np.testing.assert_allclose(values[i], expected)
    with pytest.raises(ValueError, match="one command"):
        screen.sequence_costs([stop] * 3, [(15, 0)], 12., 50., False, 1.)


def test_held_out_calibration_depth_and_paired_transfer():
    report = json.loads(screen.OUTPUT.with_suffix(".json").read_text())
    assert set(report["training_days"]) == set(screen.TRAIN) == {9801, 9802}
    assert set(report["development_days"]) == set(screen.DAYS) == set(range(9941, 9947))
    assert screen.training_feeder_phase() == report["nominal_feeder_phase"]
    assert len(report["price_fits"]) == 4
    for fit in report["price_fits"].values():
        scores = {float(k): v for k, v in fit["train_Y"].items()}
        assert tuple(scores) == screen.PRICES
        assert fit["price"] == min(scores, key=scores.get)
    trials = {r["manifest_sha256"]: r for r in report["trials"]}
    assert len(trials) == 336
    assert len(report["details"]) == 28
    for cell in report["details"]:
        subset = [r for r in trials.values() if r["topology"] == "coupled"
                  and all(r[k] == cell[k] for k in ("headway_s", "regime", "rho", "pressure"))]
        assert {r["seed"] for r in subset} == set(screen.DAYS)
        y = {a: mean(r["arms"][a]["Y_core"] for r in subset) for a in screen.ARMS}
        assert y == cell["coupled"]["Y"]
        assert cell["coupled"]["G_live"] == pytest.approx(y["L0_MPC"] - y["L_MPC"])
        assert cell["uncoupled"]["G_live"] == 0
    for row in trials.values():
        n = 140 if row["headway_s"] == 360 else 84
        for arm in screen.SENSORS:
            assert row["arms"][arm]["depths"] == [n, n, n, n]
    live = report["live"]
    assert live["version"] == "SUMO 1.25.0" and len(live["trials"]) == 32
    assert {(r["headway_s"], r["regime"], r["topology"], r["seed"], r["arm"])
            for r in live["trials"]} == {
                (h, regime, topology, seed, arm)
                for (h, regime), topology, seed, arm in product(
                    [(360, "sigma_75"), (600, "sigma_120")], ("coupled", "uncoupled"),
                    (9941, 9942), ("zero", "own_line_h_H", *screen.SENSORS))}
    for r in live["trials"]:
        paired = trials[r["manifest_sha256"]]
        assert paired["rho"] == .5 and paired["pressure"] == 1
        for k in ("seed", "topology", "regime", "headway_s"):
            assert paired[k] == r[k]
        assert all(paired["arms"][r["arm"]][k] == v for k, v in r["fast"].items())
        assert r["version"] == live["version"]
        assert r["fast"] == r["sumo"]
        assert r["fast_passenger_sha256"] == r["sumo_passenger_sha256"]
        assert r["different_passengers"] == 0
        assert not r["different_metrics"] and r["different_visits"] == 0
        assert not any(r[k] for k in ("premature_departures", "missed_alightings",
                                       "warnings", "teleports"))
    for h, group in live["summary"].items():
        assert group["passed"] and group["episodes"] == group["exact_episodes"] == 16
        assert group["fast"] == group["sumo"]
        assert group["sumo"]["uncoupled"]["G_live"] == 0.0
        coupled = [r for r in live["trials"] if str(r["headway_s"]) == h
                   and r["topology"] == "coupled"]
        y = {a: mean(r["sumo"]["Y_core"] for r in coupled if r["arm"] == a)
             for a in screen.SENSORS}
        assert group["sumo"]["double_difference"] == pytest.approx(y["L0_MPC"] - y["L_MPC"])
    assert screen.markdown(report) == screen.OUTPUT.with_suffix(".md").read_text()

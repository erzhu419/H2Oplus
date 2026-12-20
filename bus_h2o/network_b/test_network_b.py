"""Network B physics, identification, accounting and live-engine regression tests."""

from dataclasses import replace
import hashlib
import itertools
import json
from pathlib import Path
from statistics import mean
import xml.etree.ElementTree as ET

import pytest

from .baselines import (
    POLICIES, analytic_optimal_hold, checked_hold, corridor_merge_pacing,
    optimal_hold, own_line_h_H, zero_policy,
)
from .coordination_probes import (
    ACTIONS, CENTER_CASES, MECHANISM, benchmark_pair, double_difference_probe,
    overload_recovery_probe, paired_world_probe, write_report,
)
from .fast_sim import FastSimulator, run_fast
from .manifest import (
    LINES, NetworkBConfig, NetworkBManifest, Passenger, ServiceTracker, Trip, build_manifest,
)
from .sumo_runner import run_sumo


def test_manifest_provenance_and_periodic_continuation():
    m = build_manifest()
    c = m.config
    assert c.service_end_s == 12600 and c.horizon_s == 14400
    assert m == build_manifest() and m.to_json() == build_manifest().to_json()
    assert replace(c, branch_delay_shock=0, headway_s=360).sha256 == c.sha256
    assert m.sha256 == hashlib.sha256(m.to_json().encode()).hexdigest()
    assert m.sha256 == "193f5e1e5dc7c7dd2e02a8337d96c45ab55906f959e4ae57be51a552e851427e"
    assert build_manifest(replace(c, seed=43)).sha256 != m.sha256
    with pytest.raises(AttributeError):
        c.seed = 1
    assert len(m.trips) == 140 and len(m.passengers) == 5600
    assert len({p.pid for p in m.passengers}) == len(m.passengers)
    for p in m.passengers:
        assert p.cohort_tag == ("warmup" if p.depart_time < 1800 else
                                "core" if p.depart_time < 9000 else "tail")
        for line in p.eligible_lines:
            stops = c.route(line)
            assert stops.index(p.origin_stop) < stops.index(p.dest_stop)
        if p.kind == "transfer":
            assert p.origin_stop.endswith("_trunk1")
    for d in ("EB", "WB"):
        a, b = ("A_" + d, "B_" + d)
        assert set(c.route(a)) & set(c.route(b)) == set(c.route(a)[3:7])
        assert c.route(a)[2] != c.route(b)[2]
        trips = [t for t in m.trips if t.line in (a, b)]
        assert [t.line for t in trips] == [a, b] * 35
        assert all(y.depart_time - x.depart_time == 180 for x, y in zip(trips, trips[1:]))
        assert trips[-1].depart_time >= 12600 - 180


def test_pressure_ratio_and_fixed_hourly_slice():
    for h, rho, pressure in itertools.product((180, 360, 600), (0.5, 2, 5), (0.6, 1, 1.4)):
        c = NetworkBConfig(headway_s=h, rho=rho, pressure_multiplier=pressure)
        m = build_manifest(c)
        cohort = [p for p in m.passengers if p.cohort_tag == "core"]
        runs = 4 * c.core_window_seconds / h
        expected = 0.8 * c.bus_capacity * pressure
        assert c.nominal_load == expected
        assert c.through_load / c.local_load == pytest.approx(rho)
        assert len(cohort) == round(runs * expected)
        through = sum(p.kind == "through" for p in cohort)
        assert through == round(runs * expected * rho / (1 + rho))
        local = len(cohort) - through
        assert sum(p.kind == "transfer" for p in cohort) == round(0.1 * local)
        assert abs(sum(len(p.eligible_lines) == 2 for p in cohort) - 0.7 * local) <= 1

    for h in (180, 360, 600):
        m = build_manifest(NetworkBConfig(headway_s=h, fixed_hourly_demand=600))
        assert sum(p.cohort_tag == "core" for p in m.passengers) == 2400

    # In this cell both factors are exactly representable with integer people.
    r = run_fast(build_manifest(MECHANISM), zero_policy)
    scored = [x for x in r["log"] if 1800 <= x["time"] < 9000]
    through = mean(x["onboard"] for x in scored if x["premerge"])
    load = mean(x["onboard"] for x in scored if x["stop_index"] == 5)
    assert through == 8 and load == 24
    assert load / (0.8 * MECHANISM.bus_capacity) == MECHANISM.pressure_multiplier
    assert through / (load - through) == MECHANISM.rho


def test_causal_reveal_and_common_tapes():
    early, late = [build_manifest(replace(MECHANISM, branch_delay_shock=d)) for d in (-90, 90)]
    assert early.passengers == late.passengers
    assert [replace(t, delay_s=0) for t in early.trips] == [replace(t, delay_s=0) for t in late.trips]
    pulse = build_manifest(replace(MECHANISM, trunk_pulse_shock=30))
    assert tuple(p for p in pulse.passengers if p.kind != "pulse") == early.passengers
    assert sum(p.kind == "pulse" for p in pulse.passengers) == 30
    for cross in (True, False):
        traces = []
        for m in (early, late):
            tracker = ServiceTracker(m, cross)
            rival, = [t for t in m.trips if t.delay_s]
            focal = next(t for t in m.trips if t.depart_time == rival.depart_time - 180 and t.line == "A_EB")
            for t in m.trips:
                if t.depart_time < focal.depart_time:
                    tracker.depart(t, 2, t.depart_time + 256)
            before = tracker.observe(focal, 2, rival.depart_time - 1, 8, 0)
            tracker.launch(rival, rival.depart_time)
            after = tracker.observe(focal, 2, rival.depart_time + 76, 8, 0)
            traces.append((before, after))
        assert traces[0][0] == traces[1][0]
        if cross:
            assert [t[1]["competing_eta"] for t in traces] == [90, 270]
        else:
            assert traces[0] == traces[1]
            assert all(traces[0][1][k] is None for k in ("competing_eta", "g_minus", "g_plus"))


def test_analytic_calculus_and_baseline_limits():
    def cost(a):
        return 2 * 0.1 / 2 * ((120 + a)**2 + (220 - a)**2) + 8 * a

    a = optimal_hold(120, 220, 8, 0.1)
    assert a == 30
    eps = 1e-3
    assert (cost(a + eps) - cost(a - eps)) / (2 * eps) == pytest.approx(0, abs=1e-7)
    assert cost(a) < min(cost(a - eps), cost(a + eps))
    assert optimal_hold(10, 300, 0, 0.1) == 60
    assert optimal_hold(0, 20, 0, 0.1) == 10
    assert optimal_hold(180, 270, 1, 0) == optimal_hold(180, 180, 1, 0.2) == 0
    assert optimal_hold(180, 90, 8, 0.1) == 0 < optimal_hold(180, 270, 8, 0.1)
    obs = dict(control=True, headway_s=360, forward_headway=340, backward_headway=380)
    assert own_line_h_H(obs) == 20
    assert own_line_h_H(dict(obs, backward_headway=None)) == 10
    assert corridor_merge_pacing(dict(obs, g_minus=150)) == 30
    for invalid in (-1, 61, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            checked_hold(invalid)


def test_id_conservation_and_exact_forks():
    manifest = build_manifest(NetworkBConfig(branch_delay_shock=90))
    sim = FastSimulator(manifest)
    while True:
        obs = sim.next_decision()
        if obs["trunk"] and obs["time"] >= 5400:
            break
        sim.apply_hold(0)
    state = sim.clone_state()
    reference = sim.run(zero_policy)
    ledger = (sim.boarded, sim.alighted, sim.denials)
    sim.restore_state(state)
    assert sim.next_decision() == obs
    sim.apply_hold(60)
    assert sim.run(zero_policy)["log"] != reference["log"]
    sim.restore_state(state)
    replay = sim.run(zero_policy)
    assert json.dumps(reference, sort_keys=True) == json.dumps(replay, sort_keys=True)
    assert ledger == (sim.boarded, sim.alighted, sim.denials)
    assert replay == run_fast(manifest, zero_policy)
    assert replay["missed_alightings"] == replay["teleports"] == 0
    assert replay["R_core"] == 1
    assert replay["passenger_ids_reconciled"] == len(manifest.passengers)
    assert replay["completed_combined"] + replay["waiting_combined"] == len(manifest.passengers)
    assert replay["onboard_combined"] == 0
    assert replay["Y_core"] == pytest.approx(2 * replay["W_core"] + replay["V_core"])
    total = sum(replay[f"N_{k}"] * replay[f"Y_{k}"] for k in ("core", "background"))
    assert total == pytest.approx(replay["N_combined"] * replay["Y_combined"])


def test_physical_berth_and_first_feasible_service():
    c = NetworkBConfig()
    trips = tuple(Trip(line, line, 1800, c.route(line)) for line in LINES[:2])
    # A and B reach the trunk together. B-only at the front cannot block
    # the next flexible rider from boarding A. The second bus waits for A.
    riders = tuple(Passenger(str(i), 1800 + i, "EB_trunk0", "EB_trunk1", lines, "core", "local")
                   for i, lines in enumerate((("B_EB",), LINES[:2], ("A_EB",))))
    m = NetworkBManifest(c, trips, riders)
    single = FastSimulator(m)
    r = single.run(zero_policy)
    assert r["berth_wait_seconds"] > 0
    assert single.boarded["1"] < single.boarded["2"] < single.boarded["0"]
    assert len(single.alighted) == 3
    bays = replace(m, config=replace(c, generous_berth=True))
    assert bays.config.berth_capacity == 4
    assert run_fast(bays, zero_policy)["berth_wait_seconds"] == 0


def test_open_doors_capacity_and_protected_terminal(tmp_path):
    c = NetworkBConfig(bus_capacity=30)
    trip = Trip("test", "A_EB", 1800, c.route("A_EB"))
    # One late rider boards in the open-door interval. At the next stop
    # another 30 people compete for 28 remaining seats.
    arrivals = [(1801, 0), (1814, 0)] + [(1820, 1)] * 30
    passengers = tuple(Passenger(str(i), t, trip.stops[index], trip.stops[-1],
                                 (trip.line,), "core", "through")
                       for i, (t, index) in enumerate(arrivals))
    m = NetworkBManifest(c, (trip,), passengers)

    def policy(obs):
        return 15 if obs["stop_index"] == 0 else 0

    sim = FastSimulator(m)
    fast = sim.run(policy)
    assert sim.boarded["1"] > fast["log"][0]["time"]
    assert len(sim.alighted) == 30 and len(sim.denials) == 2
    assert sorted(sim.alighted.values())[-1] - min(sim.alighted.values()) >= 71
    live = run_sumo(m, policy, tmp_path)
    for result in (fast, live):
        assert result["log"][0]["onboard"] == 1
        assert result["log"][1]["onboard"] == 30
        assert result["denials_core"] == result["waiting_core"] == 2
        assert result["completed_core"] == 30
        assert result["missed_alightings"] == result["teleports"] == 0
    assert live["Y_core"] == fast["Y_core"]


@pytest.fixture(scope="module")
def worlds():
    return paired_world_probe()


def test_paired_world_action_flip(worlds):
    early, late = worlds["early"], worlds["late"]
    x, y = early["observation"], late["observation"]
    assert {k for k in x if x[k] != y[k]} == {"g_plus", "competing_eta"}
    assert (x["g_minus"], x["g_plus"], y["g_plus"]) == (180, 90, 270)
    assert x["forward_headway"] == x["backward_headway"] == 360
    assert x["onboard"] == 8 and x["arrival_rate"] > 0
    assert own_line_h_H(x) == own_line_h_H(y) == 0
    for result in (early, late):
        costs = result["costs"]
        assert tuple(costs) == ACTIONS
        assert sum(v == min(costs.values()) for v in costs.values()) == 1
        assert result["analytic"] == analytic_optimal_hold(result["observation"])
    assert early["best"] == early["analytic"] == 0
    assert late["best"] > 0 and late["analytic"] > 0
    assert early["costs"][0] < early["costs"][late["best"]]
    assert late["costs"][0] > late["costs"][late["best"]]


@pytest.fixture(scope="module")
def comparison():
    return double_difference_probe()


def test_coupled_and_uncoupled_double_difference(comparison):
    gains = comparison["gains"]
    for label in ("focal_analytic", "mpc"):
        assert gains[label]["coupled"] > 0
        assert gains[label]["uncoupled"] == 0
        assert gains[label]["difference"] > 0
    for row in comparison["panel"]["uncoupled"].values():
        assert row["L0"] == row["L"]
    assert gains["focal_pacing"]["difference"] > 0
    assert gains["analytic"]["difference"] > 0


def test_uncoupled_physical_invariance():
    """Even without a controller, a branch shock must have no effect on the other line."""
    traces = []
    for shift in (-90, 90, 150):
        m = build_manifest(replace(MECHANISM, branch_delay_shock=shift,
                                   generous_berth=True, flexible_share=0))
        sim = FastSimulator(m, can_use_cross_line=False)
        result = sim.run(zero_policy)
        assert result["berth_wait_seconds"] == 0
        traces.append(([x for x in result["log"] if x["line"] == "A_EB"],
                       {p.pid: (sim.boarded.get(p.pid), sim.alighted.get(p.pid))
                        for p in m.passengers if p.eligible_lines == ("A_EB",)}))
    assert traces[0] == traces[1] == traces[2]


@pytest.fixture(scope="module")
def recovery():
    return overload_recovery_probe()


def test_finite_overload_and_tail_recovery(recovery):
    high, relief = recovery["sustained"], recovery["recovery"]
    assert high["waiting"][:3] == relief["waiting"][:3]
    assert high["waiting"][0] < high["waiting"][1] < high["waiting"][2] < high["waiting"][3]
    assert high["R"] < relief["R"] == 1
    assert high["extra_600s"] == 120 and relief["extra_600s"] == 0


def test_live_optional_signals_and_nonblocking_bays(tmp_path):
    config = NetworkBConfig(headway_s=180, stop_spacing_m=300, bus_capacity=30, n_trunk_stops=6,
                            generous_berth=True, signals=True, warmup_seconds=360,
                            core_window_seconds=1080, tail_seconds=720, branch_delay_shock=-90)
    manifest = build_manifest(config)
    live = run_sumo(manifest, zero_policy, tmp_path)
    assert live["peak_berth_occupancy"] <= 4
    assert live["missed_alightings"] == live["teleports"] == 0
    assert live["passenger_ids_reconciled"] == len(manifest.passengers)
    assert len(ET.parse(tmp_path / "corridor.net.xml").findall("tlLogic")) == 10
    stops = ET.parse(tmp_path / "bus_routes.rou.xml").findall("vehicle/stop")
    assert all(x.get("duration") == "3600.0" and x.get("parking") == "true" for x in stops)
    people = ET.parse(tmp_path / "passengers.rou.xml").findall("person")
    assert [(x.get("id"), float(x.get("depart")), x.find("stop").get("busStop"),
             x.find("ride").get("busStop"), tuple(x.find("ride").get("lines").split()))
            for x in people] == [(p.pid, p.depart_time, p.origin_stop, p.dest_stop, p.eligible_lines)
                                for p in manifest.passengers]


@pytest.fixture(scope="module")
def live_rows(tmp_path_factory):
    root = tmp_path_factory.mktemp("network_b")
    results = {}
    for pressure, delay in CENTER_CASES:
        m = build_manifest(NetworkBConfig(pressure_multiplier=pressure, branch_delay_shock=delay))
        for policy in POLICIES:
            results[pressure, delay, policy] = benchmark_pair(m, policy, root)
    return results


@pytest.mark.parametrize("pressure,delay", CENTER_CASES)
@pytest.mark.parametrize("policy", POLICIES)
def test_live_sumo_and_fast_agreement(live_rows, pressure, delay, policy):
    result = live_rows[pressure, delay, policy]
    s, f = result["sumo"], result["fast"]
    assert s["version"] == "SUMO 1.25.0"
    assert s["warnings"] == 0 and Path(s["error_log"]).read_text() == ""
    assert s["missed_alightings"] == s["teleports"] == 0
    assert s["stop_visits"] == len(ET.parse(s["stop_output"]).findall("stopinfo")) == 1400
    assert s["peak_berth_occupancy"] == 1
    assert s["passenger_ids_reconciled"] == s["N_combined"] == round(5600 * pressure)
    assert len(ET.parse(s["tripinfo_output"]).findall("personinfo")) == s["N_combined"]
    assert s["N_core"] == round(3200 * pressure)
    assert s["R_core"] == (1 if pressure <= 1 else 0.9)
    assert s["waiting_core"] == (0 if pressure <= 1 else 448)
    assert all(s[key] == f[key] for key in (s.keys() & f.keys()) - {"log"})
    assert all(x["time"] >= x["arrival_time"] + 4 for x in s["log"])
    assert all(x["departure_time"] >= x["time"] + x["hold"] for x in s["log"])
    assert len(f["log"]) == len(s["log"]) == 1260
    # Simultaneous decisions may appear in different order.
    assert {(x["bus_id"], x["stop_index"]): x for x in f["log"]} == {
        (x["bus_id"], x["stop_index"]): x for x in s["log"]
    }


def test_center_verification_report(live_rows, worlds, comparison, recovery, tmp_path):
    path = write_report(live_rows.values(), worlds, comparison, recovery,
                        tmp_path / "network_b_center_verification.md")
    report = path.read_text()
    assert "22400 stop visits" in report
    assert "0 missed alightings, 0 teleports" in report
    assert all(name in report for name in POLICIES)

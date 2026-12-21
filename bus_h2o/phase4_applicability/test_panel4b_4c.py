"""Stage 4.3 design, physical, statistical, causal and publication checks."""

from dataclasses import replace
from fractions import Fraction
from itertools import product
import json

from . import multi_berth as mb, panel4a as a, panel4b as b, panel4c as c, physics, preregister_p5 as p5
from . import protocol_p4 as registry, report_panel4b_4c as r
from .audit_panel4b_4c import check_ci, independent_errors, qualification
from .forecasts import Sensor
from bus_h2o.network_b_pilot1c.features import Encoder

import numpy as np
import pytest

a.worker_init()
DAY = registry.FRESH_DEV_P4[0]


def test_factorial_and_negative_controls():
    counts = {layout: sum(x.layout == layout for x in b.PLAN)
              for layout in ("panel4b", "bridge", "split_lanes")}
    assert counts == dict(panel4b=96, bridge=8, split_lanes=8)
    assert sum(x.rho == 2 for x in b.PLAN) == 24
    assert len(set(b.PLAN)) == 112 and 16*sum(map(len, b.PLAN.values())) == 48896
    for design, keys in b.PLAN.items():
        assert len(keys) == len(set(keys)) == (32 if b.shuffle(design) else 24)
        assert set(b.CAP) <= set(keys)
        assert all((arm+a.SHUFFLE in keys) == b.shuffle(design) for arm in (a.M1, b.C1))
        if design.rho == 2:
            assert design.p in (.6, 1.) and design.f in (0, .7)
        if design.layout == "panel4b":
            assert design.h in (360, 600)
            assert b.shuffle(design) == (design.p != .85 and
                                         (design.f, design.b) in r.CORNERS+(r.CENTRE,))
    assert len(c.PLAN) == 60 and sum(map(len, c.PLAN.values()))*16 == 37120
    assert {len(keys) for keys in c.PLAN.values()} == {20, 90}


@pytest.mark.parametrize("h,sigma", [(360, 75), (600, 120)])
def test_nested_ranks_and_matched_origin(h, sigma):
    def tape(f, berths, donor=False, layout="panel4b"):
        return b.manifest(DAY, b.Design(h, sigma, .5, 1., f, berths, layout), donor)
    base = tape(0., 1)
    previous = set()
    for f in (0., .35, .70):
        parked = [tape(f, j) for j in (1, 2, 4)]
        assert all(m.config.parking and not m.config.independent_lanes and m.trips == base.trips
                   and m.passengers == parked[0].passengers for m in parked)
        flexible = set()
        for original, current in zip(base.passengers, parked[0].passengers):
            assert replace(current, eligible_lines=original.eligible_lines) == original
            eligible = original.kind != "through" and physics.rider_rank(DAY, original.pid) < f
            assert (len(current.eligible_lines) == 2) == eligible
            if eligible:
                flexible.add(current.pid)
        assert previous <= flexible
        previous = flexible
    assert tape(0., 4, layout="split_lanes").passengers == base.passengers
    assert tape(.7, 1, layout="bridge").passengers == parked[0].passengers
    donor = tape(.35, 2, True)
    assert donor.config.seed == 14901
    assert [(t.bus_id, t.depart_time) for t in donor.trips] == [(t.bus_id, t.depart_time) for t in base.trips]
    with pytest.raises(ValueError):
        tape(.35, 1, True)


def test_no_unassigned_days_or_checkpoint_loading(monkeypatch):
    def trap(*args, **kwargs):
        pytest.fail("generation or checkpoint read before authorization")

    monkeypatch.setattr(a.torch, "load", trap)
    monkeypatch.setattr(b, "make_tape_p4", trap)
    monkeypatch.setattr(c, "make_tape_p4", trap)
    forbidden = registry.SEALED_CONFIRM+registry.FRESH_DEV_P3+registry.DONOR_P3+registry.DONOR_P4
    for module, day in product((b, c), forbidden+(14001., True, 11001, 14301)):
        with pytest.raises(ValueError, match="unregistered"):
            module.header(day, next(iter(module.PLAN)), "unit")

    def rejected(path):
        raise ValueError("P2-3E-01")

    monkeypatch.setattr(a, "verify_training", rejected)
    for module in (b, c):
        for workers in (True, 8., 0, 9):
            with pytest.raises(ValueError, match="workers"):
                b.run(module, workers)
        with pytest.raises(ValueError, match="P2-3E-01"):
            b.run(module, 1)
    assert a.torch.get_num_threads() == 1 and all(a.os.getenv(k) == "1" for k in a.THREADS)


def test_occupancy_guard_releases_before_admissions():
    windows = {"a": [(0, 1), (1, 1), (2, 1), (2, -1), (3, -1), (4, -1)]}
    assert b.guard(windows, 2) == 2
    with pytest.raises(RuntimeError, match="occupancy"):
        b.guard({"a": windows["a"]+[(1, 1), (3, -1)]}, 2)


def test_native_plan_and_worker_limits():
    expected = [(day, b.Design(360, 75, .5, 1., f, cap), key)
                for day, (f, cap), key in product(
                    range(14001, 14005), (*r.CORNERS, (.7, 2), (.35, 2)),
                    (a.M0, a.M1, a.B0+"@42", a.B1+"@42", a.D0+"@42", a.D1+"@42"))]
    expected.extend((14003, b.Design(360, 75, .5, .85, .7, 4), key)
                    for key in (a.M0, a.M1, a.B0+"@44", a.B1+"@44"))
    expected.extend((14005, b.Design(360, 75, .5, 1., 0., cap), key)
                    for cap, key in product((2, 4), ("zero", a.M0, a.M1)))
    assert len(mb.PLAN) == len(set(mb.PLAN)) == 154
    assert set(mb.PLAN) == set(expected)
    assert all(key in b.PLAN[cell] for _, cell, key in expected)
    for workers in (True, 0, 7):
        with pytest.raises(ValueError, match="workers"):
            mb.run(workers)
    with pytest.raises(ValueError, match="unassigned"):
        mb._replay((14005, b.Design(360, 75, .5, 1., 0., 1), "zero"))


@pytest.mark.parametrize("capacity,numerator", ((2, -28), (4, -26)))
def test_live_unqueued_zero_sentinels(monkeypatch, capacity, numerator):
    monkeypatch.setattr(mb, "_models", {}, raising=False)
    record = mb._replay((14005, b.Design(360, 75, .5, 1., 0., capacity), "zero"))
    assert record["version"] == "SUMO 1.25.0" and not any(record["safety"].values())
    assert mb.cost(record, "native", "core")-mb.cost(record, "fast", "core") == Fraction(numerator, 3200)
    assert record["different_actions"] == record["differences"]["carrier"] == 0


def test_direct_native_interactions_and_auditor_gain():
    report = json.loads(r.DEST.with_suffix(".json").read_bytes())
    raw = r.decode(report["evidence"]["B"])
    index, _ = r.index_panel(b, raw, a.digest(report["cache_inputs"]["B"]))
    data = report["multi_berth"]
    assert qualification(index, data) == 154
    assert data["direct_episodes"] == 144 and data["sentinel_episodes"] == 10
    assert data["direct_differences"] == dict(boarding=0, alighting=0, carrier=0, denial=4)
    assert data["different_actions"] == data["carrier_switches"] == 0
    assert data["max_abs_delta_Y"] == {"core": .00875, "all": .005}
    assert data["max_abs_delta_G"] == {"core": 12/2720, "all": 12/4760}
    assert data["max_abs_delta_I"] == {"core": 0., "all": 0.}
    for (_, key), expected in zip(mb.PAIRS, (5.64609375, -1.313515625, 4.335)):
        assert data["interactions"][key]["core"]["interaction"] == dict(fast=expected, native=expected, delta=0.)
    gain, = (g for g in data["sentinel_gains"] if g["live"] == a.B1+"@44")
    assert gain["core"] == dict(fast=7127/2720, native=7139/2720, delta=12/2720)
    data["records"][0]["fast"]["core"][0] += 1
    with pytest.raises(ValueError, match="contrast mismatch"):
        qualification(index, data)


def test_donor_provenance_and_distinct_berth_measures():
    report = json.loads(r.DEST.with_suffix(".json").read_bytes())
    donors = [x for x in report["saturation_checks"] if x["donor"]]
    assert [(x["day"], x["key"], x["executed_day"], x["donor_role"], x["executed_policy"])
            for x in donors] == [(14012, a.BS+"@"+s, 14912, "donor", a.B1+"@"+s) for s in ("42", "43")]
    raw = r.decode(report["evidence"]["B"])
    index, _ = r.index_panel(b, raw, a.digest(report["cache_inputs"]["B"]))
    row = index[14012, b.Design(360, 75, .5, 1., .35, 2)][1]["zero"]
    assert (row[11], row[14], len(row[-3])) == (0, 38, 1)
    assert sum(bool(x[-3]) and x[14] == 0 for _, rows in index.values() for x in rows.values()) == 2


def test_student_intervals_use_absolute_tolerance():
    from scipy.stats import t
    for n in (8, 16):
        x = np.arange(n, dtype=float)*500
        record = r.estimate(x[:, None], ("test",))["test"]
        assert record[2] == x.mean() + t.ppf(.975, n-1)*x.std(ddof=1)/np.sqrt(n)
        check_ci(record, x.tolist())
        record[2] += 1.1e-9
        with pytest.raises(ValueError):
            check_ci(record, x.tolist())


def test_interaction_curvature_and_day_intervals():
    days = np.arange(16.)
    g = {(f, berth): days*f*10/berth+100*f+7*berth
         for f, berth in product((0., .35, .7), (1, 2, 4))}
    expected = days*5.25
    assert r.interaction(g) == pytest.approx(expected)
    shape = r.curvature(g)
    assert shape["B12"] == pytest.approx(days*3.5-7)
    assert shape["B24"] == pytest.approx(days*1.75-14)
    assert shape["B2_f_step_difference"] == pytest.approx(np.zeros(16))
    assert shape["center_minus_corner_mean"] == pytest.approx(g[.35, 2]-sum(g[k] for k in r.CORNERS)/4)
    result = r.estimate(np.tile(expected[:, None], (1, 4)), blocks=True)
    for block, sl in r.BLOCKS.items():
        check_ci(result[block]["Y_all"], expected[sl].tolist())


def test_seed_and_entrant_weights():
    rows = np.zeros((3, 16, 2, 14))
    rows[..., 0:2] = [[1, 3], [10, 2]]
    rows[..., 4:6] = [[8, 16], [20, 4]]
    rows[..., 4] += np.arange(3)[:, None, None]*12
    daily = r.daily(r.cell_values(rows, False), [4, 12])
    assert daily[0, 0] == pytest.approx((20+3.2)/2)
    assert daily[0, 2] == pytest.approx((36/4+36/12)/2)
    assert daily[0, 3] == pytest.approx(72/16)
    rows[1, 0, 0, 1] += 1
    with pytest.raises(ValueError, match="census"):
        r.cell_values(rows, False)


def test_sensor_tape_and_clean_cache_identity(monkeypatch):
    design = c.Design(360, 75, .5, 1., 1.)
    calls = []

    def track(day, cell, **kwargs):
        calls.append((day, cell, kwargs))
        return registry.make_tape_p4(day, cell, **kwargs)

    monkeypatch.setattr(c, "make_tape_p4", track)
    monkeypatch.setattr(c, "bridge_rows", lambda *args: {})
    info, m, extra = c.header(DAY, design, "unit")
    assert len(calls) == 1 and calls[0][2]["kappa"] == 1.
    for sensor in c.SENSORS.values():
        sim = a.FastSimulator(m, forecast_mode=sensor.factory(c.frozen_calibration()[1.]))
        assert sim.manifest is m and sim.manifest.sha256 == info["manifest_sha256"]
        assert sim.manifest.trips == m.trips and sim.manifest.passengers == m.passengers
    assert len(calls) == 1
    monkeypatch.setattr(c, "_fits", c.frozen_calibration(), raising=False)
    clean = a.episode({}, a.M1, m, None, None)
    checked = c.episode({}, a.M1, m, (design, {a.M1: clean}))
    assert checked.pop("errors")["lead"][0][0] == 5*len(m.trips)
    assert checked == clean
    with pytest.raises(ValueError, match="reconciliation"):
        c.episode({}, a.M1, m, (design, {a.M1: dict(clean, V_core=0)}))


@pytest.mark.parametrize("sensor", [Sensor(), Sensor(calibrated=True)])
def test_hidden_second_link_cannot_change_actions_or_inputs(sensor):
    tape = registry.make_tape_p4(DAY, (360, 75, .5, 1.), kappa=.5)
    target = next(t for t in tape.trips if isinstance(t, physics.SplitTrip))
    other = next(t for t in tape.trips if t.line != target.line and t.line[1:] == target.line[1:])

    def view(unseen):
        trip = replace(target, delay_link2_s=unseen)
        m = replace(tape, trips=tuple(trip if t == target else t for t in tape.trips))
        router = sensor.factory(c.frozen_calibration()[.5])(m, True)
        exposed = router.policy_view
        policy = c.deploy({}, a.M1, None, router)
        encode = Encoder(exposed)
        router.depart(trip, 0, 100)
        router.arrive(trip, 1, 215 + trip.delay_link1_s, 7)
        router.depart(trip, 1, 230 + trip.delay_link1_s, 7)
        obs = router.observe(other, 2, 240 + trip.delay_link1_s, 5, 0)
        assert not hasattr(exposed, "arrivals") and not hasattr(exposed, "pending")
        return obs, vars(exposed), policy(obs), [v.tobytes() for v in encode(obs, True)]
    assert view(-43) == view(75)


def test_error_sufficient_statistics_match_stage41():
    m = registry.make_tape_p4(DAY, (600, 120, .5, 1.))
    sim = a.FastSimulator(m, forecast_mode=Sensor(drop=.5).factory())
    sim.run(c.deploy({}, a.M1, None, sim.tracker), ledger=False)
    totals = c.error_totals(sim.tracker)
    score = sim.tracker.score()
    assert totals["dropped"] == score["dropped"] > 0
    for lead, (n, absolute, square, pairs, wrong) in enumerate(totals["lead"], 1):
        old = score["lead"][str(lead)]
        assert absolute/n == pytest.approx(old["mae"])
        assert np.sqrt(square/n) == pytest.approx(old["rmse"])
        assert (n, pairs, wrong) == (old["n"], old["order_pairs"], old["order_errors"])
    entry = r.error_summary([[[[totals]]] * 16])
    index = {(d, "cell"): (None, {"arm": [totals]}) for d in r.DAYS}
    independent_errors(index, ["cell"], "arm", entry)
    entry["1"]["pairs"] += 1
    with pytest.raises(ValueError):
        independent_errors(index, ["cell"], "arm", entry)


def test_laskaris_event_adapter_preserves_frozen_rule_under_zero_innovation():
    tape = registry.make_tape_p4(DAY, (360, 0, .5, 1.))
    models = {a.LASK: {"selected": {a.LASK: 2.}}}
    decisions = []
    for mode in ("link_one", Sensor(event_only=True).factory()):
        sim = a.FastSimulator(tape, forecast_mode=mode)
        policy = c.deploy(models, a.LASK, None, sim.tracker)
        result = sim.run(policy, ledger=False)
        decisions.append(result["log"])
        # The periodic zero-noise day can have no positive holds. Force a
        # trunk gap imbalance to exercise the upper clip and projection.
        obs = next(row for row in result["log"] if row["stop_index"] == 3)
        assert policy(dict(obs, onboard=0, g_minus=1, g_plus=300)) == 60
    assert decisions[0] == decisions[1]


def test_metadata_contract_has_no_day_access(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("contract must be metadata only")

    for owner, attr in ((registry, "make_tape_p4"), (registry.pilot, "make_tape"),
                        (physics, "generate"), (physics, "build_manifest"), (a.torch, "load")):
        monkeypatch.setattr(owner, attr, forbidden)
    spec = p5.build("2026-12-21T00:00:00+00:00")
    assert not spec["authorization"] and spec["status"] == "SEALED_HOLD"
    assert spec["design"]["days"] == list(range(15001, 15101))
    assert spec["design"]["day_cells_per_policy"] == 1600 and spec["design"]["df"] == 99
    assert spec["rng"]["confirmation_donors"] == list(range(15901, 16001))
    assert spec["candidate"]["seeds"] == list(range(45, 55))
    assert spec["candidate"]["validation_days"] == list(range(11201, 11209))
    assert [row["D_jd"] for row in spec["primary"]["tests"]] == [
        "A_d(M)", "A_d(B0-B1)", "1+A_d(M1-B1)", "A_d(O4-B1)", "S_d(M)",
        "S_d(B0-B1-0.8*M)", "S_d(M0-B1-0.8*M)"]
    assert spec["primary"]["alpha"] == .025 and spec["native"]["episodes"] == 80
    assert spec["native"]["days"] == spec["design"]["days"][:10]
    assert spec["safety"]["max_harm_s"] == 5 and spec["safety"]["max_completion_loss_pp"] == .10
    assert len(spec["code"]) == 4 and spec["pilot_encoder_sha256"].startswith("e6aa492f")


def test_evidence_and_contract_tamper_detection(tmp_path):
    packed = r.encode([1, 2, 3])
    assert r.decode(packed) == [1, 2, 3]
    with pytest.raises(ValueError):
        r.decode(dict(packed, sha256="0"*64))
    path = tmp_path/"contract.json"
    contract = p5.build("2026-12-21T00:00:00+00:00")
    path.write_bytes(p5.encode(contract))
    assert p5.verify(path) == p5.file_sha(path)
    contract["primary"]["tests"].reverse()
    path.write_bytes(p5.encode(contract))
    with pytest.raises(ValueError):
        p5.verify(path)


def test_released_report_and_byte_exact_markdown():
    path = r.DEST.with_suffix(".json")
    assert path.stat().st_size < 15_000_000
    report = json.loads(path.read_bytes())
    assert p5.verify() == report["contract_sha256"]
    assert report["coverage"]["B"]["scored"] == 48896
    assert report["coverage"]["C"]["scored_ETA"] == 20480
    assert report["coverage"]["C"]["reused"] == 5120
    assert r.render(report).encode() == r.DEST.with_suffix(".md").read_bytes()

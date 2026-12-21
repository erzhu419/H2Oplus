"""Coverage, observation semantics and independent arithmetic for Panel 4C noisy ages."""

from fractions import Fraction
import json
from statistics import mean
from types import SimpleNamespace

import numpy as np
import pytest

from . import age_replay as replay, age_sensitivity as age
from . import panel4a as a, panel4c as c, report_panel4b_4c as report

a.worker_init()


def test_zero_quality_preserves_real_arrival_trigger():
    tape = a.tape(a.FRESH_DEV_P4[0], a.STRESS[0])
    trip = tape.trips[0]
    rival = next(t for t in tape.trips if t.line != trip.line and t.line[1:] == trip.line[1:])
    factory = c.SENSORS["q00"].factory(c.frozen_calibration()[1.])

    def reading(arrival):
        router = factory(tape, True)
        router.depart(trip, 0, 100)
        router.observe(rival, 2, arrival-1, 5, 0)
        view = router.policy_view
        assert view.last_stop_index[trip.bus_id] == 0
        router.arrive(trip, 1, arrival, 7)
        router.observe(rival, 2, arrival+1, 5, 0)
        assert view.last_stop_index[trip.bus_id] == 1
        return view.last_event_time[trip.bus_id], view.eta[trip.bus_id][2]

    # Moving the real event moves delivery while the synthetic clock stays fixed.
    assert reading(215) == reading(235)


def test_age_floor_changes_only_the_selected_age_column():
    m = a.tape(a.FRESH_DEV_P4[0], a.STRESS[0])
    view = c.SENSORS["q00"].factory(c.frozen_calibration()[1.])(m, True).policy_view
    focal = m.trips[0]
    rival = next(t for t in m.trips if t.line != focal.line and t.line[1:] == focal.line[1:])
    now = 300
    view.last_event_time[rival.bus_id] = now + 22.792
    obs = view.observe(focal, 2, now, 15, 0)
    raw = replay.AgeEncoder(view, False)
    clipped = replay.AgeEncoder(view, True)
    before = raw(obs, True)
    after = clipped(obs, True)
    assert raw.incidence == clipped.incidence
    assert raw.incidence["negative"] == raw.incidence["negative_rival"] == 1
    assert before[1][:, 1].min() * obs["headway_s"] == pytest.approx(-22.792)
    assert view.last_event_time[rival.bus_id] == now + 22.792
    before[1][:, 1] = np.maximum(before[1][:, 1], 0.)
    for x, y in zip(before, after):
        np.testing.assert_array_equal(x, y)


def test_age_control_does_not_shift_mpc_predictions():
    view = SimpleNamespace(last_event_time={"old": 1, "synthetic": 12}, eta={"synthetic": {3: 40}})
    read = replay.clamp_mpc(lambda obs: view.last_event_time, view)
    assert read({"time": 5}) == {"old": 1, "synthetic": 5}
    assert view.eta == {"synthetic": {3: 40}}


def test_age_replay_scope_and_equal_cell_pairing():
    assert {cell.origin for cell in replay.PLAN} == set(a.BRIDGE)
    assert [cell.origin for cell in age.STRESS] == list(a.STRESS)
    assert sum(map(len, replay.PLAN.values())) * len(a.FRESH_DEV_P4) == 3136
    assert len(age.STRESS)*len(replay.LIVE)*len(replay.REGIMES)*len(a.FRESH_DEV_P4) == 256
    example = [dict(baseline=[10, 1, 1, 0, 0, 0], clamped=[10, 1, 0, 0, 1, 0], changed_holds=1),
               dict(baseline=[20, 2, 0, 0, 0, 0], clamped=[20, 2, 0, 1, 1, 0], changed_holds=1)]
    result = age._paired(example)
    assert result["exact"] == dict(Y_core="-1/40", Y_bg="1/2", Y_all="1/44")
    example[1]["clamped"][0] = 10
    with pytest.raises(ValueError, match="passenger"):
        age._paired(example)


def test_age_report_reconciles_unclamped_observations_and_paired_welfare():
    record = json.loads(report.DEST.with_suffix(".json").read_bytes())["age_sensitivity"]
    evidence = report.decode(record["evidence"])
    assert len(evidence) == 16*16
    for q, expected in (("q05", (679, 370)), ("q00", (881, 487))):
        probe = record["incidence"]["H360"][q][a.B1 + "@42"]
        assert probe["decisions"] == 8960
        assert (probe["negative"], probe["negative_rival"]) == expected
        for policy in (a.M1, a.B1):
            rows = [rows[q+"/"+k] for info, rows in evidence if c.Design(*info["cell"]) in age.STRESS
                    for k in a.keys(policy)]
            paired = record["paired"]["Stressed"][q][policy]
            assert len(rows) == paired["pairs"] == 32*len(a.keys(policy))
            if policy == a.M1:
                assert all(row["baseline"] == row["clamped"] for row in rows)
            for outcome in ("Y_core", "Y_all"):
                def cost(ledger):
                    n, b, wc, wb, vc, vb = ledger[:6]
                    if outcome == "Y_core":
                        return Fraction(2*wc+vc, n)
                    return Fraction(2*(wc+wb)+vc+vb, n+b)
                delta = mean(cost(row["clamped"]) for row in rows) - mean(cost(row["baseline"]) for row in rows)
                assert Fraction(paired["exact"][outcome]) == delta
                assert paired["delta"][outcome] == float(delta)

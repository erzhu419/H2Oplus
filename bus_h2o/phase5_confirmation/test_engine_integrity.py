"""Development-only donor and raw handoff regressions for both service engines."""

from dataclasses import FrozenInstanceError, replace
from unittest.mock import patch

import pytest

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b.manifest import ServiceTracker
from bus_h2o.phase3_comparators import d1_mpc
from bus_h2o.phase4_applicability.protocol_p4 import make_tape_p4
from . import engines
from .contract_gate import B1, DRY, M0, M1, STRESS, authorize
from .provenance import contract, digest


@pytest.fixture(scope="module")
def permission():
    return authorize("dry_run")


@pytest.mark.parametrize("cell,substitute", [(STRESS[0], "sigma_45"), (STRESS[1], "sigma_75")])
def test_wrong_noise_and_tampered_history(permission, cell, substitute):
    job = (DRY[0], cell, M1, None)
    recipient = engines.generate(permission, "recipient", job[0], cell)
    donor = engines.generate(permission, "donor", job[0]+900, cell)
    wrong_cell = (cell[0], substitute, *cell[2:])
    wrong = make_tape_p4(job[0]+900, wrong_cell)
    assert any(x.delay_s != y.delay_s for x, y in zip(donor.trips, wrong.trips))
    trips = tuple(replace(x, delay_s=y.delay_s) for x, y in zip(donor.trips, wrong.trips))
    with pytest.raises(ValueError):
        engines.align(recipient, replace(donor, trips=trips), job)
    aligned = engines.align(recipient, donor, job)
    tracker = ServiceTracker(recipient, forecast_mode="link_one")
    history = engines.History(aligned, job)
    engines._fast(permission, job, aligned, history=history)
    history.match(job, tracker, recipient)
    bound = history.binding
    assert bound.donor_manifest_digest == aligned.sha256
    assert bound.unaligned_manifest_digest == donor.sha256
    assert bound.recipient_manifest_digest == recipient.sha256
    with pytest.raises(FrozenInstanceError):
        bound.generating_policy = B1
    for field, value in (("cell", wrong_cell), ("generating_policy", B1), ("fit_seed", 45),
                         ("dispatch_phase", bound.dispatch_phase+1), ("roster_digest", "0"*64),
                         ("donor_manifest_digest", "0"*64), ("donor_day", job[0]+901)):
        history._binding = replace(bound, **{field: value})
        with pytest.raises(ValueError):
            history.match(job, tracker, recipient)


def test_strict_history_through_recipient_read(permission):
    day, cell = DRY[0], STRESS[1]
    job = day, cell, M1, None
    recipient = engines.generate(permission, "recipient", day, cell)
    other = engines.align(recipient, engines.generate(permission, "donor", day+900, cell), job)
    history = engines.History(other, job)
    engines._fast(permission, job, other, history=history)
    sim = FastSimulator(recipient, forecast_mode="link_one")
    obs = sim.next_decision()
    while obs["stop_index"] not in engines.CONTROL_STOPS:
        sim.apply_hold(0)
        obs = sim.next_decision()
    assert obs["time"] == 455
    history.match(job, sim.tracker, recipient)
    history(obs, sim.tracker)
    line = history.timeline["B_EB_000"]
    sentinel, launch = line[:2]
    assert sentinel[0] == float("-inf") and launch[0] == 501
    line[0] = (obs["time"], *sentinel[1:])
    # Check the already matched reader before a new match can clear it.
    for check in (lambda: history(obs, sim.tracker), lambda: history._check(job),
                  history.fingerprint, lambda: history.match(job, sim.tracker, recipient),
                  lambda: engines.bind(permission, job, sim.tracker, history, recipient)):
        with pytest.raises(ValueError, match="donor sentinel"):
            check()
    line[0] = sentinel
    for t in (float("nan"), float("inf"), -1, line[2][0]+1):
        line[1] = (t, *launch[1:])
        with pytest.raises(ValueError, match="donor chronology"):
            history.fingerprint()
    for slot in (-1, len(history.snapshots[launch[1]])):
        line[1] = (*launch[:2], slot)
        with pytest.raises(ValueError, match="donor snapshot index"):
            history.fingerprint()
    line[1] = launch
    history.match(job, sim.tracker, recipient)
    eta, departures = history.snapshots[launch[1]][0][0], history.departures["B_EB", 0]
    for table, index, change in ((line, 1, (launch[0]-1, *launch[1:])),
                                 (line, 1, (*launch[:2], 0)), (eta, 0, eta[0]+1),
                                 (departures, 0, departures[0]+1)):
        original = table[index]
        table[index] = change
        with pytest.raises(ValueError, match="changed donor history"):
            history(obs, sim.tracker)
        table[index] = original
    history.match(job, sim.tracker, recipient)


def test_m1_cannot_populate_b1_history(permission):
    day, cell = DRY[0], STRESS[1]
    m1, b1 = (day, cell, M1, None), (day, cell, B1, 45)
    recipient = engines.generate(permission, "recipient", day, cell)
    donor = engines.generate(permission, "donor", day+900, cell)
    aligned = engines.align(recipient, donor, b1)
    with pytest.raises(ValueError):
        engines.History(aligned, m1)
    history = engines.History(aligned, b1)
    with pytest.raises(ValueError):
        engines._fast(permission, m1, aligned, history=history)
    # A caller using the frozen simulator directly cannot certify a mislabeled history.
    sim = FastSimulator(aligned, forecast_mode="link_one")
    sim.tracker = history
    sim.run(d1_mpc.make_policy(M1, history))
    tracker = ServiceTracker(recipient, forecast_mode="link_one")
    with pytest.raises(ValueError):
        history.match(b1, tracker, recipient)
    with pytest.raises(ValueError):
        engines._fast(permission, b1, aligned, history=history)


@pytest.fixture(scope="module", params=("fast", "native"))
def handoff(permission, request):
    job = (DRY[0], STRESS[1], M0, None)
    tape = engines.generate(permission, "recipient", job[0], job[1])
    run = engines._fast if request.param == "fast" else engines._native
    with patch.object(engines, "_handoff", wraps=engines._handoff) as observe:
        accepted = run(permission, job, tape)
        raw = observe.call_args.args[1]
    full = engines._handoff(tape, raw)
    assert engines.evidence(tape, full) == accepted
    return tape, raw, full


def test_raw_handoff_mutations(handoff):
    tape, raw, full = handoff
    for result, validate in ((raw, engines._handoff), (full, engines.evidence)):
        visits = result["log"]
        with pytest.raises(ValueError):
            validate(tape, dict(result, log=visits[::-1]))
        with pytest.raises(ValueError):
            validate(tape, dict(result, log=[dict(visits[0], hold=123456), *visits]))
        boards, exits, denied = result["passenger_ledger"]
        with pytest.raises(ValueError):
            validate(tape, dict(result, passenger_ledger=(dict(boards, extra=1), exits, denied),
                                passenger_carrier=dict(result["passenger_carrier"], extra="unknown")))
        with pytest.raises(ValueError):
            validate(tape, {k: v for k, v in result.items() if k not in ("teleports", "missed_alightings")})
        for field in ("teleports", "missed_alightings", "warnings", "premature_departures"):
            if field in result:
                with pytest.raises(ValueError):
                    validate(tape, {k: v for k, v in result.items() if k != field})
                for value in (False, -1, 0.0, None):
                    with pytest.raises(ValueError):
                        validate(tape, dict(result, **{field: value}))


def test_exact_passenger_maps(handoff):
    tape, raw, full = handoff
    for result, validate in ((raw, engines._handoff), (full, engines.evidence)):
        maps = (*result["passenger_ledger"], result["passenger_carrier"])
        for index, original in enumerate(maps):
            for extra in (False, True):
                changed = original.copy()
                if extra:
                    changed["unknown"] = 1
                else:
                    del changed[next(iter(changed))]
                records = list(maps)
                records[index] = changed
                with pytest.raises(ValueError):
                    validate(tape, dict(result, passenger_ledger=tuple(records[:3]),
                                        passenger_carrier=records[3]))


def test_passenger_service_windows_and_drain(handoff):
    tape, raw, full = handoff
    pid = "p0000000"
    for result, validate in ((raw, engines._handoff), (full, engines.evidence)):
        boards, exits, denied = result["passenger_ledger"]
        carriers = result["passenger_carrier"].copy()
        assert (carriers[pid], boards[pid], exits[pid]) == ("A_EB_000", 207, 942)
        carriers[pid] = "A_EB_020"
        with pytest.raises(ValueError, match="carrier service window"):
            validate(tape, dict(result, passenger_carrier=carriers))
        with pytest.raises(ValueError, match="carrier service window"):
            validate(tape, dict(result, passenger_ledger=(boards, dict(exits, p0000000=14400), denied)))
        onboard = exits.copy()
        if result is raw:
            del onboard[pid]
        else:
            onboard[pid] = None
        with pytest.raises(ValueError, match="onboard after service drain"):
            validate(tape, dict(result, passenger_ledger=(boards, onboard, denied), onboard_combined=1,
                                completed_combined=result["completed_combined"]-1))


@pytest.mark.parametrize("index,later,earlier,times", [
    (0, "p0000004", "p0000002", (211, 209)),
    (1, "p0000001", "p0000003", (1002, 944)),
], ids=["boarding", "alighting"])
def test_opposing_passenger_clock_shifts(handoff, index, later, earlier, times):
    tape, raw, full = handoff
    people = {p.pid: p for p in tape.passengers}
    assert people[later].cohort_tag == people[earlier].cohort_tag
    stops = {(v["bus_id"], v["stop_id"]): v for v in engines._check_visits(tape, raw).values()}
    for result, validate in ((raw, engines._handoff), (full, engines.evidence)):
        maps = list(result["passenger_ledger"])
        clocks = maps[index] = maps[index].copy()
        assert (clocks[later], clocks[earlier]) == times
        clocks[later] += 1
        clocks[earlier] -= 1
        # The two changes cancel in both cohort accounts and remain inside each service window.
        assert clocks[later] + clocks[earlier] == sum(times)
        for pid in (later, earlier):
            person = people[pid]
            visit = stops[result["passenger_carrier"][pid], (person.origin_stop, person.dest_stop)[index]]
            assert visit["arrival_time"] <= clocks[pid] <= visit["departure_time"]
            if pid == later:
                assert visit["last_exchange"] == clocks[pid] - 1
                assert visit["departure_time"] == clocks[pid] + 2
        with pytest.raises(ValueError, match="last exchange mismatch"):
            validate(tape, dict(result, passenger_ledger=tuple(maps)))


def test_empty_visits_and_terminal_clearance(handoff):
    tape, raw, full = handoff
    for result, validate in ((raw, engines._handoff), (full, engines.evidence)):
        log = result["log"].copy()
        i = next(i for i, v in enumerate(log) if v["last_exchange"] is None)
        log[i] = dict(log[i], last_exchange=log[i]["arrival_time"])
        with pytest.raises(ValueError, match="last exchange mismatch"):
            validate(tape, dict(result, log=log))

        terminals = result["terminal_log"].copy()
        visit = next(v for v in terminals.values() if v["last_exchange"] is not None
                     and v["decision_time"] < v["departure_time"])
        assert visit["departure_time"] == visit["last_exchange"] + 3
        terminals[visit["bus_id"]] = dict(visit, last_exchange=None)
        with pytest.raises(ValueError, match="last exchange mismatch"):
            validate(tape, dict(result, terminal_log=terminals))
        terminals[visit["bus_id"]] = dict(visit, departure_time=visit["last_exchange"] + 2)
        with pytest.raises(ValueError, match="exchange clearance"):
            validate(tape, dict(result, terminal_log=terminals))


def test_permitted_contract_episode_view(handoff):
    tape, raw, full = handoff
    row = engines.evidence(tape, full)
    before = digest(row)
    view = engines.contract_episode_view(row)
    assert list(view) == contract()["output_schema"]["fields"] and len(view) == 20
    assert engines.contract_episode_view(row) == view and digest(row) == before
    boards, exits, _ = raw["passenger_ledger"]
    for cohort, tag in (("core", "core"), ("bg", "background")):
        riders = [p for p in tape.passengers if (p.cohort_tag == "core") == (cohort == "core")]
        for name in ("N", "completed", "Y", "R", "denials"):
            assert view[name + "_" + cohort] == raw[name + "_" + tag]
        assert view["W_" + cohort] == sum(boards.get(p.pid, 14400) - p.depart_time for p in riders)
        assert view["V_" + cohort] == sum(exits.get(p.pid, 14400) - boards.get(p.pid, 14400)
                                         for p in riders)
        assert view["unserved_" + cohort] == len(riders) - raw["completed_" + tag]
    assert view["Y_all"] == raw["Y_combined"]
    assert view["bus_hours"] == raw["bus_hours"] == row["bus_seconds"] / 3600
    assert view["peak_active"] == raw["peak_active_vehicles"]
    assert view["service_failures"] == 0

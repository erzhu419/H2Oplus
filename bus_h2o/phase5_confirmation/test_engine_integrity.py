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

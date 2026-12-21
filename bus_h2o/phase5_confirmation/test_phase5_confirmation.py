"""No fixtures call a protected generator, outcome cache or historical planning ledger."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b.manifest import NetworkBManifest, Passenger, ServiceTracker, Trip
from bus_h2o.network_b_pilot1c import protocol as pilot, trainer
from bus_h2o.network_b_pilot1c.features import Encoder
from bus_h2o.network_b_pilot1c.model import predict, tensor_batch
from bus_h2o.phase4_applicability import protocol_p4
from . import attestation, audit_p5, contract_gate as gate, engines, reducer, runner, student
from . import train_prospective as training
from .contract_gate import CELLS, DRY, M0, M1, O4, STRESS
from .ledger import Ledger
from .provenance import (ART, B0, B1, DIAG, MANIFEST, PIN, SEEDS, WEIGHTS, canonical,
                         contract, digest, file_sha, strict, verify_inputs)
from .render import markdown

torch.set_num_threads(1)


@pytest.fixture(scope="session")
def permission():
    return gate.authorize("dry_run")


def test_preflight_and_external_manifest(permission):
    m = training.validated(gate.state(permission, ("dry_run",))[3])
    assert m["inputs"] == verify_inputs()
    assert training.REPORT.read_text() == training.training_report(m, file_sha(MANIFEST))
    assert len(training.replay_all(file_sha(MANIFEST))) == 20
    assert sum(len(p["episodes"]) for r in m["training"] for p in r["history"]) == 800
    assert all(p.stat().st_mode & 0o777 == 0o444 for p in WEIGHTS.iterdir())


@pytest.mark.parametrize("raw", ['{"x":1,"x":2}', '[NaN]', '[Infinity]', '{"cost":1e800}'])
def test_strict_json(raw):
    with pytest.raises(ValueError):
        strict(raw)


def test_closed_before_dispatch(monkeypatch):
    def trap(*a, **kw):
        pytest.fail("execution reached prohibited boundary")

    monkeypatch.setattr(gate, "RELEASE", ART/"absent-release.json")
    for module, name in ((runner, "ProcessPoolExecutor"), (engines, "stochastic_manifest"),
                         (runner, "Ledger"), (engines, "run_sumo_episode"), (runner, "plan")):
        monkeypatch.setattr(module, name, trap)
    for mode in ("execute", "report"):
        with pytest.raises(PermissionError):
            runner.main([mode])
        with pytest.raises(SystemExit):
            runner.main([mode, "--offset", "1"])
    for role in ("recipient", "donor"):
        with pytest.raises(PermissionError):
            engines.generate(gate.Permission(), role, DRY[0], STRESS[0])
    with pytest.raises(PermissionError):
        runner.sealed(gate.Permission())


def test_partial_tamper_and_alias_rejections(permission, monkeypatch):
    c = contract()
    for day in c["design"]["days"] + c["rng"]["confirmation_donors"]:
        for validate in (pilot.validate_seed, protocol_p4.authorize):
            with pytest.raises(ValueError):
                validate(day)
    for role, day in (("recipient", 14001), ("donor", 14901)):
        for bad in (True, float(day), str(day), day+2, 28902-day):
            with pytest.raises(ValueError):
                gate.check_day(permission, role, bad, STRESS[0])
        with pytest.raises(ValueError):
            gate.check_day(permission, role, day, (360, "sigma_75", .5, 1))
        with pytest.raises(ValueError):
            gate.check_day(permission, "live", day, STRESS[0])
        for x in (True, 1., "1", 14001):
            with pytest.raises(ValueError):
                gate.check_release(dict(authorized_for_sealed_execution=True, contract_sha256=PIN,
                                        release_token="u", run_id="dry", allowlists={role: [x]}), c)
    for bad in ((M1, 45), ("M1", None), (B1, 45.), (B1, True), (B0, 45)):
        with pytest.raises(ValueError):
            gate.check_job(permission, (14001, STRESS[0], *bad))
    with pytest.raises(ValueError):
        gate.check_commit("feat/route-a-overhaul")
    with pytest.raises(ValueError):
        gate.check_release({"authorized_for_sealed_execution": True, "contract_sha256": "0"*64}, c)
    with pytest.raises(ValueError):
        training.inventory("0"*64)
    original = training.file_sha
    monkeypatch.setattr(training, "file_sha", lambda p: "0"*64 if p.suffix == ".pt" else original(p))
    with pytest.raises(ValueError, match="checkpoint"):
        training.inventory(file_sha(MANIFEST))


def test_exact_allowlists_and_dirty_commit(monkeypatch):
    # Use a toy authorization registry with development ordinals on both paths.
    c = dict(design=dict(days=[14001, 14002]), rng=dict(confirmation_donors=[14901, 14902]),
             native=dict(days=[14001, 14002]))
    for key, invalid in (("recipients", [True, 14002]), ("donors", [14901., 14902]),
                         ("recipients", [14001, 14001]), ("donors", [14901]),
                         ("donor_offset", 0), ("native_days", [14001]), ("cells", list(STRESS)),
                         ("references", ["M0"]), ("seeds", list(SEEDS[:-1]))):
        fields = dict(gate.scope(c), **{key: invalid})
        with pytest.raises(ValueError, match="partial"):
            gate.check_release(dict(authorized_for_sealed_execution=True, contract_sha256=PIN,
                                    run_id="fixture", release_token="fixture", allowlists=fields), c)
    monkeypatch.setattr(gate, "_git", lambda *args: "a"*40 if args[0] == "rev-parse" else "dirty")
    with pytest.raises(ValueError):
        gate.check_commit("a"*40)


def test_detached_signature_and_contract_tamper(monkeypatch):
    from . import provenance as prov
    with TemporaryDirectory(dir=ART) as tmp:
        file = Path(tmp)/"fixture.json"
        file.write_bytes(prov.CONTRACT.read_bytes()+b" ")
        monkeypatch.setattr(prov, "CONTRACT", file)
        with pytest.raises(ValueError):
            contract()
        receipt = strict(attestation.RECEIPT.read_bytes())
        receipt["payload"]["purpose"] = "mutated"
        file.write_bytes(canonical(receipt))
        with pytest.raises(ValueError):
            attestation.verify(file)


def test_alias_and_invalid_menu():
    for alias in ((B1, B1, "teacher.npz", True), (B0, B0, "teacher_L0.npz", True),
                  (B1, "BC_MPC_student", "teacher_L0.npz", True),
                  (B1, "BC_MPC_student", "teacher.npz", False)):
        with pytest.raises(ValueError):
            student.guard(45, *alias)
    menu = np.array([[0, 15, 30, 45, 60, -1, -1]])
    for idx in (-1, 5, 7):
        with pytest.raises(ValueError):
            student.validate_menu(menu, np.array([idx]))


def fixture_pair():
    c = pilot._PilotConfig(seed=14001, flexible_share=.7)
    own = Trip("A_EB_000", "A_EB", 0, c.route("A_EB"))
    rival = Trip("B_EB_000", "B_EB", 180, c.route("B_EB"))
    sim = ServiceTracker(NetworkBManifest(c, (own, rival), ()), forecast_mode="link_one")
    encoder = Encoder(sim)
    sim.arrive(rival, 1, 320, 31)
    obs = sim.observe(own, 2, 345, 5, 0)
    return tuple(encoder(obs, live) for live in (False, True))


@pytest.mark.parametrize("arm", [B0, B1])
def test_first_update_against_real_offline(arm, monkeypatch):
    pair = fixture_pair()
    name, teacher, live = student.ALIASES[arm]
    archive = student.guard(45, arm, name, teacher, live)
    assert not np.array_equal(pair[0][1], pair[1][1])
    assert np.array_equal(pair[0][0], pair[1][0])
    for i in (1, 2):
        assert np.array_equal(pair[0][i][:4], pair[1][i][:4])
    sample = SimpleNamespace(actions=np.array([1, 2, 0]), observations=[pair]*3)
    norm = ([0.]*4, [1.]*4)
    trainer._setup(45)
    model = trainer._new_model(name, norm)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    batch = torch.randint(3, (256,))
    features = tensor_batch([pair[int(live)]]*256)
    local, vehicles, valid, phi, _, menu, ref = features
    scores = model.advantages(local, vehicles, valid, phi, ref)[:, :, 0]
    loss = torch.nn.functional.cross_entropy((-scores).masked_fill(menu < 0, -torch.inf),
                                            torch.from_numpy(sample.actions)[batch])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    expected = predict(model, pair[int(live)], scores_only=True)
    original = trainer._step

    class Stop(Exception):
        pass

    def compare_step(actual_loss, optimizer, net, *, clip):
        assert clip is False and torch.equal(actual_loss, loss)
        original(actual_loss, optimizer, net, clip=clip)
        assert all(torch.equal(x, y) for x, y in zip(model.parameters(), net.parameters()))
        idx, values = predict(net, pair[int(live)], scores_only=True)
        assert idx == expected[0] and np.array_equal(values, expected[1])
        raise Stop

    monkeypatch.setattr(trainer, "_training_archive", lambda _: [sample])
    monkeypatch.setattr(trainer, "_step", compare_step)
    for method in ("_targets", "_physical_targets", "_online", "_rollout", "_checkpoint"):
        monkeypatch.setattr(trainer, method, student.forbidden)
    with pytest.raises(Stop):
        trainer._offline((name, 45, None, archive, norm))


def test_causality_and_reference_tie():
    outputs = []
    model = trainer.ResidualQ()
    for delay, pressure in ((-90, .6), (150, 1.)):
        c = pilot._PilotConfig(seed=14001, pressure_multiplier=pressure)
        own = Trip("a", "A_EB", 0, c.route("A_EB"))
        rival = Trip("b", "B_EB", 180, c.route("B_EB"), delay)
        tr = ServiceTracker(NetworkBManifest(c, (own, rival), ()), forecast_mode="link_one")
        encoder = Encoder(tr)
        tr.launch(rival, 180)
        tr.arrive(rival, 0, 186)
        tr.depart(rival, 0, 190, 4)
        obs = tr.observe(own, 2, 240, 15, 0)
        row = encoder(obs, True)
        outputs.append((obs, [x.tobytes() for x in row], predict(model, row)[0]))
        tr.arrive(rival, 1, 190+c.travel_s(1, delay), 4)
    assert outputs[0] == outputs[1]
    model.reference_only = True
    changed = (*row[:-1], np.int64(2))
    assert predict(model, changed, scores_only=True)[0] == 2


def test_simultaneous_events():
    c = pilot._PilotConfig(seed=14001)
    t = Trip("own", "A_EB", 0, c.route("A_EB"))
    other = Trip("other", "B_EB", 10, c.route("B_EB"))
    ps = tuple(Passenger(str(i), i, t.stops[0], t.stops[-1], (t.line,), "core", "through")
               for i in (6, 8, 9, 10))
    sim = FastSimulator(NetworkBManifest(c, (t, other), ps), forecast_mode="link_one")
    obs = sim.next_decision()
    assert obs["time"] == 10 and sim.boarded == {"6": 7, "8": 9}
    assert sim.waiting[t.stops[0]] == ["9"] and "other" not in sim.launched
    assert pilot.menu(obs) == (0,)
    result = sim.run(pilot.own_skip6)
    assert 4*result["W_core"] == sum(sim.boarded[p.pid]-p.depart_time for p in ps)


def test_donor_alignment_and_pilot_equivalence(permission):
    cell = STRESS[0]
    recipient = engines.generate(permission, "recipient", 14001, cell)
    other = engines.generate(permission, "donor", 14901, cell)
    p4 = protocol_p4.make_tape_p4(14001, cell)
    assert (recipient.trips, recipient.passengers) == (p4.trips, p4.passengers)
    for day in DRY:
        for c in STRESS:
            actual = engines.generate(permission, "recipient", day, c)
            baseline = protocol_p4.make_tape_p4(day, c)
            assert actual.trips == baseline.trips and actual.passengers == baseline.passengers
            assert replace(actual, config=baseline.config) == baseline
    aligned = engines.align(recipient, other, cell)
    assert aligned.passengers == other.passengers
    assert [x.delay_s for x in aligned.trips] == [x.delay_s for x in other.trips]
    job = (14001, cell, B1, 45)
    h = engines.History(aligned, job)
    tr = ServiceTracker(recipient, forecast_mode="link_one")
    h.match(job, tr)
    for wrong in ((14002, cell, B1, 45), (14001, cell, M1, None), (14001, cell, B1, 46),
                  (14001, (360, "sigma_45", .5, 1.), B1, 45)):
        with pytest.raises(ValueError):
            h.match(wrong, tr)
    for wrong in (replace(other, config=replace(other.config, seed=14902)),
                  replace(other, trips=(replace(other.trips[0], depart_time=0), *other.trips[1:]))):
        with pytest.raises(ValueError):
            engines.align(recipient, wrong, cell)
    tr.origin += 1
    with pytest.raises(ValueError):
        h.match(job, tr)


@pytest.mark.parametrize("cycle,now", [(0, 1), (-1, 13500)])
def test_strict_donor_prefix_and_own_tokens(permission, cycle, now):
    cell = STRESS[1]
    tape = engines.generate(permission, "recipient", DRY[0], cell)
    other = engines.align(tape, engines.generate(permission, "donor", 14901, cell), cell)
    h = engines.History(other, (14001, cell, B1, 45))
    tracker = ServiceTracker(tape, forecast_mode="link_one")
    encode = Encoder(tracker)
    a = [t for t in tape.trips if t.line == "A_EB"][cycle]
    b = [t for t in other.trips if t.line == "B_EB"][cycle]
    obs = tracker.observe(a, 2, now, 12, 2)
    own = encode(obs, True)
    h.arrive(b, 1, now-1, 19)
    first, view = h(obs, tracker)
    row = encode(first, True, tracker=view)
    h.arrive(b, 2, now, 50)
    h.depart(b, 2, now+1, 3)
    again, view2 = h(obs, tracker)
    assert first == again and view2.last_load[b.bus_id] == 19
    assert all(np.array_equal(x, y) for x, y in zip(row, encode(again, True, tracker=view2)))
    assert np.array_equal(own[0], row[0])
    assert all(np.array_equal(own[i][:4], row[i][:4]) for i in (1, 2))
    assert all(first[k] == v for k, v in obs.items() if k not in ("g_plus", "g_minus", "competing_eta"))


def test_boundary_and_stopping():
    for n in (1000, 320000, 115200):
        assert reducer.limits(5*n, n//1000, n) == (False, False)
        assert reducer.limits(5*n+1, n//1000+1, n) == (True, True)
    rows = reducer.sequence(np.array([[0.]*100]+[[1.]*100]*6))
    trial = reducer.sequence(np.array([np.arange(100)-60.] + [np.arange(100)+10.]*6))
    assert not any(r["formal"] for r in trial)
    assert all(r["adjusted_p"] == trial[0]["p"] for r in trial)
    assert all(r["constant"] and r["p"] is None and not r["formal"] for r in rows)
    assert rows[0]["lower"] == 0 and all(r["exploratory"] for r in rows[1:])
    with pytest.raises(ValueError):
        reducer.sequence([[1.]*99]*7)
    bad = np.ones((7, 100))
    bad[0, 1] = np.nan
    with pytest.raises(ValueError):
        reducer.sequence(bad)


def test_worker_reordering_and_crash():
    jobs = [(d, STRESS[0], M0, None) for d in DRY]
    hashes = []
    with TemporaryDirectory(dir=ART) as tmp:
        for i, order in enumerate((jobs, jobs[::-1])):
            path = Path(tmp)/str(i)
            with Ledger(path, PIN, b"fixture") as log:
                log.append("start", job=order[0])
            with Ledger(path, PIN, b"fixture") as log:
                log.recover()
                for job in order:
                    row = dict(key=runner.bundle(job, ())[0], W=job[0])
                    log.append("start", job=job)
                    log.append("result", job=job, rows=[row])
                    with pytest.raises(ValueError, match="conflict"):
                        log.append("result", job=job, rows=[dict(row, W=0)])
                hashes.append(digest([log.rows[k] for k in sorted(log.rows)]))
                log.append("complete")
            with Ledger(path, PIN, b"fixture", readonly=True) as log:
                assert len(log.rows) == 2 and log.closed
            with path.open("ab") as f:
                f.write(b"{")
            with pytest.raises(ValueError):
                with Ledger(path, PIN, b"fixture"):
                    pass
    assert hashes[0] == hashes[1]


def algebraic():
    """100 artificial ordinals and their independent synthetic partners, no manifests."""
    days = tuple(range(1, 101))
    sources = {(arm, fit): digest([arm, fit]) for arm in (B0, B1) for fit in SEEDS}
    m = dict(training=[dict(public=a, seed=s, checkpoint=dict(sha256=v)) for (a, s), v in sources.items()],
             inputs={"archives": {"GBDT_MPC_student_L1_20.npz": PIN}})
    sources[gate.TREE, None] = PIN
    rows = {}
    for key in audit_p5.expected(days, False):
        role, d, cell, arm, seed, engine, donor = key
        trips = 4*(12600//cell[0])
        row = dict(key=key, manifest_sha256=digest([donor if role == "donor" else d, cell]),
                   checkpoint_sha256=sources.get((arm, seed)), history_sha256=PIN if donor else None,
                   visits=trips*10, opportunities=trips*4, passengers=round(trips*40*cell[-1]),
                   bus_seconds=1000, peak_fleet=2, passengers_sha256=PIN, visits_sha256=PIN,
                   failures=dict(warnings=0, teleports=0, missed_alightings=0, premature_departures=0))
        for tag, scale in (("core", 4), ("bg", 3)):
            n = row["passengers"]*scale//7
            offset = {M0: 3, M1: 1, B0: 3, B1: 1, O4: 2}.get(arm, 1)
            ride = (200+offset)*n + (d*(seed or offset)+cell[0]) % 251
            if seed == 54 and arm == B1 and cell == CELLS[0] and tag == "core":
                ride += n*6
            row[tag] = dict(W=20*n, V=ride, entrants=n, completed=n, waiting=0, onboard=0, denials=0)
        rows[key] = row
    return days, rows, m


def test_full_synthetic_census_and_unsafe_fit():
    days, rows, m = algebraic()
    assert rows.keys() == {key for d in days for c in CELLS for a, s in gate.FITS
                           for key in runner.bundle((d, c, a, s), days[:10])}
    report = reducer.analyze(rows, days, CELLS)
    audit_p5.verify(rows, days, False, m, report)
    assert report["scalar_checks"] == 4928 and report["deployment_veto"]
    assert report["safety"]["54"]["veto"] and not report["safety"]["portfolio"]["veto"]
    assert report["primary"][0]["formal"]
    assert report["point_passes"] == len(SEEDS)-len(report["failures"])
    bad = dict(rows)
    first = ("genuine", 1, CELLS[0], B0, 50, "fast", None)
    bad[first] = dict(bad[first], core=dict(bad[first]["core"], completed=0))
    with pytest.raises(ValueError):
        audit_p5.reconcile(bad, days, False, m)
    audit_p5.check_markdown(report, markdown(report))
    native = next(k for k in rows if k[5] == "native")
    rows[native]["visits"] -= 1
    with pytest.raises(ValueError):
        audit_p5.reconcile(rows, days, False, m)
    rows[native]["visits"] += 1
    rows.pop(("genuine", 1, CELLS[0], B0, 50, "fast", None))
    with pytest.raises(ValueError, match="incomplete"):
        audit_p5.reconcile(rows, days, False, m)
    with pytest.raises(ValueError):
        audit_p5.compare(10000000., 10000000.000001)


def test_permitted_fast_native_and_rendering(permission):
    report, content = runner.dry_run(permission)
    assert report["native"] == dict(episodes=16, visits=17920, passengers=71680, opportunities=7168)
    assert content == (DIAG/"permitted_dry_run.md").read_bytes()
    assert attestation.verify(DIAG/"permitted_dry_run.json") == report

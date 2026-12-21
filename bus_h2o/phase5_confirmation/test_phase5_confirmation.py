"""Only development traffic. Direct denial fixtures trap all generation and storage calls."""

import multiprocessing
from collections import Counter
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from contextvars import Context
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b.manifest import NetworkBManifest, Passenger, ServiceTracker, Trip
from bus_h2o.network_b_pilot1c import protocol as pilot, trainer
from bus_h2o.network_b_pilot1c.features import Encoder
from bus_h2o.network_b_pilot1c.opponents import _DonorTracker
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
            engines.generate(object.__new__(gate.PermissionHandle), role, DRY[0], STRESS[0])
    with pytest.raises(PermissionError):
        runner.sealed(object.__new__(gate.PermissionHandle))


def test_direct_denial_before_generation_or_storage(permission, monkeypatch):
    from bus_h2o.route_a_control_screen import run_network_b_screen as frozen

    c = contract()
    retired = c["rng"]["registry"]
    scopes = (("recipient", c["design"]["days"] + retired["FRESH_DEV_P3"]),
              ("donor", c["rng"]["confirmation_donors"] + retired["DONOR_P3"]))

    def trap(*args, **kwargs):
        pytest.fail("denial must precede all traffic and storage access")

    with pytest.raises(PermissionError):
        gate.PermissionHandle()
    fake = object.__new__(gate.PermissionHandle)
    with monkeypatch.context() as guard:
        guard.setattr(frozen, "stochastic_manifest", trap)
        guard.setattr(Path, "open", trap)
        guard.setattr(Path, "stat", trap)
        guard.setattr(Path, "mkdir", trap)
        guard.setattr(runner.os, "open", trap)
        for role, days in scopes:
            for day in days:
                # These lexical paths are never looked up.
                path = ART / role / str(day) / "ledger.jsonl"
                for handle in (None, fake, permission):
                    with pytest.raises((ValueError, PermissionError)):
                        engines.stochastic_manifest(handle, role, day, STRESS[0])
                    with pytest.raises(PermissionError):
                        Ledger(handle, path)
                with pytest.raises(TypeError):
                    Ledger(path)
                with pytest.raises(TypeError):
                    engines.stochastic_manifest(role, day, STRESS[0])
        for role, day in (("recipient", 14901), ("donor", 14001), ("wrong", 14001)):
            with pytest.raises(ValueError):
                engines.stochastic_manifest(permission, role, day, STRESS[0])
        for role, days in scopes:
            with pytest.raises(ValueError):
                engines._layout(permission, None, STRESS[0], days[0], role)
        with pytest.raises(PermissionError):
            Ledger(permission, gate.ATTEMPT)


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
    # The real teacher archive and Pilot normalization drive all three paths.
    norm = trainer.normalization(trainer._training_archive(student.PILOT / "offline_42.npz"))
    data = trainer._training_archive(archive)
    actions = torch.from_numpy(np.concatenate([t.actions for t in data]))
    observations = [item[int(live)] for t in data for item in t.observations]
    assert len(observations) == len(actions) == 21504
    trainer._setup(45)
    model = trainer._new_model(name, norm)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    batch = torch.randint(len(actions), (256,))
    features = tensor_batch([observations[i] for i in batch.tolist()])

    def logits(net):
        local, vehicles, valid, phi, _, menu, ref = features
        scores = net.advantages(local, vehicles, valid, phi, ref)[:, :, 0]
        return (-scores).masked_fill(menu < 0, -torch.inf)

    loss = torch.nn.functional.cross_entropy(logits(model), actions[batch])
    assert loss.item() == (1.6952325105667114 if live else 1.7019435167312622)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    parameters = dict(model.named_parameters())
    gradients = {k: p.grad for k, p in parameters.items() if p.grad is not None}
    assert (len(gradients), sum(t.numel() for t in gradients.values())) == (26, 20644)
    assert (len(parameters), sum(t.numel() for t in parameters.values())) == (38, 26988)
    with torch.no_grad():
        expected = logits(model)
    original = trainer._step

    class Stop(Exception):
        pass

    def compare_step(actual_loss, optimizer, net, *, clip):
        assert clip is False and torch.equal(actual_loss, loss)
        original(actual_loss, optimizer, net, clip=clip)
        actual = dict(net.named_parameters())
        grads = {k: p.grad for k, p in actual.items() if p.grad is not None}
        with torch.no_grad():
            assert gradients.keys() == grads.keys() and parameters.keys() == actual.keys()
            assert max((grads[k] - v).abs().max().item() for k, v in gradients.items()) == 0.0
            assert max((actual[k] - v).abs().max().item() for k, v in parameters.items()) == 0.0
            assert torch.equal(trainer._student_logits(net, features), expected)
        raise Stop

    # Stop after one in-memory update, before any selection or checkpoint write.
    monkeypatch.setattr(trainer, "_step", compare_step)
    for method in ("_targets", "_physical_targets", "_online", "_rollout", "_checkpoint", "_score"):
        monkeypatch.setattr(trainer, method, student.forbidden)
    monkeypatch.setattr(student, "evaluate", student.forbidden)
    with pytest.raises(Stop):
        trainer._offline((name, 45, None, archive, norm))
    with pytest.raises(Stop):
        student.student_loop(45, arm, name, teacher, live, norm)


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
    job = (14001, cell, B1, 45)
    aligned = engines.align(recipient, other, job)
    assert aligned.passengers == other.passengers
    assert [x.delay_s for x in aligned.trips] == [x.delay_s for x in other.trips]
    h = engines.History(aligned, job)
    engines._fast(permission, job, aligned, history=h)
    tr = ServiceTracker(recipient, forecast_mode="link_one")
    h.match(job, tr, recipient)
    for wrong in ((14002, cell, B1, 45), (14001, cell, M1, None), (14001, cell, B1, 46),
                  (14001, (360, "sigma_45", .5, 1.), B1, 45)):
        with pytest.raises(ValueError):
            h.match(wrong, tr, recipient)
    for wrong in (replace(other, config=replace(other.config, seed=14902)),
                  replace(other, trips=(replace(other.trips[0], depart_time=0), *other.trips[1:]))):
        with pytest.raises(ValueError):
            engines.align(recipient, wrong, job)
    tr.origin += 1
    with pytest.raises(ValueError):
        h.match(job, tr, recipient)


@pytest.mark.parametrize("cycle,now", [(0, 1), (-1, 13500)])
def test_strict_donor_prefix_and_own_tokens(permission, cycle, now):
    cell = STRESS[1]
    tape = engines.generate(permission, "recipient", DRY[0], cell)
    job = (14001, cell, B1, 45)
    other = engines.align(tape, engines.generate(permission, "donor", 14901, cell), job)
    # Manually constructed prefix snapshots cannot certify a completed History.
    h = _DonorTracker(other, "link_one")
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


def _row(key):
    return dict(key=key, manifest_sha256=PIN, passengers_sha256=PIN, visits_sha256=PIN,
                history_sha256=None, checkpoint_sha256=None, W=key[1])


def _interrupted_start(permission, path, job):
    with Ledger(permission, path) as log:
        log.append("start", job=job)


def test_worker_reordering_and_crash(permission):
    jobs = [(d, STRESS[0], M0, None) for d in DRY]
    hashes = []
    for order in (jobs, jobs[::-1]):
        with gate.development_path(permission) as path:
            process = multiprocessing.get_context("fork").Process(
                target=_interrupted_start, args=(permission, path, order[0]))
            process.start()
            process.join()
            assert process.exitcode == 0
            with Ledger(permission, path) as log:
                log.recover()
                assert log.infrastructure[0]["reason"] == "coordinator_terminated"
                for job in order:
                    row = _row(runner.bundle(job, ())[0])
                    log.append("start", job=job)
                    log.append("result", job=job, rows=[row])
                    with pytest.raises(ValueError, match="conflict"):
                        log.append("result", job=job, rows=[dict(row, W=0)])
                hashes.append(digest([log.rows[k] for k in sorted(log.rows)]))
                log.append("complete")
            with Ledger(permission, path, readonly=True) as log:
                assert len(log.rows) == 2 and log.closed
            with path.open("ab") as f:
                f.write(b"{")
            with pytest.raises(ValueError):
                with Ledger(permission, path):
                    pass
    assert hashes[0] == hashes[1]


def test_mixed_failure_both_completion_orders(permission, monkeypatch):
    monkeypatch.setattr(runner, "as_completed", iter)
    jobs = [(DRY[0], STRESS[0], arm, None) for arm in (M0, O4)] + [
        (DRY[1], STRESS[0], M0, None), (DRY[1], STRESS[0], O4, None)]
    states = []
    for order in ((0, 1), (1, 0)):
        with gate.development_path(permission) as path:
            with Ledger(permission, path) as log:
                for job in jobs:
                    log.append("start", job=job)
                active = {}
                for i in order:
                    future = Future()
                    future.set_exception(BrokenProcessPool() if i == 0 else ValueError("policy"))
                    active[future] = jobs[i]
                done, missing = Future(), Future()
                done.set_result(("ok", [_row(key) for key in runner.bundle(jobs[2], DRY)]))
                missing.cancel()
                active.update({done: jobs[2], missing: jobs[3]})
                with pytest.raises(RuntimeError, match="Policy"):
                    runner._drain(log, DRY, active)
            with Ledger(permission, path) as log:
                assert not log.infrastructure and len(log.faults) == 1
                assert log.faults[0]["reason"] == "ValueError" and not log.retry_allowed
                assert log.done == {jobs[2]} and len(log.rows) == 2 and not log.pending
                assert [strict(line)["event"] for line in path.read_bytes().splitlines()[-2:]] == [
                    "unresolved", "unresolved"]
                with pytest.raises(ValueError, match="consumed"):
                    log.recover()
                states.append((log.head, log.faults, log.infrastructure, log.retry_allowed))
    assert states[0] == states[1]


@pytest.mark.parametrize("verified", [False, True])
def test_unresolved_requires_independent_loss(permission, verified):
    jobs = [(d, STRESS[0], M0, None) for d in DRY]
    with gate.development_path(permission) as path:
        with Ledger(permission, path) as log:
            active = {}
            for i, job in enumerate(jobs):
                log.append("start", job=job)
                f = Future()
                if i == 0 and verified:
                    f.set_exception(BrokenProcessPool())
                else:
                    f.cancel()
                active[f] = job
            with pytest.raises(runner.WorkerLoss if verified else RuntimeError):
                runner._drain(log, DRY, active)
        with Ledger(permission, path) as log:
            assert log.retry_allowed is verified
            if verified:
                assert len(log.infrastructure) == 1 and not log.faults and not log.pending
                assert strict(path.read_bytes().splitlines()[-1])["event"] == "cancelled"
            else:
                assert len(log.faults) == 2 and not log.infrastructure


def test_unknown_interruption_is_terminal(permission):
    with gate.development_path(permission) as path:
        _interrupted_start(permission, path, (DRY[0], STRESS[0], M0, None))
        with Ledger(permission, path) as log:
            with pytest.raises(RuntimeError, match="Unverified"):
                log.recover()
            assert not log.retry_allowed and not log.infrastructure


def test_ledger_rejects_noncanonical_digests(permission):
    job = (DRY[0], STRESS[0], M0, None)
    with gate.development_path(permission) as path:
        with Ledger(permission, path) as log:
            log.append("start", job=job)
            row = _row(runner.bundle(job, ())[0])
            for value in ("?"*64, "A"*64, "0"*63, False):
                with pytest.raises(ValueError, match="digest"):
                    log.append("result", job=job, rows=[dict(row, visits_sha256=value)])
                assert job in log.pending and not log.done
        path.write_bytes(canonical(dict(strict(path.read_bytes()), mac="?"*64)) + b"\n")
        with pytest.raises(ValueError, match="digest"):
            with Ledger(permission, path):
                pass


def algebraic(mini=False, *, unsafe=True):
    """Artificial ordinals and their independent synthetic partners, no manifests."""
    days = (1, 2) if mini else tuple(range(1, 101))
    sources = {(arm, fit): digest([arm, fit]) for arm in (B0, B1) for fit in SEEDS}
    m = dict(training=[dict(public=a, seed=s, checkpoint=dict(sha256=v)) for (a, s), v in sources.items()],
             inputs={"archives": {"GBDT_MPC_student_L1_20.npz": PIN}})
    sources[gate.TREE, None] = PIN
    rows = {}
    for key in audit_p5.expected(days, mini):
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
            waiting = 0
            if unsafe and seed == 54 and arm == B1 and cell == CELLS[0] and tag == "core":
                ride += n*6
                waiting = 1  # Nonzero loss on a harm veto, below the completion veto threshold.
            row[tag] = dict(W=20*n, V=ride, entrants=n, completed=n-waiting, waiting=waiting,
                            onboard=0, denials=0)
        rows[key] = row
    return days, rows, m


def _synthetic_report(mini, *, unsafe=True):
    days, rows, m = algebraic(mini, unsafe=unsafe)
    report = reducer.analyze(rows, days, STRESS if mini else CELLS, mini)
    report.update(days=list(days), units=dict(engines.UNITS), contract_sha256=PIN,
                  manifest_sha256=gate.MANIFEST_PIN,
                  records_sha256=digest([digest(rows[k]) for k in sorted(rows)]))
    if mini:
        signed = attestation.verify(attestation.RECEIPT)
        report.update(runner_sha256=signed["runner_sha256"], runtime_sha256=signed["runtime_sha256"])
    audit_p5.verify(rows, days, mini, m, report)
    return days, rows, m, report


@pytest.mark.parametrize("field", ["runner_sha256", "runtime_sha256"])
def test_standalone_development_provenance(field):
    days, rows, m, report = _synthetic_report(mini=True)
    bad = dict(report, **{field: "0"*64})
    with pytest.raises(ValueError, match="development provenance"):
        audit_p5.verify(rows, days, True, m, bad)


@pytest.fixture(scope="module")
def synthetic_confirmation():
    return _synthetic_report(mini=False)


def test_full_synthetic_census_and_unsafe_fit(synthetic_confirmation):
    days, rows, m, report = synthetic_confirmation
    assert rows.keys() == {key for d in days for c in CELLS for a, s in gate.FITS
                           for key in runner.bundle((d, c, a, s), days[:10])}
    assert report["scalar_checks"] == 4928 and report["safety"]["overall_veto"] and report["deployment_veto"]
    assert report["safety"]["54"]["veto"] and not report["safety"]["portfolio"]["veto"]
    assert report["primary"][0]["formal"]
    assert report["point_passes"] == len(SEEDS)-len(report["failures"])
    # Matching donor and shuffle strings are insufficient evidence of a digest.
    donor = next(k for k in rows if k[0] == "donor")
    shuffle = ("shuffle", *donor[1:])
    bad = {donor: rows[donor], shuffle: rows[shuffle], **rows}
    for invalid in ("?"*64, "A"*64, "a"*63, "a"*64+"\n", 42):
        for key in (donor, shuffle):
            bad[key] = dict(rows[key], history_sha256=invalid)
            with pytest.raises(ValueError):
                runner.logical(bad[key])
        with pytest.raises(audit_p5.AuditMismatch) as rejected:
            audit_p5.reconcile(bad, days, False, m)
        assert audit_p5.fault_metadata(rejected.value) == {"logical_key": donor}
        with pytest.raises(audit_p5.AuditMismatch):
            audit_p5.verify(bad, days, False, m, report)
    bad = dict(rows)
    first = ("genuine", 1, CELLS[0], B0, 50, "fast", None)
    bad[first] = dict(bad[first], core=dict(bad[first]["core"], completed=0))
    with pytest.raises(ValueError):
        audit_p5.reconcile(bad, days, False, m)
    rendered = markdown(report)
    assert b"Deployment status **VETO**" in rendered and b"| 54 | [" in rendered
    audit_p5.check_markdown(report, rendered)
    native = next(k for k in rows if k[5] == "native")
    bad = dict(rows)
    bad[native] = dict(rows[native], visits=rows[native]["visits"]-1)
    with pytest.raises(audit_p5.AuditMismatch) as mismatch:
        audit_p5.reconcile(bad, days, False, m)
    metadata = audit_p5.fault_metadata(mismatch.value)
    assert metadata["logical_key"] == native
    assert metadata["expected_sha256"] != metadata["actual_sha256"]
    bad.pop(first)
    with pytest.raises(ValueError, match="incomplete"):
        audit_p5.reconcile(bad, days, False, m)
    with pytest.raises(ValueError):
        audit_p5.compare(10000000., 10000000.000001)


@pytest.mark.parametrize("field,value", [
    ("mode", "development"), ("days", []), ("days", list(range(100, 0, -1))), ("units", {}),
    ("contract_sha256", "a"*64), ("manifest_sha256", "b"*64), ("records_sha256", "c"*64),
    ("runtime_sha256", PIN), ("extra", True), ("units", None),
])
def test_synthetic_publication_metadata(synthetic_confirmation, field, value):
    days, rows, m, report = synthetic_confirmation
    bad = dict(report)
    if value is None:
        del bad[field]
    else:
        bad[field] = value
    with pytest.raises(ValueError):
        audit_p5.verify(rows, days, False, m, bad)
    with pytest.raises(ValueError):
        audit_p5.check_markdown(bad, markdown(report))
    # Even regenerated bytes must remain bound to the independently verified JSON.
    with pytest.raises(ValueError):
        audit_p5.check_markdown(bad, markdown(bad))


def test_synthetic_scientific_key_census(synthetic_confirmation):
    days, rows, m, report = synthetic_confirmation
    fabricated = [dict(r, mean=999., lower=998., upper=1000.) for r in report["companions"]["Y_bg"]]
    retention, safety = report["retention"], report["safety"]
    broad = dict(retention["portfolio"]["Stressed"], raw_margin=999.)
    for field, value in (
        ("companions", dict(report["companions"], Y_core=fabricated)),
        ("retention", dict(retention, portfolio=dict(retention["portfolio"], Broad=broad))),
        ("retention", dict(retention, extra=retention["portfolio"])),
        ("fits", dict(report["fits"], extra=report["fits"]["45"])),
        ("fit_summary", report["fit_summary"] + [report["fit_summary"][0]]),
        ("safety", dict(safety, extra=safety["portfolio"])),
        ("safety", dict(safety, portfolio=dict(safety["portfolio"], extra=True))),
    ):
        bad = dict(report, **{field: value})
        with pytest.raises(ValueError, match="coverage"):
            audit_p5.verify(rows, days, False, m, bad)


@pytest.mark.parametrize("prefix,column,value", [
    ("| A(M0−M1) |", 2, "0.000000 [0.000000, 0.000000]"),
    ("| A(M0−M1) |", 3, "0.5"),
    ("| A(M0−M1) |", 4, "0.5"),
    ("| A(M0−M1) |", 5, "failed"),
    ("| 54 |", 2, "0, 0, 0, 0, 0, 0, 0"),
    ("| portfolio |", 2, "0, 0, 0, 0, 0, 0, 0"),
    ("| 54 |", 4, "yes"),
    ("| 54 | [", 5, "0.000"),
    ("| 54 | [", 6, "0.000"),
])
def test_defective_renderer_values(synthetic_confirmation, monkeypatch, prefix, column, value):
    from . import render
    report = synthetic_confirmation[-1]
    content = markdown(report)
    line = next(line for line in content.splitlines() if line.startswith(prefix.encode()))
    fields = line.split(b"|")
    if value == "failed":
        assert fields[column].strip() == b"passed"
    if value == "0.000":
        assert float(fields[column]) > 0
    fields[column] = f" {value} ".encode()
    bad = content.replace(line, b"|".join(fields), 1)
    assert bad != content
    monkeypatch.setattr(render, "markdown", lambda _: bad)
    with pytest.raises(ValueError, match="ordered test|fit safety|veto rows"):
        audit_p5.check_markdown(report, bad)


def test_synthetic_mandatory_publication_sections(synthetic_confirmation, monkeypatch):
    from . import render
    _, _, _, report = synthetic_confirmation
    content = markdown(report)
    lines = content.splitlines(keepends=True)
    missing = [b"## Ordered core tests", b"Deployment status ", b"| 54 | [",
               *(f"| {test} |".encode() for test in audit_p5.CORE_TESTS)]
    corrupt = [content.replace(next(line for line in lines if line.startswith(prefix)), b"", 1)
               for prefix in missing]
    corrupt.append(content.replace(b"**VETO**", b"**CLEAR**"))
    corrupt.append(content.replace(b"| VETO |", b"| CLEAR |"))
    for bad in corrupt:
        assert bad != content
        # Equality against a defective renderer alone would pass each of these cases.
        monkeypatch.setattr(render, "markdown", lambda _: bad)
        with pytest.raises(ValueError):
            audit_p5.check_markdown(report, bad)


def _reject_defective_publication(report, monkeypatch, defect, changed_lines):
    """Keep the verified report and its printed digest intact while misprinting the results."""
    from . import render
    good = markdown(report)
    audit_p5.check_markdown(report, good)
    display = strict(canonical(report))
    if defect == "point passes":
        assert display["point_passes"] == 9
        display["point_passes"] = 10
    elif defect == "failed fits":
        assert display["failures"] == ["54"]
        display["failures"] = []
    elif defect in ("median", "worst"):
        for row in display["fit_summary"]:
            row[defect] = 999 if defect == "median" else ["45"]
    elif defect == "companions":
        display["companions"].clear()
    elif defect in ("raw margin", "sign"):
        for screen in display["retention"].values():
            for row in screen.values():
                if defect == "raw margin":
                    row["raw_margin"] = row["common_margin"]
                else:
                    row["sign"] *= -1
    elif defect == "pooled welfare":
        for table in [display["welfare"], *display["contrasts"].values()]:
            for row in table.values():
                row["pooled_Y_all"] = row["Y_all"]
    elif defect == "contrasts":
        for table in display["contrasts"].values():
            for row in table.values():
                row["Y_core"]["mean"] = 999
    elif defect == "completion":
        for policy in display["operations"].values():
            for cohort in ("core", "bg"):
                policy[cohort]["R"] = 0
    elif defect == "native episodes":
        assert display["native"]["episodes"] == (16 if report["mode"] == "development" else 80)
        display["native"]["episodes"] = 0
    else:
        pytest.fail("unknown renderer defect")

    bad = markdown(display).replace(digest(display).encode(), digest(report).encode(), 1)
    removed = Counter(good.splitlines()) - Counter(bad.splitlines())
    assert sum(removed.values()) == changed_lines
    monkeypatch.setattr(render, "markdown", lambda _: bad)
    with pytest.raises(ValueError, match="independent Markdown byte mismatch"):
        audit_p5.check_markdown(report, bad)


@pytest.mark.parametrize("defect,changed_lines", [
    ("point passes", 1), ("failed fits", 1), ("median", 7), ("worst", 7),
    ("companions", 21), ("raw margin", 33), ("sign", 33), ("pooled welfare", 76),
    ("contrasts", 215), ("completion", 76), ("native episodes", 1),
])
def test_defective_confirmation_publication(synthetic_confirmation, monkeypatch, defect, changed_lines):
    _reject_defective_publication(synthetic_confirmation[-1], monkeypatch, defect, changed_lines)


@pytest.mark.parametrize("defect,changed_lines", [
    ("native episodes", 1), ("completion", 12), ("pooled welfare", 16), ("contrasts", 28),
])
def test_defective_development_publication(monkeypatch, defect, changed_lines):
    # Keep the module's confirmation verification active outside this development check.
    context = Context()
    report = context.run(_synthetic_report, mini=True)[-1]
    context.run(_reject_defective_publication, report, monkeypatch, defect, changed_lines)


def test_defective_renderer_document_bytes(synthetic_confirmation, monkeypatch):
    from . import render
    report = synthetic_confirmation[-1]
    good = markdown(report)
    audit_p5.check_markdown(report, good)
    for bad in (good.replace(b"# Phase 5", b"# Phase 6", 1),
                good.replace(b"## Operating totals", b"## Operating totals ", 1),
                good.replace(b"\n", b"\r\n", 1), good[:-1]):
        assert bad != good
        monkeypatch.setattr(render, "markdown", lambda _: bad)
        with pytest.raises(ValueError, match="independent Markdown byte mismatch"):
            audit_p5.check_markdown(report, bad)


def test_synthetic_contract_episode_projection(monkeypatch):
    row = dict(core=dict(entrants=4, W=15, V=27, completed=2, waiting=1, onboard=1, denials=2),
               bg=dict(entrants=3, W=10, V=31, completed=2, waiting=0, onboard=1, denials=5),
               bus_seconds=1234, peak_fleet=3,
               failures=dict(warnings=1, teleports=2, missed_alightings=1, premature_departures=3))
    evidence = canonical(row)
    projected = engines.contract_episode_view(row)
    assert list(projected) == contract()["output_schema"]["fields"]
    assert projected == dict(N_core=4, N_bg=3, W_core=15, W_bg=10, V_core=27, V_bg=31,
                             completed_core=2, completed_bg=2, Y_core=57/4, Y_bg=51/3, Y_all=108/7,
                             R_core=2/4, R_bg=2/3, denials_core=2, denials_bg=5, bus_hours=1234/3600,
                             peak_active=3, unserved_core=2, unserved_bg=1, service_failures=7)
    audit_p5._check_episode_view(row)
    assert canonical(row) == evidence
    cases = [dict(projected, unknown=0), dict(projected, N_core=4.0)]
    for key, value in projected.items():
        drift = 1 if type(value) is int else 1e-12
        cases.append(dict(projected, **{key: value+drift}))
    for bad in cases:
        monkeypatch.setattr(engines, "contract_episode_view", lambda _: bad)
        with pytest.raises(ValueError, match="projection"):
            audit_p5._check_episode_view(row)


def test_permitted_fast_native_and_rendering(permission):
    report, content = runner.dry_run(permission)
    assert report["native"] == dict(episodes=16, visits=17920, passengers=71680, opportunities=7168)
    assert content == (DIAG/"permitted_dry_run.md").read_bytes()
    assert attestation.verify(DIAG/"permitted_dry_run.json") == report

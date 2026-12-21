"""Stage 4.2 coverage, authorization, cache integrity and estimand tests."""

from itertools import product
import json

from . import panel4a as p, protocol_p4 as registry, report_panel4a as r
from .audit_panel4a import reconcile_gates
import numpy as np
import pytest

p.worker_init()


def test_registered_stages_and_unique_jobs():
    assert tuple(map(len, (p.ANCHORS, p.CUBE, p.SHOULDER))) == (9, 18, 9)
    assert set(p.ANCHORS+p.CUBE+p.SHOULDER) == set(p.SURFACE)
    assert set(p.ANCHORS) == {p.Cell(h, h//5, rho, pressure) for h, rho, pressure in
                              product((180, 600), (.5, 5.), (.6, 1.4))} | {p.Cell(360, 72, 2., 1.)}
    assert len(p.CHALLENGE) == len(set(p.CHALLENGE)) == 14
    assert len(p.PLAN) == 79
    assert sum(map(len, p.PLAN.values())) * 16 == 28816
    assert all(len(set(keys)) == len(keys) for keys in p.PLAN.values())
    shared = p.Cell(600, 120, .5, 1.)
    assert all(shared in group for group in (p.STRESS, p.CHALLENGE, p.SURFACE, p.LADDER, p.ASYNC))
    assert p.PLAN[shared].count(p.M1) == 1
    assert len(p.PLAN[shared]) == 43
    assert all(len(p.keys(k)) == 3 for k in p.MULTI)


def test_recipient_and_donor_guard_before_any_tape(monkeypatch):
    reads = []

    def trap(day, *args, **kwargs):
        reads.append(day)
        raise RuntimeError("authorized call")

    monkeypatch.setattr(p, "make_tape_p4", trap)
    forbidden = (registry.SEALED_CONFIRM + registry.FRESH_DEV_P3 + registry.DONOR_P3
                 + registry.OFFLINE + registry.VAL_P4 + p.DONOR_P4 + (True, 14001., 14017))
    for day, donor in product(forbidden, (False, True)):
        with pytest.raises(ValueError):
            p.tape(day, p.BRIDGE[0], donor)
    with pytest.raises(ValueError):
        p.tape(14001, p.FIXED[0], True)
    assert not reads
    for role, day in product((False, True), p.FRESH_DEV_P4):
        with pytest.raises(RuntimeError, match="authorized call"):
            p.tape(day, p.STRESS[0], role)
    assert tuple(reads) == tuple(range(14001, 14017)) + tuple(range(14901, 14917))


def test_contract_and_worker_rejection_precede_load(monkeypatch):
    def reject(path):
        assert path == p.TRAINING
        raise ValueError("failed P2-3E-01")

    monkeypatch.setattr(p, "verify_training", reject)
    monkeypatch.setattr(p.torch, "load", lambda *a, **k: pytest.fail("unguarded load"))
    with pytest.raises(ValueError, match="P2-3E-01"):
        p.frozen_inputs(load=True)
    for workers in (True, 0, 9, 8.0):
        with pytest.raises(ValueError, match="workers"):
            p.run(workers)
    assert p.torch.get_num_threads() == 1
    assert all(p.os.environ[key] == "1" for key in p.THREADS)


def test_cache_binding_resume_and_tampering(tmp_path):
    info = dict(manifest_sha256="a"*64, generation="b"*64, donor_sha256="c"*64)
    row = dict(W_core=100, N_core=25)
    path = tmp_path / "test.jsonl"
    line = json.dumps([p.M1, row, p.digest([info, p.M1, row])])+"\n"
    valid = json.dumps(info)+"\n"+line
    path.write_text(valid+'["interrupted')
    assert p.read_cache(path, info, (p.M1, p.B1), resume=True) == {p.M1: row}
    assert path.read_text() == valid
    assert p.read_cache(path, info, (p.M1,)) == {p.M1: row}
    for field in info:
        with pytest.raises(ValueError, match="header"):
            p.read_cache(path, dict(info, **{field: "d"*64}), (p.M1,))
    with pytest.raises(ValueError, match="incomplete"):
        p.read_cache(path, info, (p.M1, p.B1))
    for bad in (valid+line, valid.replace("100", "101"), valid.replace(p.M1, p.M0)):
        path.write_text(bad)
        with pytest.raises(ValueError):
            p.read_cache(path, info, (p.M1, p.M0), resume=True)


def test_overload_never_enters_nominal():
    assert len(r.NOMINAL) == 27 and len(r.OVERLOAD) == 9
    for name, cells, _ in r.groups():
        assert r.split(cells) == all(c.p == 1.4 for c in cells)
    for mixed in (p.SURFACE, p.ANCHORS, p.CHALLENGE, p.CUBE):
        with pytest.raises(ValueError, match="mixed"):
            r.estimates({}, "bad", mixed, p.CORE)
    with pytest.raises(ValueError, match="horizon"):
        r.validate_row([0]*len(r.FIELDS), r.OVERLOAD[0])


def test_integer_equal_cell_and_passenger_pooled():
    # Four passengers with 24 cost seconds, twelve with 24 cost seconds.
    cells = [[1, 3, 2, 4, 2, 10, 1, 3, 0, 0, 3600, 0, 0, 0],
             [10, 2, 5, 1, 10, 2, 10, 1, 1, 0, 7200, 0, 1, 0]]
    values = np.tile(np.array(cells), (3, 16, 1, 1))
    data = r.series(values, False)
    stats = r.reduce_series(data, r.BLOCKS["Pooled"])
    assert stats["Y_core"] == (6+2)/2
    assert stats["Y_bg"] == (6+2)/2
    assert stats["Y_all"] == (24/4+24/12)/2
    assert stats["passenger_pooled_Y_all"] == 48/16
    assert stats["R_bg"] == .75 and stats["bus_hours"] == 1.5
    assert stats["queue_area_pax_s"] == 6
    assert stats["denials_core"] == .5


def test_seed_first_and_paired_whole_days():
    cells = p.BRIDGE[:2]
    index = {}
    for i, d in enumerate(p.FRESH_DEV_P4):
        for j, c in enumerate(cells, 1):
            n = 2*j
            def row(seconds):
                return [n, n, 0, 0, n*seconds, 0, n, n, 0, 0, 3600, 0, 0, 0]
            rows = {p.M1: row(100*i), p.M0: row(100*i + 2*j)}
            for k, key in enumerate(p.keys(p.B1)):
                rows[key] = row(100*i + i + j + 3*k)
            index[d, c] = dict(rows=rows)
    group = r.estimates(index, "fixture", cells, (p.M0, p.M1, p.B1))
    for block, s in r.BLOCKS.items():
        stats = group[block]["outcomes"]
        assert stats[p.B1]["Y_core"] == np.mean([stats[k]["Y_core"] for k in p.keys(p.B1)])
        paired = group[block]["paired"]
        assert paired[p.M0+" - "+p.M1]["Y_core"] == [3, 3, 3]
        assert paired[p.B1+" - "+p.M1]["Y_core"] == pytest.approx(r.ci(np.arange(16)[s]+4.5))
        assert paired[p.B1+" - "+p.M1]["passenger_pooled_Y_all"] == pytest.approx(
            r.ci((np.arange(16)[s]+3+5/3)/2))


def test_cached_recovery_equals_full_extended_run():
    c = p.Cell(600, 120, .5, 1.4)
    original = p.tape(14001, c)
    extended = p.with_recovery(original)
    incremental = p.episode({}, p.M1, original, None, extended)
    sim = p.FastSimulator(extended)
    actor = p.bind({}, p.M1, None, sim.tracker.policy_view)
    full = sim.run(lambda obs: 0 if obs["bus_id"].startswith("recovery_") else actor(obs), ledger=False)
    expected = p.ledger(sim, full)
    assert full["waiting_combined"] == 0
    assert incremental["recovery"] == dict(expected, clearance_time_s=int(max(sim.boarded.values())-14400))
    r.validate_row(r.pack(incremental), c)


def test_published_coverage_and_release():
    report = json.loads(r.DEST.with_suffix(".json").read_bytes())
    index = r.index_ledgers(report["ledger"], p.digest(report["inputs"]))
    assert report["coverage"] == r.coverage(index)
    assert report["coverage"]["scored"] == 28816
    assert set(report["results"]) == {name for name, _, _ in r.groups()}
    reconcile_gates(index, report["release"])
    assert r.render(report).encode() == r.DEST.with_suffix(".md").read_bytes()

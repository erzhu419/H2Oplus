"""Causality, layout, analysis, benchmark and protocol regression tests."""

from itertools import combinations
import json
from types import SimpleNamespace

import numpy as np
import pytest

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b_pilot1c import protocol as pilot
from bus_h2o.network_b_pilot1c.features import Encoder

from . import d5_diagnostics as d5, fit_students, latency, protocol_p3 as p
from .analysis import CHEAP, FIELDS, ci, packed, performance, placebo, release
from .screen import _SharedTape, jobs, metrics


def test_disjoint_and_complete():
    p.validate_partitions()
    assert len(p.PARTITIONS) == 11
    assert all(set(a).isdisjoint(b) for a, b in combinations(p.PARTITIONS.values(), 2))
    assert p.OFFLINE_P3 == pilot.OFFLINE and p.ONLINE_P3 == pilot.ONLINE
    assert [d for d, _ in p.VAL_P3] == list(range(11301, 11333))
    assert [c for _, c in p.VAL_P3] == list(p.CELLS) * 2
    assert p.FRESH_DEV_P3 == tuple(range(13001, 13017))
    assert len(set(jobs("frozen"))) == 256 * 3
    assert len(set(jobs("support"))) == 256 * 5


def test_forbidden_days_never_reach_generator(monkeypatch):
    monkeypatch.setattr(p, "stochastic_manifest", lambda *_: pytest.fail("unexpected generation"))
    for seed in (*p.SEALED_CONFIRM, 9801, 11201, 12001, 12101, 12901, 13017, 14000, 13001.):
        with pytest.raises(ValueError):
            p.make_tape_p3(seed, p.STRESS[0])
    with pytest.raises(ValueError):
        p.make_tape_p3(11301, p.CELLS[1])
    with pytest.raises(ValueError):
        fit_students._teach(((p.FRESH_DEV_P3[0], p.STRESS[0]), "coupled", 0))
    with pytest.raises(ValueError):
        fit_students._validate((p.OFFLINE_P3[0], "coupled"))


def test_layout_geometry_and_manifest_identity():
    tapes = {k: p.make_tape_p3(*p.OFFLINE_P3[0], layout=k) for k in p.LAYOUTS}
    assert tapes["coupled"] == pilot.make_tape(*pilot.OFFLINE[0])
    assert {(t.config.flexible_share, t.config.berth_capacity)
            for t in tapes.values()} == {(0., 1), (0., 4), (.7, 1), (.7, 4)}
    for k, tape in tapes.items():
        assert tape.config.native_merge_priority
        assert tape.config.independent_lanes == (k == "split_lanes")
        assert tape.trips == tapes["coupled"].trips
    original = tapes["coupled"]
    shared = _SharedTape(original.config, original.trips, original.passengers)
    assert shared.sha256 == original.sha256 == shared.sha256


@pytest.mark.parametrize("cell", p.STRESS)
def test_matched_origin_does_not_redraw(cell):
    donor = p.make_tape_p3(p.DONOR_P3[0], cell)
    recipient = p.make_tape_p3(p.FRESH_DEV_P3[0], cell)
    matched = d5.align_donor(donor, recipient)
    assert matched.passengers is donor.passengers and matched.config is donor.config
    assert [t.delay_s for t in matched.trips] == [t.delay_s for t in donor.trips]
    assert [t.depart_time for t in matched.trips] == [t.depart_time for t in recipient.trips]
    assert matched.trips != donor.trips and matched.trips != recipient.trips
    with pytest.raises(ValueError):
        d5.align_donor(p.make_tape_p3(p.DONOR_P3[1], cell), recipient)


def test_placebo_uses_same_live_arm_and_seed(monkeypatch):
    portfolio = object.__new__(d5.Portfolio)
    calls = []

    def record(name, tracker, seed):
        calls.append((name, tracker.config.seed, seed, tracker.origin))
        return pilot.own_skip6

    monkeypatch.setattr(portfolio, "bind", record)
    tape = p.make_tape_p3(p.FRESH_DEV_P3[-1], p.STRESS[1])
    tracker = portfolio.placebo(d5.B1, 43, tape, p.STRESS[1], "coupled")
    assert calls == [(d5.B1, p.DONOR_P3[-1], 43, tape.trips[0].depart_time)]
    sim = FastSimulator(tape, forecast_mode="link_one")
    encoder = Encoder(sim.tracker)
    while True:
        obs = sim.next_decision()
        if obs["stop_index"] == 3 and obs["time"] > 2800:
            break
        sim.apply_hold(0)
    altered, view = tracker(obs, sim.tracker)
    live, shuffled = encoder(obs, True), encoder(altered, True, tracker=view)
    np.testing.assert_array_equal(live[0], shuffled[0])
    np.testing.assert_array_equal(live[1][:4], shuffled[1][:4])
    np.testing.assert_array_equal(live[2][:4], shuffled[2][:4])
    assert all(t < obs["time"] for t in view.last_event_time.values())


def test_contract_is_first_in_portfolio(monkeypatch):
    def fail(path):
        raise ValueError("invalid contract")

    monkeypatch.setattr(d5, "verify_training", fail)
    monkeypatch.setattr(d5, "load_policies", lambda *_: pytest.fail("premature load"))
    monkeypatch.setattr(d5, "make_tape_p3", lambda *_: pytest.fail("premature tape"))
    with pytest.raises(ValueError, match="invalid contract"):
        d5.Portfolio(("frozen",))


@pytest.mark.parametrize("columns", list(d5.ABLATIONS.values()))
def test_channel_intervention_only_on_valid_rival_rows(columns):
    vehicles = np.ones((8, 7))
    vehicles[6:] = 0
    row = (np.ones(19), vehicles, np.arange(8) < 6, np.ones((7, 9)))
    changed = d5.ablate(row, columns)
    expected = vehicles.copy()
    for col in columns:
        expected[4:6, col] = -1 if col == 4 else 0
    np.testing.assert_array_equal(changed[1], expected)
    assert (vehicles[4:6] == 1).all()
    assert all(changed[j] is row[j] for j in (0, 2, 3))


def test_tree_batch_one_export_matches_training():
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(42)
    fields = (rng.normal(size=(120, 19)), rng.normal(size=(120, 8, 7)),
              np.ones((120, 8), bool), rng.normal(size=(120, 7, 9)))
    rows = fit_students.tabular(*fields)
    np.testing.assert_allclose(rows[0], fit_students.tabular(*(v[0] for v in fields)))
    model = HistGradientBoostingClassifier(max_depth=3, max_iter=3, random_state=42)
    model.fit(rows, np.arange(len(rows)) % 4)
    compact = fit_students.CompactTrees.export(model)
    np.testing.assert_allclose([compact.scores(x) for x in rows], model.decision_function(rows),
                               atol=1e-12)
    assert compact.action(tuple(v[0] for v in fields) + (None, np.array([15, 0, -1, -1]), 1)) in (0, 15)


def test_exact_census_and_day_cluster_intervals():
    tape = p.make_tape_p3(*p.OFFLINE_P3[0])
    sim = FastSimulator(tape, forecast_mode="link_one")
    row = metrics(sim.run(pilot.own_skip6), "own_skip6")
    end = tape.config.horizon_s
    total = sum(sim.boarded.get(r.pid, end) + sim.alighted.get(r.pid, end) - 2 * r.depart_time
                for r in tape.passengers)
    assert row["Y_all"] == total / len(tape.passengers)
    ledger = packed([row[k] for k in FIELDS])
    assert sum(ledger[2:4]) == total
    matrix = np.tile([row[k] for k in FIELDS], (16, 16, 1))
    diff = np.arange(16)[:, None]
    reference = matrix.copy()
    matrix[:, :, 0] += diff
    outcomes = performance(matrix, reference, "Block 2", "Broad")
    assert outcomes["paired_minus_reference"]["Y_core"]["days"] == 8
    assert outcomes["paired_minus_reference"]["Y_core"]["mean"] == pytest.approx(11.5)
    assert ci(np.arange(16))["high"] == pytest.approx(10.03696, abs=.001)


def test_release_uses_both_low_cost_rivals_and_worst_cell():
    matrices = {k: np.zeros((16, 16, len(FIELDS))) for k in
                (d5.B0, d5.B1, d5.M0, d5.M1, d5.M1 + d5.SHUFFLE, *CHEAP, "own_skip6")}
    for key in (d5.B0, d5.M0, d5.M1 + d5.SHUFFLE, *CHEAP):
        matrices[key][:, :, 0] = 2.
    assert release(matrices, "Pooled")["bc"]["passed"]
    matrices[CHEAP[1]][:, :, 0] = 0.
    matrices[d5.B1][:8, 3, 1] = 5.01
    audit = release(matrices, "Block 1")
    assert audit["mechanism"]["passed"]
    assert not audit["bc"]["criteria"]["beats_p8"]
    assert not audit["bc"]["criteria"]["safeguards"]
    assert release(matrices, "Block 2")["bc"]["criteria"]["safeguards"]
    matrices[d5.B1][8:, 2, FIELDS.index("R_core")] = -.0011
    assert not release(matrices, "Block 2")["bc"]["criteria"]["safeguards"]


def test_equivalence_requires_full_interval_inside_bound():
    a, b = "restricted", "live"
    table = {k: np.zeros((16, 16, len(FIELDS))) for k in (a, b, b + d5.SHUFFLE)}
    table[b + d5.SHUFFLE][:, :, 0] = np.tile([-4, 4], 8)[:, None]
    result = placebo(table, a, b, "Pooled", "Stressed")
    assert result["live_gain"]["equivalent"]
    assert not result["shuffled_minus_live"]["equivalent"]


def test_latency_uses_process_pairs_and_validates_quotas():
    rows = []
    for i in range(latency.STARTS):
        values = {k: dict(p99=(i+1) * (1. if k == latency.BASE else .5),
                          n=latency.WARM, cold=4) for k in latency.METHODS}
        counts = {str(c): 187 + int(j < 8) for j, c in enumerate(p.CELLS)}
        rows.append(dict(start=i, cpu=0, threads=1, cells=counts, contract_sha256="abc", methods=values))
    samples = {k: np.ones(90000) for k in latency.METHODS}
    result = latency.summary(rows, samples)
    assert result["methods"][d5.B1]["ci95"] == [.5, .5]
    assert not result["methods"][latency.BASE]["faster"]
    with pytest.raises(ValueError):
        latency.summary(rows[:-1], samples)


def test_latency_reconciles_cold_and_warm_requests(tmp_path, monkeypatch):
    from .audit_report import audit_latency

    monkeypatch.setattr(latency, "ARTIFACTS", tmp_path)
    values = np.linspace(.01, 2., latency.WARM + 1)
    raw = {arm: values for arm in latency.METHODS}
    stats = dict(latency.stats(values[1:]), cold=values[0])
    for index in range(latency.STARTS):
        row = dict(start=index, cpu=2, threads=1, contract_sha256="fixture",
                   day=p.FRESH_DEV_P3[index % len(p.FRESH_DEV_P3)],
                   sampling=dict(cpu_ns=999, wall_ns=1000, other_busy_ticks=1, other_total_ticks=100,
                                 sibling_busy_ticks=0, sibling_total_ticks=5),
                   cells={str(c): 187 + int(i < 8) for i, c in enumerate(p.CELLS)},
                   methods={arm: stats for arm in latency.METHODS})
        (tmp_path / f"latency_{index}.json").write_text(json.dumps(row))
        np.savez(tmp_path / f"latency_{index}.npz", **raw)
    result = latency.read_samples()
    audit_latency(result, "fixture")
    preflight = dict(target_busy_ticks=0, target_total_ticks=200, sibling_busy_ticks=0,
                     sibling_total_ticks=200, other_busy_ticks=10, other_total_ticks=6200)
    retry = dict(start=0, sampling=dict(preflight, other_busy_ticks=600))
    result["idle_check"] = dict(limits=latency.IDLE_LIMITS, preflight=[preflight] * latency.STARTS,
                                rejected=[retry])
    audit_latency(result, "fixture")
    retry["sampling"]["other_busy_ticks"] = 0
    with pytest.raises(ValueError, match="idle CPU"):
        audit_latency(result, "fixture")
    retry["sampling"]["other_busy_ticks"] = 600
    counts = result["processes"][0]["cells"]
    counts[str(p.CELLS[0])] += 1
    counts[str(p.CELLS[-1])] -= 1
    with pytest.raises(ValueError, match="sampling"):
        audit_latency(result, "fixture")
    for index in (0, -1):
        changed = values.copy()
        changed[index] += 10
        np.savez(tmp_path / "latency_0.npz", **dict(raw, **{latency.BASE: changed}))
        with pytest.raises(ValueError, match="invalid latency samples"):
            latency.read_samples()


def test_idle_gate_uses_external_activity_only():
    ticks = dict(other_busy_ticks=15, other_total_ticks=1000, sibling_busy_ticks=1,
                 sibling_total_ticks=100, target_busy_ticks=1, target_total_ticks=100)
    assert latency.quiet(ticks, before_start=True)
    ticks["target_busy_ticks"] = 100
    assert not latency.quiet(ticks, before_start=True)
    assert latency.quiet(ticks, before_start=False)
    for group in ("other", "sibling"):
        out = ticks.copy()
        out[group + "_busy_ticks"] += 1
        assert not latency.quiet(out, before_start=False)


def test_published_markdown_matches_json_bytes(tmp_path, monkeypatch):
    from . import audit_report

    dest = tmp_path / "example"
    dest.with_suffix(".json").write_text(json.dumps({"label": "ΔY"}))
    monkeypatch.setattr(audit_report, "audit", lambda report: 1)
    monkeypatch.setattr(audit_report, "render", lambda report: report["label"] + "\n")
    dest.with_suffix(".md").write_bytes("ΔY\n".encode())
    assert audit_report.audit_files(dest) == 1
    dest.with_suffix(".md").write_bytes("ΔY\r\n".encode())
    with pytest.raises(ValueError, match="Markdown"):
        audit_report.audit_files(dest)

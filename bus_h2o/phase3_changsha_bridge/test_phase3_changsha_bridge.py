"""Contract tests for the bounded Changsha audit."""
from __future__ import annotations

from collections import Counter
import gzip
import json
import math
from types import SimpleNamespace as NS

import pytest

from bus_h2o.route_a.fleet_blocks import CausalResourceMask
from bus_h2o.route_a_control_screen import run_changsha_screen as screen
from bus_h2o.route_a_control_screen.features import Corridor, Stop, Z
from bus_h2o.route_a_control_screen.rolling_mpc import RollingMPC
from . import j385_forensics as forensic
from . import lineage
from . import tdag059_overlap_bridge as bridge
from .turnaround import matching


def test_budget_aware_training_preserves_uncapped_default(monkeypatch):
    """Exercise both the training entry point and the issue/debit boundary."""
    key = '7X', 0
    bus = NS(trip_id=0, last_station=NS(station_id=0), capacity=50, passengers=[],
             forward_bus_present=True, backward_bus_present=False)
    monkeypatch.setattr(screen, 'base', lambda b: 19.25)
    monkeypatch.setattr(screen, 'score', lambda env, fleet: {})
    caps = []

    def start(cell, plan, cap):
        caps.append(cap)
        env = NS(resource_mask=CausalResourceMask(cap), state={key: bus}, continuation=True,
                 clock=3600, done=False, line_map={'7X': None}, _eligible_arrival_rate=lambda *a: .1)
        bus.last_station.station_id = 0

        def advance(commands):
            env.resource_mask.project('7X_1', commands[key], 19.25, now=env.clock)
            bus.last_station.station_id += 1
            env.clock += 1
            env.done = bus.last_station.station_id == 5
        env.advance = advance
        return env

    monkeypatch.setattr(screen, 'start', start)
    job = ((9801, 1, 'none'), screen.BASE, screen.A2, screen.EMPTY)
    _, raw = screen.baseline_job(job)
    capped, votes = screen.baseline_job(job, cap_inside_opt=True)
    partial, less = screen.baseline_job(job, cap_inside_opt=True, max_trip_hold_s=119.99)
    assert caps == [None, 180., 119.99]
    assert capped == dict(max_spent=180, projections=0)
    assert partial == dict(max_spent=119, projections=0)
    assert len(raw) == 5 and votes == raw[:3] and less == raw[:1]
    assert screen.fit_directory(False, 180) == screen.ART
    assert screen.fit_directory(True, 180) != screen.ART
    with pytest.raises(ValueError):
        screen.fit_budget(True, math.inf)


def test_aggregate_floor_feasibility_and_tick_rounding():
    cells = {('A', t, i): 60 for t in (0, 1) for i in range(5)}
    support = Counter({('A', 0, 4): 6, ('A', 0, 3): 4})
    result = screen.feasible_floors(cells, 180, support)
    assert {j for (_, t, j) in result if t == 0} == {0, 3, 4}
    assert {j for (_, t, j) in result if t == 1} == {0, 1, 2}
    assert screen.feasible_floors(cells, None) is cells
    mask = CausalResourceMask(180)
    for hold in (60., 60., 58.01):
        mask.project('A_1', hold, 0)
    assert screen.remaining_hold(mask, 'A_1') == 1
    assert screen.remaining_hold(mask, 'A_2') == 60


@pytest.mark.parametrize('live', [False, True])
def test_mpc_rejects_infeasible_future_branch(live):
    model = RollingMPC(live=live)
    z = Z('A', 0, 2, 5200, 4800, 420, 22, 60, 73)
    stop = Stop(60., .01, 0., -40., 360., 1e6, 0.)
    corridor = Corridor(8., 50., 1., (stop,) * 3)
    assert sum(model.solve(z, corridor).actions) <= 73
    with pytest.raises(ValueError, match='infeasible'):
        model.scenario_costs(z, corridor, (60, 15, 0))
    assert model.act(z._replace(remaining=0), None) == 0
    assert model.act(z._replace(remaining=1, handover_slack=0), None) == 1


def test_train_grid_scores_only_requested_budget(monkeypatch):
    class Pool:
        def map(self, run, jobs):
            for cell, plan, table, cap, continued, kind, config, collect in jobs:
                assert run.keywords == {'cap_inside_opt': True}
                assert cap == 180 and continued and cell in screen.FIT
                yield dict(Y=1., interior=1., background=1., R24=100., Rfinal=100.,
                           hours=1., max_spent=180, projections=0, fallbacks=0)

    monkeypatch.setattr(screen, 'frozen', lambda directory: {'s_star': (None, None, screen.EMPTY)})
    trial = screen.train_mpc(Pool(), configs=((5., 4, 0),), cap_inside_opt=True)
    assert trial['prices'] == {'L0_MPC': 5., 'L_MPC': 5.}
    for scores in trial['mpc_search'].values():
        assert len(scores) == 1 and {r['cap'] for r in scores[0]['guard']} == {180}


def test_accounting_bridge_adds_without_imputing_failed_steps():
    result = bridge.decompose(1200., 1892.25, 1840., 1775.75)
    assert result['delta_metric'] == 692.25
    assert result['delta_service'] == -52.25
    assert result['delta_continuation'] == -64.25
    assert (result['step0'] + result['delta_metric'] + result['delta_service']
            + result['delta_continuation']) == result['step3']
    failed = bridge.decompose(1., 4., None, None)
    assert failed['delta_service'] is None and failed['delta_continuation'] is None
    with pytest.raises(ValueError):
        bridge.decompose(1., 2., float('nan'), 4.)


def test_native_transfer_counts_completed_legs():
    scores = bridge.completed_legs({
        'rider': NS(travel_data_l=[[0, 2, 12, 2, 12, 'a'], [15, 21, 41, 6, 26, 'b']]),
        'unserved': NS(travel_data_l=[]),
    })
    assert scores['n_completed_legs'] == 2 and scores['n_completed_persons'] == 1
    assert scores['W_plus_V'] == 19 and scores['two_W_plus_V'] == 23


def test_trace_rejects_missing_vehicles_and_clock_reversals(tmp_path):
    path = tmp_path / 'trace.jsonl.gz'
    frame = dict(t=80, focus=['bus'], vehicles={'bus': {'wait': 60}})
    for second in (dict(frame, t=81), frame, dict(frame, t=82, vehicles={})):
        with gzip.open(path, 'wt') as f:
            for item in (frame, second):
                f.write(json.dumps(item) + '\n')
        if second['t'] == 81:
            assert list(forensic.parse_trace(path)) == [frame, second]
        else:
            with pytest.raises(ValueError):
                list(forensic.parse_trace(path))


def test_envelope_includes_all_registered_riders():
    bounds = forensic.failure_envelope(10, 4, 2000, 600)
    assert bounds['Y'] == [200., 320.]
    assert bounds['R'] == [.4, 1.]
    with pytest.raises(ValueError):
        forensic.failure_envelope(1, 2, 0, 0)


def test_recovery_deadhead_and_no_censored_block():
    starts = {'A_1': 0, 'B_1': 439, 'B_2': 440}
    ends = {'A_1': 100, 'B_1': 600, 'B_2': 660}
    assert matching(starts, ends, {('A', 'B'): 40}) == {('A_1', 'B_2'): 0}
    assert not matching(starts, ends, {})
    with pytest.raises(ValueError):
        matching(starts, {'A_1': 100}, {})


def test_read_only_fingerprints_fail_closed(tmp_path):
    actual = lineage.verify_siblings(strict=False)
    assert all(v['scoped_matches_pre_phase3'] for v in actual.values())
    parent = actual['SUMO_ruiguang_parent']
    if parent['matches_pre_phase3']:
        assert lineage.verify_siblings() == actual
    else:
        assert (parent['matches_initial_parent'] or parent['gitlink_only_h2oplus']) and parent['sumo_files']['matches_initial']
        with pytest.raises(AssertionError, match='parent fingerprint mismatch'):
            lineage.verify_siblings()
    bad = json.loads(lineage.reference_path().read_text())
    bad['repos']['offline-sumo']['unstaged_diff_sha256'] = '0' * 64
    fixture = tmp_path / 'wrong_manifest.json'
    fixture.write_text(json.dumps(bad))
    with pytest.raises(AssertionError, match='fingerprint mismatch'):
        lineage.verify_siblings(fixture, strict=False)


def test_saved_training_evidence_matches_budget_and_tapes():
    from . import changsha_cap180_refit as cap
    from bus_h2o.sumo_provenance import sha256

    data = cap.training(cap.FIT_DIR)
    dispatch = data['dispatch']
    contract = dispatch['contract']
    assert contract['training_seeds'] == list(screen.TRAIN)
    assert contract['cap_inside_opt'] and contract['max_trip_hold_s'] == 180
    assert contract['prior'] == screen.load_prior(continuation=True).sha256
    assert contract['common_tail'] == screen.tails()
    for name, digest in contract['calibration_sha256'].items():
        assert sha256(screen.pc._calibration_path() / name) == digest
    assert dispatch['design'] == list(map(list, screen.DESIGN))
    assert len(dispatch['scores']) == len(screen.plans()) == 10
    assert data['mpc_design'] == list(map(list, screen.FIT))

    def selected(scores):
        return min((key for key in scores if scores[key]['eligible']), key=lambda k: scores[k]['Y'])

    checked = list(dispatch['scores'].values())
    assert selected(dispatch['scores']) == dispatch['selected']
    for plan, vote, overlay in screen.frozen(cap.FIT_DIR).values():
        for table in (vote, overlay):
            assert all(table.provenance[k] == v for k, v in contract.items())
        counts = {tuple(r[:3]): r[3] for r in vote.provenance['votes']}
        runs = vote.provenance['training_runs']
        assert len(runs) == 6 and sum(counts.values()) == sum(r['activations'] for r in runs)
        assert vote.floors == screen.feasible_floors({k: 60 for k, v in counts.items() if v >= 3},
                                                     180, counts)
        options = screen.overlays(plan, vote)
        scores = overlay.provenance['scores']
        assert scores.keys() == options.keys() and selected(scores) == overlay.provenance['selected']
        assert overlay.floors == screen.feasible_floors(options[selected(scores)].floors, 180)
        assert overlay.provenance['vote_sha256'] == vote.sha256
        checked.extend(scores.values())
        checked.extend(r['metrics'] for r in runs)
    for twin in cap.TWINS:
        scores = data['mpc_search'][twin]
        assert len(scores) == len(screen.MPC_GRID)
        best = min(scores, key=lambda r: (r['excess'], r['Y']))
        assert all(best[k] == data['mpc_selected'][twin][k] for k in ('price', 'reserve', 'reserve_s'))
        for score in scores:
            assert not score['fallbacks']
            assert [(g['cap'], g['demand']) for g in score['guard']] == [(180, d) for d in screen.DEMANDS]
        checked.extend(scores)
    assert all(r['max_spent'] <= 180 and r['projections'] == 0 for r in checked)


def test_cache_rejects_truncation_tampering_and_stale_inputs(tmp_path):
    from . import changsha_cap180_refit as cap
    path = tmp_path / 'row.json'
    assert cap._load(path, 'expected') is None
    path.write_text('{"signature":')
    assert cap._load(path, 'expected') is None
    row = dict(status='failed', failure='sentinel')
    record = dict(signature='expected', row=row, row_sha256=cap._digest(row))
    path.write_text(json.dumps(record))
    assert cap._load(path, 'expected') == row
    assert cap._load(path, 'different') is None
    row['status'] = 'ok'
    path.write_text(json.dumps(record))
    assert cap._load(path, 'expected') is None


@pytest.mark.parametrize('workers', [0, 7])
def test_worker_ceiling_before_pool_or_scenario_creation(tmp_path, workers):
    from . import changsha_cap180_refit as cap
    with pytest.raises(ValueError):
        cap._pool(workers)
    with pytest.raises(ValueError):
        forensic.run(tmp_path, workers)
    with pytest.raises(ValueError):
        bridge.run(tmp_path, workers, ('native',), False)


def test_bridge_reconciles_even_at_print_precision():
    from decimal import Decimal
    values = (1399.994, 2000.006, 1852.497, 1891.503)
    path = bridge.decompose(*values)
    for name, cast in [('exact_numerators', int), ('display', Decimal)]:
        p = {k: cast(v) for k, v in path[name].items()}
        assert p['step0'] + p['delta_metric'] + p['delta_service'] + p['delta_continuation'] == p['step3']

"""Contract tests for the bounded Changsha audit."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import gzip
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

from bus_h2o.route_a.fleet_blocks import CausalResourceMask
from bus_h2o.route_a_control_screen import run_changsha_screen as screen
from bus_h2o.route_a_control_screen.features import Corridor, Stop, Z
from bus_h2o.route_a_control_screen.rolling_mpc import RollingMPC
from . import j385_forensics as forensic
from . import lineage, report, verify_route_a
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
        assert parent['gitlink_only_h2oplus'] and parent['sumo_files']['matches_initial']
        with pytest.raises(AssertionError, match='parent fingerprint mismatch'):
            lineage.verify_siblings()
    bad = json.loads(lineage.reference_path().read_text())
    bad['repos']['offline-sumo']['unstaged_diff_sha256'] = '0' * 64
    fixture = tmp_path / 'wrong_manifest.json'
    fixture.write_text(json.dumps(bad))
    with pytest.raises(AssertionError, match='fingerprint mismatch'):
        lineage.verify_siblings(fixture, strict=False)


def test_preflight_and_render_follow_the_checked_out_head(tmp_path, monkeypatch):
    history = report._load('lineage.json')
    parent = 'SUMO_ruiguang_parent'
    old = history['before'][parent]['gitlink_diff']
    target = '1234567890abcdef' * 2 + '12345678'
    previous = lineage.gitlink_target(old)
    patch = old.replace(previous, target).replace(previous[:7], target[:7])
    root = Path(json.loads(lineage.reference_path().read_bytes())['repos'][parent]['path'])
    git = lineage._git

    def observe(repo, *args):
        if repo == root / 'H2Oplus' and args == ('rev-parse', 'HEAD'):
            return target.encode()
        if repo == root and args == ('diff', '--binary'):
            return patch.encode()
        if repo == root and args == ('diff', '--name-only'):
            return b'H2Oplus\n'
        return git(repo, *args)

    monkeypatch.setattr(lineage, '_git', observe)
    monkeypatch.setattr(report, 'CACHE', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['report', '--preflight'])
    report.main()
    current = json.loads((tmp_path / 'preflight.json').read_bytes())
    assert current[parent]['gitlink_only_h2oplus'] and not current[parent]['matches_initial_parent']
    report._check_siblings(history, current, deepcopy(current))
    text = report._sibling_result(dict(fingerprints=current, strict_manifest_error='parent mismatch'))
    assert target[:8] in text and previous[:8] not in text
    assert '**no** | yes |' in report._fingerprints(current, current)
    with pytest.raises(ValueError, match='since preflight'):
        report._check_siblings(history, current, history['before'])
    with pytest.raises(ValueError, match='historical lineage'):
        report._check_siblings(dict(history, after=current), current, current)

    # Even the original parent digest is invalid if it points to a stale HEAD.
    patch = old
    with pytest.raises(AssertionError, match='parent fingerprint mismatch'):
        report.main()


def test_gitlink_requires_one_exact_mode_and_commit():
    diff = report._load('lineage.json')['before']['SUMO_ruiguang_parent']['gitlink_diff']
    target = lineage.gitlink_target(diff)
    assert target and lineage.gitlink_target(diff.rstrip() + '-dirty\n') == target
    for bad in (diff + diff, diff.replace('160000', '100644'), diff.replace('H2Oplus', 'other'),
                diff.replace(lineage.FROZEN_MASTER, '0' * 40), diff.rstrip() + '0\n'):
        assert lineage.gitlink_target(bad) is None


def test_preflight_rejects_changed_untracked_sumo_bytes(tmp_path, monkeypatch):
    tree = tmp_path / 'SUMO_ruiguang'
    tree.mkdir()
    for index in range(165):
        (tree / str(index)).write_bytes(b'original')
    inventory = lineage._sumo_files
    monkeypatch.setattr(lineage, 'INITIAL_SUMO_FILES', inventory(tree)['tree_sha256'])
    monkeypatch.setattr(lineage, '_sumo_files', lambda root: inventory(tree))
    (tree / '42').write_bytes(b'modified')
    monkeypatch.setattr(report, 'CACHE', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['report', '--preflight'])
    with pytest.raises(AssertionError, match='SUMO files changed'):
        report.main()
    assert not (tmp_path / 'preflight.json').exists()


@pytest.mark.parametrize('name,field', [
    ('offline-sumo', 'head'), (lineage.CATEGORICAL, 'unstaged_diff_sha256'),
    ('SUMO_ruiguang_parent', 'scoped'), ('SUMO_ruiguang_parent', 'sumo_files'),
])
def test_preflight_and_build_reject_changed_invariants(tmp_path, monkeypatch, name, field):
    history = report._load('lineage.json')
    drift = deepcopy(history['before'])
    if field == 'sumo_files':
        drift[name][field]['tree_sha256'] = '0' * 64
    elif field == 'scoped':
        drift[name][field]['unstaged_diff_bytes'] += 1
    else:
        drift[name][field] = 'changed'
    monkeypatch.setattr(report, 'CACHE', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['report', '--preflight'])
    monkeypatch.setattr(lineage, 'verify_siblings', lambda *, strict: drift)
    with pytest.raises(ValueError, match='lineage inventory'):
        report.main()
    assert not (tmp_path / 'preflight.json').exists()
    with pytest.raises(ValueError, match='lineage inventory'):
        report._check_siblings(history, drift, drift)


def test_route_fixtures_isolate_existing_sidecar(tmp_path, monkeypatch):
    root = tmp_path / 'checkout'
    package = root / 'bus_h2o'
    package.mkdir(parents=True)
    for name in ('route_a', 'training_scenarios_v6', 'sumo_env'):
        (package / name).symlink_to(verify_route_a.ROOT / 'bus_h2o' / name)
    datasets = package / 'datasets_v7'
    output = datasets / 'route_a_clean_210'
    output.mkdir(parents=True)
    original = output / 'manifest.json'
    original.write_bytes(b'preserve me')
    before = original.stat()
    for name in ('formal_v2_behavior', 'formal_v2_zero', 'formal_v2_full'):
        (datasets / name).symlink_to(verify_route_a.ROOT / 'bus_h2o/datasets_v7' / name)
    monkeypatch.setattr(verify_route_a, 'CACHE', tmp_path / 'cache')
    env = dict(os.environ, PYTHONPATH=str(verify_route_a.ROOT), PYTHONDONTWRITEBYTECODE='1')
    monkeypatch.setattr(verify_route_a, 'ROOT', root)
    with verify_route_a.route_fixtures() as workspace:
        subprocess.run([sys.executable, '-c', """
from pathlib import Path
from bus_h2o.route_a import causal_offline_data as offline
output, = offline.build_clean_210_sidecar.__defaults__
assert output == offline.OUTPUT_DIR == Path.cwd() / 'bus_h2o/datasets_v7/route_a_clean_210'
output.mkdir()
(output / 'manifest.json').write_bytes(b'private')
"""], cwd=workspace, env=env, check=True)
        assert (workspace / output.relative_to(root) / 'manifest.json').read_bytes() == b'private'
    assert not workspace.exists()
    assert list(output.iterdir()) == [original] and original.read_bytes() == b'preserve me'
    assert original.stat().st_ino == before.st_ino and original.stat().st_mtime_ns == before.st_mtime_ns


def test_verification_distinguishes_full_and_non_live_runs(tmp_path):
    path = tmp_path / 'pass2.log'
    path.write_text('83 passed in 5.00s\n')
    full = verify_route_a.suite_record(2, path)
    assert full['passed'] == 83 and full['deselected'] == 0 and '-k' not in full['argv']
    path.write_text('68 passed, 15 deselected in 4.20s\n')
    limited = verify_route_a.suite_record(2, path, no_sumo=True)
    assert limited['passed'] == 68 and limited['deselected'] == 15 and '-k' in limited['argv']
    with pytest.raises(ValueError):
        verify_route_a.suite_record(2, path)
    path.write_text('67 passed, 1 skipped, 15 deselected in 4.20s\n')
    with pytest.raises(ValueError):
        verify_route_a.suite_record(2, path, no_sumo=True)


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

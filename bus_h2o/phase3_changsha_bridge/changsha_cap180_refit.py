"""Refit Changsha schedules, feasible static floors and both MPC twins on train days."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import gzip
import inspect
import json
from hashlib import sha256
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import mean
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory

from bus_h2o.route_a import pilot_1a_runner as pilot
from bus_h2o.route_a.causal_prior import _digest
from bus_h2o.route_a.continuation import CORE_END, DRAIN_END, fast_accounting, scenario_journeys
from bus_h2o.route_a.shocks import shock_metadata
from bus_h2o.route_a_control_screen.rolling_mpc import RollingMPC
from bus_h2o.route_a_control_screen import run_changsha_screen as screen
from bus_h2o.sumo_provenance import hash_files, load_validated_scenario
from .turnaround import audit_turns, deadheads, frozen_turns

CAP = 180.0
FIT_DIR = screen.fit_directory(True, CAP)
OUTPUT = Path(__file__).resolve().parent / 'diagnostics'


def _worker_init():
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    sys.dont_write_bytecode = True


def _pool(workers):
    if not 1 <= workers <= 6:
        raise ValueError('workers must be between 1 and 6')
    return ProcessPoolExecutor(max_workers=workers, initializer=_worker_init)


def refit(workers=4, max_trip_hold_s=CAP):
    options = dict(cap_inside_opt=True, max_trip_hold_s=max_trip_hold_s)
    directory = screen.fit_directory(**options)
    screen.setup()
    with _pool(workers) as pool:
        screen.timetable(pool, **options)
        screen.freeze(pool, **options)
        policies = screen.train_mpc(pool, **options)
    path = directory / 'P_s_v2.json'
    screen.write(path, dict(json.loads(path.read_text()), policies=dict(
        policies, design=screen.FIT, timeout_ms=screen.REFIT_TIMEOUT_MS, **options)))


def fitted(name='s_star', directory=FIT_DIR):
    plan, vote, overlay = screen.frozen(directory)[name]
    fit = json.loads((directory / 'P_s_v2.json').read_text())['policies']
    configs = {arm: dict(live=arm == 'L_MPC', price=price, timeout_ms=screen.REFIT_TIMEOUT_MS,
                         reserve=fit['reserves'][arm],
                         reserve_s=fit['reserves_s'][arm]) for arm, price in fit['prices'].items()}
    return plan, vote, overlay, configs


def live_sentinel(job):
    """Run with the same audit, actor adapter and scenario as bridge Step 3."""
    from .tdag059_overlap_bridge import F, TAIL, _run
    folder, schedule, arm = job
    key = F if arm == screen.F else arm + '_cap180' if arm.endswith('MPC') else arm
    return _run((folder, 1.25, key, TAIL), sentinel_plan=schedule)


BLOCKS = (9101, 9102)
BUDGETS = (60, 120, 180, 300, None)
TWINS = ('L0_MPC', 'L_MPC')
ARMS = (screen.A0, screen.A1, screen.F, screen.P, *TWINS)
SCHEDULES = ('s_star', 's_0')


def _folder(root, block, scale):
    suffix = format(scale, 'g').replace('.', 'p')
    return root / f'demand_{suffix}_jitter120s_seed{pilot.BLOCKS[block]}'


@lru_cache(maxsize=2)
def _tape(root, block, scale):
    folder = _folder(root, block, scale)
    manifest = json.loads((folder / 'manifest.json').read_bytes())
    if (manifest['selection_seed'], manifest['demand_scale'], manifest['depart_jitter_seconds']) != (
            pilot.BLOCKS[block], scale, 120):
        raise ValueError('wrong scenario')
    files = {Path(k).name: v for k, v in manifest['scenario_sha256'].items()}
    for name, digest in files.items():
        if sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'changed {name}')
    core = scenario_journeys(folder, screen.engine().journey_demand['journeys'])
    if len(core) != manifest['scaled_total_persons']:
        raise ValueError('missing core riders')
    return pilot.BLOCKS[block], core


def fast_job(job):
    """Evaluate a frozen policy on the exact scale/jitter XML for a sentinel."""
    root, meta, plan, table, config = job
    block, demand, cap = meta['block'], meta['demand'], meta['cap']
    arm, inside = meta['arm'], meta['fit'] == 'refit'
    mpc = RollingMPC(**config) if config else None
    env = screen.start((block, demand, meta['shock']), plan, cap, True, bool(mpc),
                       scenario=_tape(root, block, demand))
    while not env.done:
        if mpc is None or env.clock >= CORE_END:
            actions = screen.planned(env, arm, table, cap_inside_opt=inside)
        else:
            actions = {}
            for key, bus in env.state.items():
                visit = key[0], bus.trip_id, bus.last_station.station_id
                z = env.sensors.from_headway(env, *visit, env.clock, screen.base(bus),
                                             table.get(visit, 0))
                corridor = None
                if z.remaining >= 1 and not mpc.handover(z):
                    corridor = env.sensors.corridor(env if mpc.live else None, key, z, live=mpc.live)
                actions[key] = mpc.act(z, corridor)
        env.advance(actions)
    env.close_ledgers()
    cohorts = fast_accounting(env)
    mask = env.resource_mask
    departures = {r['journey_id']: r['source_departure_time'] for r in env._pending_initial_journeys}
    if (env.clock != DRAIN_END or departures.keys() != env._departed_journey_ids
            or env.last_episode_journey_summary['journey_state_balance_error']):
        raise RuntimeError('incomplete ledger')
    spent = max(mask.spent.values())
    if (cap is not None and spent > cap) or (inside and mask.projection_count):
        raise RuntimeError('capped controller issued infeasible action')
    return dict(meta, status='ok', mpc_config=config, departures_sha256=_digest(departures),
                timetable_sha256=plan.sha256, table_sha256=table.sha256,
                fleet_blocks=cohorts.pop('fleet_blocks'), cohorts=cohorts,
                departed_trip_times=dict(env.departed_trip_times),
                completed_trip_times=dict(env.completed_trip_times),
                decision_count=len(mask.log), projection_count=mask.projection_count,
                quantized_hold=sum(mask.spent.values()), max_trip_spent_s=spent,
                actions_sha256=_digest([(r['bus_id'], r['decision_time'], r['projected_hold'])
                                        for r in mask.log]),
                fallbacks=mpc.fallbacks if mpc else 0)


def jobs(root, fit):
    """Transport a single train-selected rule across evaluation budgets."""
    directory = FIT_DIR if fit == 'refit' else screen.ART
    policies = {schedule: fitted(schedule, directory) for schedule in SCHEDULES}
    for block, demand in product(BLOCKS, screen.DEMANDS):
        for schedule, (plan, vote, overlay, configs) in policies.items():
            shocks = screen.SHOCKS if schedule == 's_star' else ('none',)
            for shock in shocks:
                budgets = BUDGETS if (fit == 'refit' and schedule == 's_star' and shock == 'none') else (180,)
                for cap in budgets:
                    for arm in ARMS:
                        if arm == screen.P and vote.floors == overlay.floors:
                            continue
                        table = vote if arm == screen.F else screen.EMPTY if arm in (
                            screen.A0, screen.A1) else overlay
                        meta = dict(fit=fit, schedule=schedule, block=block, demand=demand,
                                    shock=shock, arm=arm, cap=cap)
                        yield root, meta, plan, table, configs.get(arm)


def _source(folders, *, live):
    """Bind cached decisions to code, fitted policies, scenario inputs and calibration."""
    package = OUTPUT.parents[1]
    calibrated = screen.pc._calibration_path()
    paths = [package / 'passenger_time.py', package / 'envs/all_lines_sim_env.py',
             screen.ROOT / '_fluid.pyx', calibrated.parent / 'network_data/a_sorted_busline_edge.xml']
    paths += [calibrated / name for name in ('simulator_journeys_v1.json',
              'observation_speed_profiles_v7_v1.npz', 'segment_runtime_calibration_v7_v4.json')]
    paths += [p for p in (calibrated / 'data').rglob('*') if p.is_file()]
    for module in ('route_a', 'route_a_control_screen', 'sim_core'):
        paths += [p for p in (package / module).glob('*.py') if not p.name.startswith('test_')]
    functions = [fitted, live_sentinel] if live else [fitted, _tape, fast_job, jobs]
    packages = ['numpy']
    if live:
        from .tdag059_overlap_bridge import _mpc_adapter, _run, _score
        functions += [_mpc_adapter, _run, _score]
        online = pilot.resolve_sumo_root() / 'online_control'
        paths += [OUTPUT.parent / 'live_mpc.py', package / 'sumo_env/rl_bridge.py']
        paths += list((online / 'sim_obj').glob('*.py'))
        paths += list((online / 'initialize_obj').glob('*.xml'))
        paths += list(FIT_DIR.glob('*_v2.json'))
        packages += ['eclipse-sumo', 'traci', 'libsumo', 'sumolib']
    scenarios = {}
    for folder in folders:
        _, evidence = load_validated_scenario(folder / 'manifest.json')
        # The temporary .sumocfg embeds a fresh absolute scenario path on each invocation.
        scenarios[folder.name] = dict(source=evidence['source_sha256'],
            inputs={Path(k).name: v for k, v in evidence['runtime_input_sha256'].items()
                    if not k.endswith('.sumocfg')})
    return _digest(dict(inputs=hash_files(paths), prior=screen.load_prior(continuation=True).sha256,
                        tail=dict(screen.frozen_tail_launches()), scenarios=scenarios, cap=CAP,
                        python=sys.version, versions={p: version(p) for p in packages},
                        code=[inspect.getsource(f) for f in functions]))


def _load(path, signature):
    """Treat missing, damaged and superseded records as pending jobs."""
    try:
        saved = json.loads(path.read_bytes())
        row = saved['row']
        if (saved['signature'] == signature and saved['row_sha256'] == _digest(row)
                and row['status'] in ('ok', 'failed')):
            return row
    except (FileNotFoundError, KeyError, ValueError, TypeError):
        pass
    return None


@lru_cache(None)
def _prepare_fast_worker():
    # Never freeze a live SUMO episode. Each worker finishes its native jobs first.
    screen.setup()


def _checkpoint(task):
    """Publish inside the worker immediately, independent of pool result ordering."""
    path, signature, live, job = task
    if not live:
        _prepare_fast_worker()
    row = (live_sentinel if live else fast_job)(job)
    row = json.loads(json.dumps(row, allow_nan=False))
    with NamedTemporaryFile('w', dir=path.parent, delete=False) as tmp:
        json.dump(dict(signature=signature, row_sha256=_digest(row), row=row),
                  tmp, allow_nan=False, separators=(',', ':'))
    Path(tmp.name).replace(path)


def _live_tasks(cache, folder):
    source = _source([folder], live=True)
    for schedule, arm in product(SCHEDULES, (screen.A0, screen.F, *TWINS)):
        path = cache / 'live' / f'{schedule}_{arm}.json'
        yield path, _digest([source, schedule, arm]), True, (folder, schedule, arm)


def cached_live(cache, folder, schedule, arm):
    """Expose a verified continued b9101 1.25× cell to the native bridge."""
    for path, signature, _, job in _live_tasks(cache, folder):
        if job[1:] == (schedule, arm):
            return _load(path, signature)
    raise ValueError('unknown cap sentinel')


def _fast_tasks(cache, root):
    source = _source([_folder(root, b, d) for b, d in product(BLOCKS, screen.DEMANDS)], live=False)
    for fit in ('original', 'refit'):
        for job in jobs(root, fit):
            _, meta, plan, table, config = job
            path = cache / 'fast' / ('_'.join(map(str, _id(meta))) + '.json')
            signature = _digest([source, meta, plan.sha256, table.sha256, config])
            yield path, signature, False, job


def _run_pending(cache, root, workers, stage):
    """One shared pool avoids any overlap of independent six-worker pools."""
    tasks = []
    for name in ('live', 'fast'):
        if stage not in (name, 'all'):
            continue
        (cache / name).mkdir(parents=True, exist_ok=True)
        jobs = list(_live_tasks(cache, _folder(root, 9101, 1.25)) if name == 'live'
                    else _fast_tasks(cache, root))
        pending = [task for task in jobs if _load(*task[:2]) is None]
        print(f'{name} pending {len(pending)}/{len(jobs)}', flush=True)
        tasks.extend(pending)
    if not tasks:
        return
    with _pool(workers) as pool:
        futures = [pool.submit(_checkpoint, task) for task in tasks]
        for index, future in enumerate(as_completed(futures), start=1):
            future.result()
            if index <= 8 or index % 12 == 0 or index == len(tasks):
                print(f'completed {index}/{len(tasks)}', flush=True)


def training(directory):
    """Expose the full pre-evaluation search, including rejected candidates."""
    source = {path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(directory.glob('*.json'))}
    plan = json.loads((directory / 's_star_v2.json').read_bytes())
    policies = json.loads((directory / 'P_s_v2.json').read_bytes())['policies']
    output = dict(files=source, dispatch=plan, schedules={}, mpc_design=policies['design'],
                  mpc_search=policies['mpc_search'], mpc_selected=fitted(directory=directory)[3])
    for schedule, (timetable, table, overlay) in screen.frozen(directory).items():
        output['schedules'][schedule] = dict(
            timetable_sha256=timetable.sha256, voting_cells=len(table), vote_sha256=table.sha256,
            overlay=overlay.provenance['selected'], overlay_sha256=overlay.sha256,
            overlay_search=overlay.provenance['scores'], training=table.provenance['training_runs'])
    return output


def metrics(row):
    cohorts = row['cohorts']
    core, bg = cohorts['core'], cohorts['background']
    fleet = row['fleet_blocks']
    return dict(Y=core['Y'], W=core['W'], V=core['V'], interior=cohorts['entry_bands']['3600-10800']['Y'],
                background=bg['Y'], R_core=core['R_phys_final']*100, R_bg=bg['R_phys_final']*100,
                U_core=core['N']-core['completed_count'], U_bg=bg['N']-bg['completed_count'],
                hours=fleet['active_bus_hours'], peak=fleet['peak_active_vehicles'],
                K=fleet['min_fleet_lower_bound'], K_route=row['turnaround']['K_route'],
                held=row['quantized_hold'], max_trip=row['max_trip_spent_s'])


def _pair(ref, row):
    if ref['status'] != 'ok' or row['status'] != 'ok':
        return None
    a, b = ref['metrics'], row['metrics']
    return dict(delta={k: b[k]-a[k] for k in a}, frozen_turns=frozen_turns(ref, row))


def _id(row):
    return tuple(row[k] for k in ('block', 'demand', 'shock', 'schedule', 'cap', 'fit', 'arm'))


def _summarize(rows):
    """Never average a successful subset, even if an additional sentinel fails."""
    if not rows:
        raise ValueError('missing comparison')
    failed = sum(r['status'] != 'ok' for r in rows)
    result = dict(n=len(rows), failed=failed)
    if failed:
        return result
    result.update({k: mean(r['metrics'][k] for r in rows) for k in rows[0]['metrics']})
    result.update(projections=sum(r['projection_count'] for r in rows),
                  largest_trip=max(r['metrics']['max_trip'] for r in rows),
                  largest_peak=max(r['metrics']['peak'] for r in rows))
    for comparison in ('vs_original', 'vs_A0', 'vs_published_A0_cap180'):
        if all(r.get(comparison) for r in rows):
            changes = [r[comparison] for r in rows]
            delta = [r['delta'] for r in changes]
            result[comparison] = dict(
                delta={k: mean(d[k] for d in delta) for k in delta[0]},
                increases={k: sum(d[k] > 0 for d in delta) for k in ('K', 'K_route', 'peak', 'hours')},
                missed_turns=sum(c['frozen_turns']['missed'] for c in changes),
                days_with_missed_turns=sum(c['frozen_turns']['missed'] > 0 for c in changes))
    return result


def _prepare(rows, tapes, trip_times, *, live):
    index = {}
    slots = {plan.sha256: {**plan.launches, **screen.frozen_tail_launches()}
             for directory in (FIT_DIR, screen.ART) for plan, _, _ in screen.frozen(directory).values()}
    for row in rows:
        key = _id(row)
        if key in index:
            raise ValueError(f'duplicate trial {key}')
        index[key] = row
        if row['status'] != 'ok':
            if not live:
                raise RuntimeError('failed fast trial')
            continue
        block, demand, shock = key[:3]
        digest = row['departures_sha256']
        if digest != tapes.setdefault((block, demand, shock), digest):
            raise ValueError(f'unpaired demand {key}')
        if (row['cap'] is not None and row['max_trip_spent_s'] > row['cap']
                or row['fit'] == 'refit' and row['projection_count']):
            raise ValueError('infeasible trial')
        if row.get('fallbacks', 0) or row.get('mpc_stats', {}).get('fallback_rate'):
            raise ValueError('replay timed out')
        row['turnaround'] = audit_turns(row, slots[row['timetable_sha256']], live)
        row['metrics'] = metrics(row)
        pairs = {k: [v, row['completed_trip_times'][k]] for k, v in row['departed_trip_times'].items()}
        row['trip_times_sha256'] = _digest(pairs)
        trip_times[row['trip_times_sha256']] = pairs
    for key, row in index.items():
        block, demand, shock, schedule, cap, fit, arm = key
        cell = block, demand, shock
        row['vs_A0'] = _pair(index[cell + (schedule, cap, fit, screen.A0)], row)
        if shock == 'none':
            row['vs_published_A0_cap180'] = _pair(index[cell + ('s_0', 180, fit, screen.A0)], row)
        if not live and cap == 180 and fit == 'refit':
            row['vs_original'] = _pair(index[cell + (schedule, cap, 'original', arm)], row)
    for row in rows:
        for k in ('departed_trip_times', 'completed_trip_times', '_turns', '_slots'):
            row.pop(k, None)
    return index


def _read_fast(folder, root):
    raw = {}
    for path, signature, _, job in _fast_tasks(folder, root):
        _, meta, plan, table, config = job
        row = _load(path, signature)
        key = _id(meta)
        if row is None or key in raw or _id(row) != key:
            raise ValueError(f'missing, duplicate or stale fast cell {key}')
        if (row['timetable_sha256'] != plan.sha256 or row['table_sha256'] != table.sha256
                or row.get('mpc_config') != config):
            raise ValueError(f'stale fast policy {meta}')
        raw[key] = row
    for fit, directory in [('refit', FIT_DIR), ('original', screen.ART)]:
        for schedule, (_, vote, overlay) in screen.frozen(directory).items():
            if vote.floors == overlay.floors:
                for key, row in list(raw.items()):
                    if key[3] == schedule and key[5:] == (fit, screen.F):
                        raw[key[:-1] + (screen.P,)] = dict(row, arm=screen.P,
                                                           table_sha256=overlay.sha256,
                                                           equivalent_to=screen.F)
    return list(raw.values())


def _read_live(folder, root):
    rows = []
    for path, signature, _, job in _live_tasks(folder, _folder(root, 9101, 1.25)):
        _, schedule, arm = job
        row = _load(path, signature)
        if row is None:
            raise ValueError(f'missing or stale live cell {schedule} {arm}')
        plan, vote, overlay, configs = fitted(schedule)
        table = vote if arm == screen.F else overlay if arm in TWINS else None
        expected_arm = ('F_closed_v2' if arm == screen.F else
                        arm + '_cap180' if arm in TWINS else arm)
        launches = {**plan.launches, **screen.frozen_tail_launches()}
        if (row['arm'] != expected_arm or row['mode'] != 'continued'
                or row['manifest']['published_launches_sha256'] != _digest(launches)
                or row['manifest']['demand_seed'] != pilot.BLOCKS[9101]
                or row['manifest']['shock'] != shock_metadata('none')
                or row['max_trip_hold_s'] != CAP or row['horizon_s'] != DRAIN_END or row['demand'] != 1.25
                or row['table_sha256'] != (table.sha256 if table is not None else None)
                or row.get('mpc_config') != configs.get(arm)):
            raise ValueError('live and fast policy differ')
        rows.append(dict(row, block=9101, demand=1.25, schedule=schedule, shock='none',
                         cap=180, arm=arm, fit='refit', timetable_sha256=plan.sha256))
    return rows


def assemble(folder, root):
    """Validate complete paired cells, persist interval evidence and aggregate."""
    fast, live = _read_fast(folder, root), _read_live(folder, root)
    trips, tapes = {}, {}
    _prepare(fast, tapes, trips, live=False)
    _prepare(live, tapes, trips, live=True)
    archive = OUTPUT / 'cap_trip_intervals.json.gz'
    payload = json.dumps(trips, sort_keys=True, separators=(',', ':'), allow_nan=False)
    archive.write_bytes(gzip.compress(payload.encode(), mtime=0))
    inputs = []
    for block, demand in product(BLOCKS, screen.DEMANDS):
        scenario = _folder(root, block, demand)
        manifest = json.loads((scenario / 'manifest.json').read_bytes())
        inputs.append(dict(block=block, demand=demand, demand_seed=pilot.BLOCKS[block],
                           background_seed=pilot.BLOCKS[block] + 100000, depart_jitter_seconds=120,
                           registered_core=manifest['scaled_total_persons'],
                           passenger_sha256={Path(k).name: v for k, v in manifest['scenario_sha256'].items()
                                             if Path(k).suffix == '.xml'}))
    primary = [r for r in fast if r['cap'] == 180 and r['schedule'] == 's_star']
    comparisons = [dict(arm=arm, fit=fit, demand=demand, **_summarize(
        [r for r in primary if r['arm'] == arm and r['fit'] == fit
         and (demand == 'all' or r['demand'] == demand)]))
        for arm, fit, demand in product(ARMS, ('original', 'refit'), ('all', *screen.DEMANDS))]
    frontier = [dict(arm=arm, cap=cap, **_summarize(
        [r for r in fast if r['schedule'] == 's_star' and r['shock'] == 'none'
         and r['fit'] == 'refit' and r['cap'] == cap and r['arm'] == arm]))
        for arm, cap in product(ARMS, BUDGETS)]
    result = dict(training=dict(refit=training(FIT_DIR), original=training(screen.ART)),
                  service='route_a_service_v2', handover_s=CORE_END, drain_s=DRAIN_END, inputs=inputs,
                  shock_clocks=[shock_metadata(s) for s in screen.SHOCKS],
                  deadheads={mode: {f'{a}->{b}': data for (a, b), data in deadheads(mode == 'live').items()}
                             for mode in ('fast', 'live')},
                  intervals=dict(file=archive.name, sha256=sha256(archive.read_bytes()).hexdigest(),
                                 columns=['departed', 'completed'], unique=len(trips)),
                  fast=fast, live=live, comparisons=comparisons, frontier=frontier)
    screen.write(OUTPUT / 'cap_results.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=4)
    parser.add_argument('--stage', choices=('live', 'fast', 'assemble', 'all'), default='all')
    parser.add_argument('--cache-dir', type=Path, default=OUTPUT.parent / '.cache/cap180',
                        help='Reuse validated per-job checkpoints across processes and restarts.')
    parser.add_argument('--refit', action='store_true', help='Regenerate training artifacts first.')
    parser.add_argument('--compile-dir', type=Path)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    OUTPUT.mkdir(exist_ok=True)
    if args.compile_dir and args.stage != 'assemble':
        from bus_h2o.route_a_control_screen.rolling_mpc import enable_compiled_stage
        enable_compiled_stage(args.compile_dir)
    if args.refit:
        refit(args.workers)
    with TemporaryDirectory(prefix='cap-replay-') as tmp:
        root = Path(tmp)
        cells = [(9101, 1.25)] if args.stage == 'live' else product(BLOCKS, screen.DEMANDS)
        for block, demand in cells:
            pilot.generate_scenario(block, demand, scenario_root=root)
        if args.stage != 'assemble':
            _run_pending(args.cache_dir, root, args.workers, args.stage)
        if args.stage in ('assemble', 'all'):
            assemble(args.cache_dir, root)


if __name__ == '__main__':
    main()

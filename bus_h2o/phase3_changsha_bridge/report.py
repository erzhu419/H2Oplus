"""Assemble the audit and re-check worktree controls at the reporting boundary."""
from __future__ import annotations

import gzip
import json
from hashlib import sha256
from itertools import accumulate
from math import isclose
from pathlib import Path
import subprocess
import sys
from importlib.metadata import version

from . import changsha_cap180_refit as cap
from . import j385_forensics as j385
from . import evidence, lineage, verify_route_a
from . import tdag059_overlap_bridge as bridge

OUT = cap.OUTPUT
REPORT = OUT / 'phase3_changsha_and_bridge_report'
NAMES = dict(A0_zero='A0', A1_h_H='A1', F_closed='F', P_s='P', L0_MPC='L0', L_MPC='L')


def _table(header, rows):
    return '\n'.join('| ' + ' | '.join(map(str, row)) + ' |' for row in
                     [header, ['---'] * len(header), *rows])


def _group(row):
    return ['—' if row.get(k) is None else f'{row[k]:.2f}' for k in (
        'Y', 'interior', 'background', 'U_core', 'U_bg', 'R_core', 'R_bg', 'hours', 'peak', 'K', 'K_route')]


METRICS = ['Y', 'Interior', 'Background', 'U core', 'U bg', 'R core %', 'R bg %',
           'Hours', 'Peak', 'K', 'K route']


def _decision(fit, arm):
    return min(fit['mpc_search'][arm], key=lambda trial: (trial['excess'], trial['Y']))


def _comparison(data, detail=False):
    header = ['Arm', 'Fit', 'Demand', *METRICS, 'ΔY', 'Clips']
    rows = []
    for entry in data['comparisons']:
        if (entry['demand'] == 'all') == detail:
            continue
        diff = entry.get('vs_original')
        rows.append([NAMES[entry['arm']], entry['fit'], entry['demand'], *_group(entry),
                     f"{diff['delta']['Y']:+.3f}" if diff else '—', entry['projections']])
    return _table(header, rows)


def _frontier(data, *, full):
    rows = []
    for row in data['frontier']:
        if not full and row['arm'] not in (cap.screen.F, *cap.TWINS):
            continue
        rows.append([NAMES[row['arm']], row['cap'] or '∞', *_group(row), row['largest_trip'],
                     row['largest_peak'], row['vs_A0']['increases']['K_route']])
    return _table(['Arm', 'Budget', *METRICS, 'Max s/trip', 'Max peak', 'K route ↑ /6'], rows)


def _budget_finding(data):
    frontier = {(row['arm'], row['cap']): row for row in data['frontier']}
    changes = [frontier[arm, 300]['Y'] - frontier[arm, 180]['Y']
               for arm in (cap.screen.F, *cap.TWINS)]
    limited = frontier['L_MPC', 180]
    unlimited = frontier['L_MPC', None]
    return (f"Raising the budget from 180 to 300 s changed mean core Y by {changes[0]:+.2f} s "
            f"for F, {changes[1]:+.2f} for L0 and {changes[2]:+.2f} for L. For L, removing "
            f"the cap changed Y by {unlimited['Y'] - limited['Y']:+.2f} s relative to 180 s "
            f"and added {unlimited['hours'] - limited['hours']:.2f} active bus-hours. "
            f"One uncapped L trip accumulated {unlimited['largest_trip']:,} hold ticks. "
            "The frontier describes a fixed controller under different budgets. "
            "No separate optimization was run at the other budgets.")


def _live(data):
    return _table(['Plan', 'Arm', 'Status', *METRICS, 'Max s/trip', 'A0 turn misses'], [
        [r['schedule'], NAMES[r['arm']], r.get('failure', r['status']), *_group(r.get('metrics', {})),
         r.get('max_trip_spent_s', '—'), r['vs_A0']['frozen_turns']['missed'] if r.get('vs_A0') else '—']
        for r in data['live']])


def _sentinel_finding(data):
    cells = {row['arm']: row for row in data['live'] if row['schedule'] == 's_star'}
    if any(row['status'] != 'ok' for row in cells.values()):
        return 'A native sentinel failed. A complete four-arm fleet comparison is unavailable.'
    a0, fixed, restricted, live = (cells[k] for k in (cap.screen.A0, cap.screen.F, *cap.TWINS))
    vehicles = [r['metrics']['K_route'] for r in (a0, fixed, restricted, live)]
    misses = [r['vs_A0']['frozen_turns']['missed'] for r in (fixed, restricted, live)]
    gap = live['metrics']['Y'] - restricted['metrics']['Y']
    runs = [r for r in data['live'] if r['status'] == 'ok']
    completed = sum(r['trips'] == 533 for r in runs)
    differences = [r['live_minus_fast']['Y'] for r in data['parity'] if r['status'] == 'ok']
    return (f"{completed} of {len(data['live'])} native runs completed all 533 trips. "
            f"Successful runs recorded {sum(r['missed_alightings'] for r in runs)} missed exits "
            f"and {sum(r['projection_count'] for r in runs)} actuator clips. "
            f"Each run used {a0['cohorts']['core']['N']:,} core and "
            f"{a0['cohorts']['background']['N']:,} background entrants. "
            f"Native minus fast core Y ranged from {min(differences):+.2f} to "
            f"{max(differences):+.2f} s per entrant. "
            f"On the selected schedule, L minus L0 was {gap:+.3f} core seconds per entrant "
            "in the single native 1.25× cell. Such a small difference on one tape gives little "
            "evidence for a live-information advantage. With routed deadheads, A0, F, L0 and L "
            f"required {vehicles[0]}, {vehicles[1]}, {vehicles[2]} and {vehicles[3]} vehicles. "
            f"F, L0 and L missed {misses[0]}, {misses[1]} and {misses[2]} of the "
            f"{a0['vs_A0']['frozen_turns']['connections']} A0 connections. "
            "L0 matched A0’s minimum fleet after reassigning trips, while F and L required more "
            "vehicles in this model. The 180 s account did not protect the original turns.")


def _neutrality(data):
    rows = []
    for row in data['comparisons']:
        if row['demand'] != 'all' or row['fit'] != 'refit':
            continue
        for comparison, label in [('vs_original', 'Original'), ('vs_A0', 'A0')]:
            change = row[comparison]
            inc = change['increases']
            rows.append([NAMES[row['arm']], label, row['n'], f"{change['delta']['hours']:+.3f}",
                         inc['hours'], inc['peak'], inc['K'], inc['K_route'],
                         change['days_with_missed_turns'], change['missed_turns']])
    return _table(['Arm', 'Ref', 'Cells', 'Mean Δhours', 'Hours ↑', 'Peak ↑', 'K ↑',
                   'K route ↑', 'Cells with misses', 'Missed connections'], rows)


def _cap_markdown(data):
    dispatch, twin_rows = [], []
    shared = sum('equivalent_to' in row for row in data['fast'])
    for name, fit in data['training'].items():
        for schedule, entry in fit['schedules'].items():
            dispatch.append([name, schedule, fit['dispatch']['selected'] if schedule == 's_star' else '(0, 0)',
                             entry['voting_cells'], entry['overlay'], entry['timetable_sha256']])
        for arm in cap.TWINS:
            best = _decision(fit, arm)
            twin_rows.append([name, arm, len(fit['mpc_search'][arm]), best['price'], best['reserve'],
                              best['reserve_s'], f"{best['excess']:.3f}", f"{best['Y']:.3f}"])
    out = [
        '## Holding limits inside the Changsha optimization',
        'The refitted `s_star` is `s*_cap180`, and `s_0` is the published schedule. '
        'F, L0 and L in the refit rows stand for `F_closed_v2_cap180`, `L0_MPC_cap180` and '
        '`L_MPC_cap180`. Original rows use the earlier policy with a 180 s execution limit. '
        'A0 and A1 isolate the schedule and common control rules.',
        'Training uses days 9801–9806. The 12 dispatch cells cross demand with no shock, two '
        'translated pulses and the primary speed drop. Each of ten candidate timetables is scored '
        'with the trip account already active. The mean interior and background increases must each '
        'stay within 5 s per passenger relative to the zero shift. Lowest eligible mean core Y wins. '
        'Offsets apply to the two original median-headway groups, with the last slot tapered to '
        'protect the fixed tail. The dispatch shift does not count as a stop hold.',
        _table(['Fit', 'Plan', 'Offsets (s)', 'F cells', 'Overlay', 'Core launch SHA-256'], dispatch),
        'On each schedule, a closed-loop A2 activation earns one vote only when 60 seconds remain '
        'available. Three or more of six nominal training days qualify. A trip retains full cells '
        'by descending vote count, breaking ties at earlier stops. The overlay search evaluates zero, '
        'the voted table and five profiles under the same account. F denotes the voted table and P '
        f"the selected overlay. The {len(data['fast']) - shared} fast runs supply "
        f"{len(data['fast'])} rows because {shared} P rows share the identical F policy. "
        'A0 requests zero and A1 '
        'uses the raw headway rule. A0 also follows the common tail policy.',
        'The original artifacts fit dispatch and floors uncapped. Their MPC search already evaluated '
        'both unlimited and 180 s budgets and debited future actions in its beam. The original '
        'comparison replays those frozen choices with the execution mask. The new fit evaluates '
        'every candidate only at 180 s. Both use the original six-day MPC design, eight forecast '
        'tapes, 900 s horizon and beam width eight. Each twin minimizes worst positive excess '
        'above 5 s of interior or background harm by demand, then core Y. Positive excess flags '
        'a missed target. Training means use different budget mixtures and are not paired effects.',
        _table(['Fit', 'Twin', 'Grid', 'Price', 'Reserve H', 'Reserve s', 'Excess', 'Training Y'], twin_rows),
        'The restricted twin L0 observes the schedule, raw headways, clock, remaining budget and '
        'frozen prior. L additionally observes current load, eligible queues and their arrival '
        'histories, measured link speed and other bus positions. Live SUMO uses stop and vehicle '
        'subscriptions and physical AVL distances. Both use the same nominal link calibration. '
        'A 60 s offline solver timeout prevents a preempted worker from changing the selected '
        'action. Scoring checks for zero fallback. No real-time latency claim follows.',
        '### Matched 180 s comparisons',
        'The primary fast panel uses the independently selected s_star for each fit. Each demand '
        'averages two blocks × four shocks equally. The pulse moves departures in [6900,7500) '
        'by −600 or +600 seconds. The speed intervention multiplies progress by 0.70 on the '
        'registered trunk during [8400,9300). Jittered demand uses seeds 9201 and 9202. '
        'Background entries resample the unshocked last core hour twice, with seeds 109201 '
        'and 109202. Each trial runs all 389 core and 144 common tail trips. From 18,000 s '
        'every arm executes h_H with its remaining trip account. Each requested second or '
        'fraction consumes one tick. Mandatory exchange and road delays do not spend this budget.',
        'Y is (2W + V) per fixed entrant through 28,800 s. Interior covers core entries in '
        '[3600,10800). Background covers entries in [18000,25200). U counts unfinished journeys '
        'and R measures physical completion. Decimals in counts, peak and fleet columns are cell '
        'means. The JSON retains exact counts, accrued seconds, completion at 24,000 s and final '
        'completion. ΔY subtracts the corresponding original arm. Negative changes favor the refit. '
        'Clips count commands altered by the actuator across all cells.',
        _comparison(data, detail=True),
        '#### No-shock comparisons by block',
        'All entries use the 180 s account. Each pair evaluates the original clipped plan '
        'and the refitted plan on the same passengers. The A1 rows also separate the '
        'effect of the timetable from the effect of changing the floor.',
        _by_block(data),
        '### Fleet use and terminal connections',
        'Hours and peak use all actual trip intervals [launch, retirement). K is the original '
        'minimum path cover with 300 s recovery and zero deadhead on the same line or its reverse. '
        'K route uses the same matching restrictions plus the ceiling of the fastest bus-permitted '
        'empty move, including internal links. SUMO uses the final route edge end and next first '
        'edge start. The fast simulation uses the downstream ends of the terminal stop berths. '
        'K route requires readiness by the published successor launch, without credit for '
        'late road insertion. Free-flow paths omit congestion, signal delays and driver rules. '
        'Both calculations use observed retirement times. The original timetable does not '
        'identify a binding vehicle roster.',
        'The table counts increases across all 24 paired s_star cells per arm. A0 uses the same '
        'schedule and budget. Original uses the corresponding pre-refit policy. Misses test one '
        'deterministic reference matching with its successor IDs fixed, allowing the candidate’s '
        'published launch slots. An increased K route requires more vehicles under this model. '
        'A missed connection alone may be repairable by changing blocks.',
        _neutrality(data),
        '### Budget sensitivity',
        'Freeze the cap-180 fit, vary only the budget available to decisions and search, and '
        'repeat both blocks at all three demands without shocks. The unlimited case retains the '
        '60 s per-decision bound. Each row averages six cells. Increases compare against A0 '
        'at the same budget. The 180 s row here is the no-shock subset.',
        _frontier(data, full=True), _budget_finding(data),
        '### Live SUMO 1.25.0 at b9101, demand 1.25×',
        'Both schedules use the exact same people, no shock and the same service and handover '
        'clocks. The 180 s limit includes all tail decisions. Any failed trial remains in the '
        'grid with an undefined point score. The s_0 twins also serve as the native continued '
        'bridge cells. The other bridge arms have uncapped accounts.',
        _live(data), _sentinel_finding(data),
        '#### Matched native and fast simulation',
        'The two engines share scheduled launches, policy parameters and entrant tapes. '
        'The table reports native minus fast differences. Different traffic and passenger '
        'dynamics can change feedback, holds, and realized trip intervals.',
        _parity(data),
        'The [interval archive](cap_trip_intervals.json.gz) maps each trip digest to the '
        'actual departure and retirement times by ID. The JSON includes all terminal paths, '
        'absolute scores and matched differences for both blocks, plus all candidate scores. '
        'Two blocks provide descriptive checks only. Changsha RL remains deferred.',
    ]
    return '\n\n'.join(out)


def _fingerprints(results, preflight):
    rows = []
    for name, item in results.items():
        expected, actual = item['expected'], item
        for label, state in ([(name, actual), ('SUMO_ruiguang/ only', item['scoped'])]
                             if 'scoped' in item else [(name, actual)]):
            before = preflight[name] if label == name else preflight[name]['scoped']
            digest = state['unstaged_diff_sha256']
            matched = item['matches_pre_phase3' if label == name else 'scoped_matches_pre_phase3']
            rows.append([label, state['unstaged_diff_bytes'], f"`{expected['unstaged_diff_sha256']}`",
                         f'`{digest}`', 'yes' if matched else '**no**',
                         'yes' if state == before else 'no'])
    return _table(['Git diff scope', 'Bytes', 'Manifest SHA-256', 'Observed SHA-256',
                   'Manifest equal', 'Stable this run'], rows)


def _overlap(data):
    audited = data['tdag059']['reproduction']
    w = [audited[k]['WSRL']['return']['mean'] for k in ('main_methods_best', 'ten_seed_selected')]
    published = data['tdag059']['published']
    corridor = data['tdag005']['published']['abstract_approximate_episode_returns']
    return _table(['Study and controllers', 'Published or archived endpoint',
                   'Independent check', 'Use in Panel 2'], [
        ['[tdag059](https://doi.org/10.1093/tse/tdag059) · BC, CQL, RE-SAC, online SAC, WSRL, RLPD',
         f"WSRL return {published['selected_final_returns']['WSRL'][0]:,}, "
         f"completed-leg time {published['WSRL_selected_completed_leg_s']:,} s",
         f"{audited['rows']:,} archived rows, {data['count_identical_inputs']} shared files. "
         f"WSRL {w[0]:,.1f} by shard labels, {w[1]:,.1f} with complete ten-seed grouping",
         'Borrowed completed-leg clock and metric only. The policy vocabulary ends at 389 buses.'],
        ['[tdag005](https://doi.org/10.1093/tse/tdag005) · categorical SAC',
         f'Approximate shaped returns {corridor[0]:,} and {corridor[1]:,}',
         'Four corridor workbooks, no Changsha route XML. The publication commit is unverified.',
         'Contract comparison only. No numerical reproduction.'],
        ['Frozen H2Oplus v19/v20', 'Accrued 2W + V per departed rider',
         'Archive records and source digests. The observation includes realized OD rates.',
         'Excluded from causal replay because the sensor and horizon change.'],
        ['Route A · A0, A1, A2, F, A6, L0, L', '2W + V per registered entrant',
         'Matched clocks, inputs and controls within each engine',
         'Same trajectory at Steps 0 and 1, new door and continuation runs for Steps 2 and 3.'],
    ])


def _bridge_findings(study):
    native = study['engines']['native']
    rows = []
    for entry in native['rows']:
        for mode in bridge.MODES:
            run = entry[mode]
            if run['status'] == 'ok':
                continue
            bound = run['envelope']
            rows.append([f"{entry['demand']:.2f}", entry['arm'], mode, run['failure'],
                         bound['N'], j385._interval(bound['Y']), j385._interval(bound['R'], True)])
    a0 = next(row for row in native['rows']
              if row['demand'] == 1.25 and row['arm'] == cap.screen.A0)
    legacy = a0[bridge.LEGACY]
    path = a0['path']
    parts = path['metric_components']
    display = path['display']
    return '\n\n'.join([
        '### Native failures and interpretation',
        _table(['Demand', 'Arm', 'Service window', 'Guard observation', 'Entrants',
                'Core Y bounds', 'Completion bounds'], rows),
        'The nominal A1 rows retain the pre-teleport ledgers from the forensic runs. '
        'The two F failures at 0.75× use the uncapped Batch 002 floor and fall outside '
        'the original 24 sentinels. Their guard messages identify a bus and an '
        'observation tick but do not identify a junction. Without a pre-failure passenger '
        'snapshot, the conservative range is zero to twice the full horizon per entrant '
        'and zero to full completion. A failed horizon contributes no point score. '
        'Even when two failures share a prefix, their missing continuation difference '
        'cannot be assumed to be zero.',
        f"At 1.25×, A0’s active-rider sampler closed {legacy['legacy_legs']['n_completed_legs']:,} "
        f"legs. The subscription ledger closed {legacy['subscription_legs']['n_completed_legs']:,} "
        f"on the same trajectory with {legacy['score']['N']:,} entrants. The metric change "
        f"of {display['delta_metric']} combines four changes in sequence. Using all closed legs "
        f"contributes {parts['completed_leg_clock_and_coverage']:+.2f}, doubling the wait "
        f"weight contributes {parts['wait_weight_at_completed_leg_level']:+.2f}, grouping "
        f"completed journeys adds {parts['to_completed_journeys_on_subscription_ledger']:+.2f}, "
        f"and including unfinished journeys adds {parts['include_unfinished_journeys']:+.2f}. "
        'Components are individually rounded. Only the last two steps of the main bridge '
        'measure changed operations under a fixed entrant definition.',
    ])


def _by_block(data):
    index = {cap._id(r): r for r in data['fast']}
    rows = []
    for r in data['fast']:
        if (r['fit'], r['cap'], r['schedule'], r['shock']) != ('refit', 180, 's_star', 'none'):
            continue
        if r['arm'] == cap.screen.P:
            continue
        old = index[cap._id(r)[:-2] + ('original', r['arm'])]
        items = [r['block'], f"{r['demand']:.2f}", NAMES[r['arm']]]
        for key in ('Y', 'interior', 'background', 'U_core', 'U_bg', 'hours', 'peak', 'K_route'):
            items.append(f"{old['metrics'][key]:.2f} / {r['metrics'][key]:.2f}")
        base = index[cap._id(r)[:3] + ('s_0', 180, 'refit', r['arm'])]
        items.append(f"{r['metrics']['Y'] - base['metrics']['Y']:+.2f}")
        rows.append(items)
    return _table(['Block', 'Demand', 'Arm', 'Core Y', 'Interior', 'Background', 'U core', 'U bg',
                   'Hours', 'Peak', 'K route', 'Refit ΔY vs s_0'], rows)


def _parity(data):
    rows = []
    for r in data['parity']:
        values = [r['schedule'], NAMES[r['arm']], f"{r['fast']['Y']:.2f}"]
        if r['status'] == 'ok':
            values += [f"{r['live']['Y']:.2f}", *_group(r['live_minus_fast'])]
        else:
            values += ['failed'] + ['—'] * len(METRICS)
        rows.append(values)
    return _table(['Plan', 'Arm', 'Fast Y', 'Native Y', *['Δ' + k for k in METRICS]], rows)


def _roads(summary):
    rows = []
    for block, r in summary['incidents'].items():
        lead, = r['leader_ticks']
        evidence = r['samples']['60']
        ego = evidence['state']
        stop = r['last_stop']
        rows.append([block, r['bus'], r['junction']['type'], f"{stop['stop_id']} / "
                     f"{stop['realized_departure_time']:.0f} / {stop['commanded_hold']:g}",
                     r['prior_hold_ticks'], evidence['t'], f"{ego['pos']:.6f} / {ego['speed']:.2f}",
                     ego['onboard'], f"{lead} / {r['leader_ticks'][lead]}",
                     f"{ego['leader'][1]:.6f}", len(ego['foes']), r['event']['t']])
    return _table(['Block', 'Bus', 'XML junction type', 'Last stop / depart / hold (s)',
                   'Prior hold ticks', '60 s tick', 'm / m per s at 60 s', 'Riders',
                   'Leader / ticks', 'Gap (m)', 'Foes', 'Teleport tick'], rows)


def _road_detail(summary):
    a, b = (summary['incidents'][key] for key in ('9101', '9102'))
    first, second = a['samples']['60']['state'], b['samples']['60']['state']
    event = a['event']
    social = next(e for e in summary['episodes'] if e['arm'] == cap.screen.A0 and e['horizon'] == 24000)
    light = a['next_link_states']['G']
    lead, = a['leader_ticks']
    merge_lead, = b['leader_ticks']
    at_threshold = b['series'][59]
    xml = summary['geometry']
    pieces = [xml['junction'], xml['tls'], a['connection'], xml['merge']['junction'],
              *xml['merge']['connections'][:3]]
    return '\n\n'.join([
        '### Why the two buses stopped',
        _roads(summary),
        f"**b9101.** {a['bus']} faced a straight movement on link {first['tls'][0][1]}. "
        f"SUMO reported {light} protected-green ticks in its last 300 s of waiting. "
        f"Social vehicle {lead} occupied `{first['links'][0][4]}` in front of it for "
        f"{a['leader_ticks'][lead]} ticks. That car teleported due to a jam at {event['t']-1} s. "
        f"The bus still faced red at {event['t']} s. Its teleport ended on `{event['after']}` "
        'in the same tick. The ledger ends before the teleport, so no credit is given for later service.',
        f"**b9102.** {b['bus']} had a minor straight movement at the upstream merge. Its next "
        f"signal was {second['tls'][0][2]:.3f} m away at the 60 s threshold. Social vehicle "
        f"{merge_lead} occupied the priority movement for {b['leader_ticks'][merge_lead]} "
        f"observations. The receiving lane `{second['links'][0][0]}` had {at_threshold[-1]} of "
        f"{at_threshold[-2]} vehicles below 0.1 m/s at the threshold. The queue later eased. "
        'A reported open link alone does not ensure room to enter. The bus remained behind the '
        'same car when SUMO began teleporting it. The guard stopped observation before re-entry.',
        f"The b9101 finite zero-hold replay also recorded {len(social['teleports'])} local "
        'social-vehicle teleports. Both failed buses had left their stops. Neither was in a '
        'service visit during its 300 s road wait. The fault mechanism is consistent with an '
        'occupied intersection and queue spillback. Earlier holds could change arrival times '
        'and local traffic, so these observations cannot isolate a particular earlier action '
        'or establish a permanent network defect. No map edit was evaluated.',
        'For each block, SHA-256 over the complete uncompressed trace agreed across the two '
        'horizons. The joint JSON retains the 300 one-second observations per failure prefix, '
        'routes, five witness frames per bus, and the full local XML. The raw archives include '
        'every observed wait from 59 s and every local teleport. SUMO measures the reported '
        'leader gap relative to the minimum clearance. A foe is a potential conflict.',
        '#### Inherited XML for the affected movements',
        f"Network SHA-256 `{xml['net_sha256']}`. The JSON preserves original line endings.",
        '```xml\n' + '\n'.join(s.replace('\r\n', '\n') for s in pieces) + '\n```',
    ])


def _load(filename):
    return json.loads((OUT / filename).read_bytes())


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _check_cap_panel(study):
    """Recompute cohort costs, trip concurrency and the printed aggregates."""
    with gzip.open(OUT / study['intervals']['file']) as source:
        intervals = json.load(source)
    if (len(intervals) != study['intervals']['unique']
            or any(cap._digest(rows) != digest for digest, rows in intervals.items())):
        raise ValueError('invalid interval inventory')
    for row in study['fast'] + study['live']:
        if row['status'] != 'ok':
            continue
        groups = row['cohorts']
        for group in (groups['core'], groups['background'], groups['entry_bands']['3600-10800']):
            total = 2 * group['accrued_wait_seconds'] + group['accrued_in_vehicle_seconds']
            if (not isclose(group['Y'], total / group['N'], rel_tol=1e-12)
                    or group['R_phys_final'] != group['completed_count'] / group['N']):
                raise ValueError('inconsistent cohort ledger')
        trips = intervals[row['trip_times_sha256']]
        hours = sum(end - start for start, end in trips.values()) / 3600
        events = sorted((time, change) for start, end in trips.values()
                        for time, change in ((start, 1), (end, -1)))
        peak = max(accumulate(change for _, change in events))
        if (len(trips) != 533 or not isclose(hours, row['metrics']['hours'], rel_tol=1e-12)
                or peak != row['metrics']['peak'] or cap.metrics(row) != row['metrics']
                or row['metrics']['K_route'] != len(trips) - row['turnaround']['matched_turns']):
            raise ValueError('inconsistent trip, fleet or passenger metrics')
    for entry in study['comparisons'] + study['frontier']:
        subset = [r for r in study['fast'] if r['schedule'] == 's_star'
                  and r['arm'] == entry['arm'] and r['fit'] == entry.get('fit', 'refit')
                  and r['cap'] == entry.get('cap', 180)
                  and ('cap' not in entry or r['shock'] == 'none')
                  and entry.get('demand', 'all') in ('all', r['demand'])]
        if any(entry[k] != v for k, v in cap._summarize(subset).items()):
            raise ValueError('invalid cap comparison or budget frontier')


def _check_siblings(history, preflight, fingerprints=None):
    """Keep full snapshots stable within each run and compare read-only inputs across runs."""
    if history['pre_phase3_reference_sha256'] != _digest(lineage.reference_path()):
        raise ValueError('sibling manifest changed')
    if history['before'] != history['after']:
        raise ValueError('sibling fingerprints changed during the historical lineage audit')
    if fingerprints is not None and preflight != fingerprints:
        raise ValueError('sibling fingerprints changed since preflight')
    for name in lineage.SIBLINGS:
        original, current = history['before'][name], preflight[name]
        if name == 'SUMO_ruiguang_parent':
            for field in ('scoped', 'sumo_files'):
                if original[field] != current[field]:
                    raise ValueError(f'preflight differs from lineage inventory for {name}.{field}')
        elif original != current:
            raise ValueError(f'preflight differs from lineage inventory for {name}')


def _cross_check(data):
    """The shared native twins must match the cap sentinel down to the actions."""
    for name, group in data['bridge']['engines'].items():
        if len(group['rows']) != len(bridge.ARMS)*3:
            raise ValueError('incomplete bridge')
        for row in group['rows']:
            arm = row['arm']
            if row['demand'] != 1.25 or arm not in bridge.TWINS or name != 'native':
                continue
            trial = next(r for r in data['cap']['live']
                         if r['schedule'] == 's_0' and r['arm'] == arm.split('_cap')[0])
            entry = row[bridge.TAIL]
            if (entry['status'] != trial['status'] or
                    entry.get('actions_sha256') != trial.get('actions_sha256') or
                    entry.get('score') != trial.get('score')):
                raise ValueError('native bridge and refit disagree')
    _check_siblings(data['lineage'], data['preflight'], data['fingerprints'])
    if set(data['bridge']['engines']) != {'calibrated', 'native'}:
        raise ValueError('bridge engine missing')
    evidence.verify_paths(data['bridge'])
    intervals = data['cap']['intervals']
    if _digest(OUT / intervals['file']) != intervals['sha256']:
        raise ValueError('trip intervals changed')
    _check_cap_panel(data['cap'])
    for fit, directory in [('refit', cap.FIT_DIR), ('original', cap.screen.ART)]:
        for name, digest in data['cap']['training'][fit]['files'].items():
            if _digest(directory / name) != digest:
                raise ValueError(f'changed {fit} policy artifact {name}')
    if data['j385']['geometry'] != j385.geometry():
        raise ValueError('network geometry changed')
    if any(r['n'] != (24 if r['demand'] == 'all' else 8) for r in data['cap']['comparisons']):
        raise ValueError('incomplete fast comparison')
    if len(data['cap']['parity']) != 8 or any(r['n'] != 6 for r in data['cap']['frontier']):
        raise ValueError('incomplete sentinel or frontier')
    for row in data['j385']['episodes']:
        if row.get('replay_delta_Y', 0) or row.get('replay_delta_R', 0):
            raise ValueError('replayed passenger ledger differs from Batch 002')
    for name, original in [('lineage', lineage.markdown(data['lineage'])),
                           ('bridge', bridge.markdown(data['bridge'])),
                           ('j385_summary', j385._markdown(data['j385']))]:
        if original.strip() != (OUT / f'{name}.md').read_text().strip():
            raise ValueError(f'inconsistent report section {name}')
    verification = data['verification']
    for index, record in enumerate(verification['passes'], 1):
        if record != verify_route_a.suite_record(index, CACHE / f'pass{index}.log', verification['no_sumo']):
            raise ValueError('test evidence changed')


def _findings(data):
    study = data['cap']
    panel = {r['arm']: r for r in study['comparisons'] if r['fit'] == 'refit' and r['demand'] == 'all'}
    changes = [panel[k]['vs_original']['delta']['Y'] for k in (cap.screen.F, *cap.TWINS)]
    fleet = [panel[k]['vs_A0'] for k in (cap.screen.F, *cap.TWINS)]
    native = data['bridge']['engines']['native']
    failed, planned = (data['j385'][k] for k in ('failed', 'planned'))
    bounds = data['j385']['inherited_A1_equal_cell_bounds']
    refit = study['training']['refit']
    original = study['training']['original']
    changed = [f['schedules']['s_star']['voting_cells'] for f in (original, refit)]
    counts = native['additivity']
    costs = ', '.join(f'{label} {change:+.3f}' for label, change in zip(('F', 'L0', 'L'), changes))
    increases = ', '.join(f"{name} {item['increases']['K_route']}" for name, item in zip(('F', 'L0', 'L'), fleet))
    times = sum(item['missed_turns'] for item in fleet)
    return [
        f"**Two different road blockages account for {failed}/{planned} inherited failures.** "
        "The b9101 bus queued behind a car inside signalized J385. The b9102 bus yielded at "
        "an upstream priority merge with a backed-up receiving lane. Both had zero hold at their "
        "preceding stops. The earlier holding history may have affected exposure. "
        f"A1’s eight-cell core Y is bounded by {j385._interval(bounds['core_Y_bounds'])} s per entrant.",
        "**The refit kept the timetable offsets and MPC settings.** The selected timetable’s "
        f"voted floor changed from {changed[0]:,} to {changed[1]:,} cells. Across 24 paired fast "
        f"cells, refit minus original mean core Y in seconds per entrant was {costs}. "
        f"Relative to A0 on the same schedule, the number of cells requiring more vehicles "
        f"was {increases} out of 24 each. The three arms missed {times:,} connections in the frozen "
        "A0 assignments. " + ("The cap alone does not establish fleet neutrality." if
                              times or any(item['increases']['K_route'] for item in fleet) else
                              "This checks the modelled connections only."),
        "**The metric change alone cannot measure a rider benefit.** "
        f"Native SUMO supplies {counts['exact_paths']} exact decompositions out of "
        f"{len(native['rows'])} controller–demand pairs. Failed simulations leave "
        f"{counts['undefined_paths']} paths undefined. The legacy statistic weights sampled "
        "completed legs. Route A counts all entrants and doubles the weight of waiting. "
        "The categorical SAC study uses a separate corridor.",
    ]


CACHE = OUT.parent / '.cache'


def _tests(data):
    verification = data['verification']
    groups = verification['passes']
    counts = [r['passed'] for r in groups]
    excluded = groups[1]['deselected']
    result = 'PASS (selected tests)' if excluded else 'PASS'
    return _table(['Verification', 'Passed', 'Failed', 'Deselected', 'Result'], [
        ['Control screen and Track 3, default TraCI', counts[0], groups[0]['failed'], 0, 'PASS'],
        ['Route A, LIBSUMO_AS_TRACI=1', counts[1], groups[1]['failed'], excluded, result],
        ['Total', sum(counts), 0, excluded, result],
        ['git diff --check', '—', '—', '—', 'PASS' if verification['diff_check'] else 'FAIL'],
    ])


def _verification(data):
    no_sumo = data['verification']['no_sumo']
    test_scope = ('This run excluded the Route A tests that start native SUMO. '
                  'Omit `ROUTE_A_NO_SUMO=1` to include them.' if no_sumo else
                  'The full Route A suite includes tests that start native SUMO.')
    return '\n\n'.join([
        'To rebuild from the saved Track 3 diagnostics, run these commands from the worktree '
        'root. The historical lineage snapshots must agree with each other. Both current '
        'snapshots must also agree, including the H2Oplus gitlink. The two standalone '
        'repositories, scoped SUMO diff and file inventory must match across runs.',
        '```bash\n'
        'export PATH=/home/erzhu419/anaconda3/envs/LSTM-RL/bin:$PATH\n'
        'export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 GIT_OPTIONAL_LOCKS=0\n'
        'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1\n'
        'export CC=/usr/bin/gcc LDSHARED="/usr/bin/gcc -shared" CFLAGS="-O3 -ffp-contract=off"\n'
        'module=bus_h2o.phase3_changsha_bridge\n'
        'cache="$PWD/bus_h2o/phase3_changsha_bridge/.cache"\n'
        'python -m "$module.report" --preflight\n'
        f'{"ROUTE_A_NO_SUMO=1 " if no_sumo else ""}python -m "$module.verify_route_a"\n'
        'python -m "$module.report"\n'
        'git diff --check\n```',
        'The wrapper runs the control screen and Track 3 tests in the checkout. It runs the '
        'Route A tests with `LIBSUMO_AS_TRACI=1` in a temporary copy of the package under '
        '`.cache/`. Only input assets are linked. Pytest temporary files and the generated '
        'sidecar stay in the private cache. The joint JSON records both commands and log digests. '
        + test_scope,
        'To regenerate the study diagnostics, insert the following commands after preflight. '
        'They run sequentially with at most six single-threaded workers. Use `--refit` only '
        'to regenerate the training artifacts. Interrupted simulations resume from validated '
        'per-episode checkpoints in the private cache.',
        '```bash\n'
        'LIBSUMO_AS_TRACI=1 python -m "$module.j385_forensics" --workers 6\n'
        'LIBSUMO_AS_TRACI=1 python -m "$module.changsha_cap180_refit" --workers 6 --compile-dir "$cache/fused"\n'
        'LIBSUMO_AS_TRACI=1 python -m "$module.tdag059_overlap_bridge" --workers 6 --reuse-archives '
        '--cap-cache-dir "$cache/cap180" --compile-dir "$cache/fused"\n```',
        'The joint JSON contains the raw endpoints, contrasts, input and code digests, test '
        'summaries and evidence from the two road failures. Markdown is rendered again after '
        'reading the serialized JSON and checked byte for byte. Complete compressed trajectory '
        'logs remain local and can be regenerated using the commands above.',
    ])


def _sibling_result(data):
    parent = data['fingerprints']['SUMO_ruiguang_parent']
    explanation = 'The unscoped parent also matches. '
    if data['strict_manifest_error']:
        target = lineage.gitlink_target(parent['gitlink_diff'])
        if not target:
            raise ValueError('invalid H2Oplus gitlink diff')
        explanation = (
            'The unscoped `git diff --binary` resolves to the parent repository. Its only '
            f'difference from the manifest is the H2Oplus gitlink from {lineage.FROZEN_MASTER[:8]} '
            f'to {target[:8]}. The {parent["unstaged_diff_bytes"]}-byte diff was identical '
            'at preflight and postflight. ')
        if parent['gitlink_diff'].endswith('-dirty\n'):
            explanation += 'Git marked the H2Oplus working tree as `-dirty` at both checks. '
    return (explanation + 'The two standalone repositories and the diff restricted to '
            '`SUMO_ruiguang/` match the manifest. All staged diffs are empty. '
            'No reset or index update was performed. '
            f"The independent SUMO inventory covers {parent['sumo_files']['file_count']} files, "
            f"including untracked assets. Its SHA-256 remained `{parent['sumo_files']['tree_sha256']}` "
            'from the first inventory through the final check. The original manifest has no '
            'untracked-file inventory.')


def render(data):
    cap_data, forensic = data['cap'], data['j385']
    aggregate = forensic['inherited_A1_equal_cell_bounds']
    summary = data['summary']
    return '\n\n'.join([
        '# Changsha holding limits, trajectory failures and accounting bridge',
        *summary,
        'This audit uses native SUMO and libsumo 1.25.0 alongside the calibrated Route A simulator. '
        'Controller comparisons are paired within each engine. The only cross-engine differences '
        'shown are fidelity checks. Changsha RL remains deferred.',
        j385._markdown(forensic).strip(), _road_detail(forensic), _cap_markdown(cap_data),
        lineage.markdown(data['lineage']).strip(), bridge.markdown(data['bridge']).strip(),
        _bridge_findings(data['bridge']),
        '## Reproduction and verification', _verification(data),
        '## Executive tables',
        '### 1. Road failures and conservative bounds',
        summary[0], _roads(forensic),
        'Equal weighting across all eight inherited A1 cells gives completion '
        f"{j385._interval(aggregate['core_R_bounds'], True)}. The four other A1 cells "
        'contribute their observed outcomes to both endpoints.',
        j385.executive(forensic),
        '### 2. Original versus 180 s refit and budget frontier',
        summary[1], _comparison(cap_data), _neutrality(cap_data),
        _frontier(cap_data, full=False), _sentinel_finding(cap_data), _live(cap_data), _parity(cap_data),
        '### 3. Overlap and one-change bridge',
        summary[2], _overlap(data['lineage']),
        _table(['Native demand', 'Arm', 'Step 0', 'Δmetric', 'Step 1', 'Δservice',
                'Step 2', 'Δcontinuation', 'Step 3'],
               [[f"{row['demand']:.2f}", row['arm'], *bridge._steps(row['path']).split(' | ')]
                for row in data['bridge']['engines']['native']['rows']]),
        bridge.executive(data['bridge']),
        '### 4. Sibling and test verification',
        _sibling_result(data), _fingerprints(data['fingerprints'], data['preflight']),
        'The isolated pytest processes reported ' + ' and '.join(
            f"`{item['summary']}`" for item in data['verification']['passes']) + '.',
        _tests(data),
    ]) + '\n'


def main():
    if sys.argv[1:] == ['--preflight']:
        CACHE.mkdir(exist_ok=True)
        before = lineage.verify_siblings(strict=False)
        _check_siblings(_load('lineage.json'), before)
        (CACHE / 'preflight.json').write_text(json.dumps(before))
        return
    strict_error = None
    try:
        lineage.verify_siblings()
    except AssertionError as exc:
        strict_error = str(exc)
    verification = json.loads((CACHE / 'tests.json').read_bytes())
    if len(verification['passes']) != 2 or not verification['diff_check']:
        raise ValueError('incomplete test suites')
    data = dict(j385=_load('j385_summary.json'), cap=_load('cap_results.json'),
                lineage=_load('lineage.json'), bridge=_load('bridge.json'), verification=verification,
                preflight=json.loads((CACHE / 'preflight.json').read_bytes()),
                strict_manifest_error=strict_error, fingerprints=lineage.verify_siblings(strict=False),
                runtime=dict(python=sys.version, executable=sys.executable, max_workers=6,
                             versions={k: version(k) for k in ('eclipse-sumo', 'libsumo', 'sumolib',
                                                               'traci', 'numpy', 'Cython', 'pytest')}))
    data['code_sha256'] = {p.name: _digest(p) for p in sorted(OUT.parent.glob('*.py'))}
    data['code_sha256']['run_changsha_screen.py'] = _digest(Path(cap.screen.__file__))
    data['j385']['incidents'] = evidence.trajectory_evidence(data['j385'])
    data['cap']['parity'] = evidence.parity(data['cap'])
    data['summary'] = _findings(data)
    _cross_check(data)
    text = render(data)
    data['markdown_sha256'] = sha256(text.encode()).hexdigest()
    for suffix, payload in [('.json', json.dumps(data, allow_nan=False, ensure_ascii=False,
                                                separators=(',', ':')) + '\n'), ('.md', text)]:
        path = REPORT.with_suffix(suffix)
        tmp = path.with_suffix(suffix + '.tmp')
        tmp.write_text(payload)
        tmp.replace(path)
    saved = _load(REPORT.name + '.json')
    if (_digest(REPORT.with_suffix('.md')) != saved['markdown_sha256']
            or REPORT.with_suffix('.md').read_text() != render(saved)
            or saved['summary'] != _findings(saved)):
        raise ValueError('Markdown and JSON disagree')
    subprocess.run(['git', 'diff', '--check'], check=True)
    print(*saved['summary'], sep='\n')
    print(_tests(saved))


if __name__ == '__main__':
    main()

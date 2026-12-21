"""Compact, independently checkable evidence from the archived simulation logs."""
from __future__ import annotations

from collections import Counter
from decimal import Decimal
import gzip
from hashlib import sha256
import json
from xml.etree import ElementTree as ET

from . import j385_forensics as forensic
from . import changsha_cap180_refit as cap


def _incident(trace, manifest, event, geometry):
    """Stream the final 300 observed seconds. Keep every focal change and key frames."""
    tick, bus = event['t'], event['id']
    series, samples = [], {}
    digest = sha256()
    routes = manifest['vehicles']
    participants = {bus}
    for line in trace:
        digest.update(line)
        if bus.encode() not in line:
            continue
        frame = json.loads(line)
        t = frame['t']
        if not tick - 300 < t <= tick:
            continue
        vehicles = frame['vehicles']
        ego = vehicles[bus]
        if (ego['wait'] != t - tick + 300 or ego['lane'] != event['before']
                or ego['in_service'] or ego['at_bus_stop'] or ego['stop']):
            raise ValueError('inconsistent SUMO road wait')
        leader = ego['leader'][0] if ego['leader'] else None
        if leader:
            participants.add(leader)
        link = ego['links'][0]
        row = [t, ego['pos'], ego['speed'], ego['wait'], leader,
               ego['leader'][1] if leader else None, link[5], link[2], link[3],
               ego['tls'][0][3], len(ego['foes'])]
        if link[5] == 'm':
            # Only the b9102 extended recorder covers the entire receiving approach.
            lane = [v for v in vehicles.values() if v['lane'] == link[0]]
            row += [len(lane), sum(v['speed'] < .1 for v in lane)]
        else:
            row += [None, None]
        series.append(row)
        if ego['wait'] in (1, 60, 150, 299, 300):
            witnesses = {foe[0] for foe in ego['foes']}
            if leader:
                witnesses.add(leader)
            witnesses.update(k for k, v in vehicles.items() if v['lane'].startswith(':J385_'))
            participants.update(witnesses)
            samples[str(int(ego['wait']))] = dict(
                t=t, signal=frame['signal'], phase=frame['phase'], state=ego,
                nearby={k: {key: vehicles[k][key] for key in ('lane', 'pos', 'speed', 'wait', 'leader')}
                        for k in sorted(witnesses)})
    if (digest.hexdigest() != manifest['trace_sha256']
            or [r[0] for r in series] != list(range(tick - 299, tick + 1))):
        raise ValueError('changed or incomplete 300-second interval')
    prior = [r for r in manifest['visits'] if r['bus_id'] == bus]
    via = samples['60']['state']['links'][0][4]
    local = geometry['merge'] if via.startswith(':cluster_') else geometry
    connection, = [s for s in local['connections'] if ET.fromstring(s).get('via') == via]
    node = ET.fromstring(local['junction'])
    return dict(
        bus=bus, event=event, termination=manifest['end_tick'], connection=connection,
        junction=node.attrib, trace_sha256=digest.hexdigest(),
        last_stop={k: prior[-1][k] for k in ('stop_id', 'arrival_time', 'commanded_hold',
                                            'door_close_time', 'realized_departure_time')},
        prior_hold_ticks=sum(r['quantized_hold'] for r in prior),
        leader_ticks=dict(Counter(r[4] for r in series if r[4])),
        next_link_states=dict(Counter(r[6] for r in series)), open_ticks=sum(r[7] for r in series),
        next_tls_states=dict(Counter(r[9] for r in series)), samples=samples,
        routes={k: routes[k] for k in sorted(participants)},
        columns=['observation_s', 'position_m', 'speed_m_s', 'wait_s', 'leader', 'gap_m',
                 'next_link_state', 'open', 'has_foe', 'next_tls_state', 'foe_count',
                 'receiving_lane_count', 'receiving_lane_below_0.1_m_s'],
        series=series)


def trajectory_evidence(summary):
    """Authenticate all twenty compressed files before interpreting either failure."""
    incidents = {}
    for episode in summary['episodes']:
        for field in ('trace', 'manifest'):
            info = episode[field]
            if forensic.sha256(forensic.OUT / info['file']) != info['sha256']:
                raise ValueError('changed forensic archive')
        if not episode['failure']:
            continue
        event, = [e for e in episode['teleports'] if e['bus']]
        key = str(episode['block'])
        with gzip.open(forensic.OUT / episode['manifest']['file']) as source:
            manifest = json.load(source)
        if key in incidents:
            # The finite and continued runs are independent executions of the same prefix.
            with gzip.open(forensic.OUT / episode['trace']['file']) as source:
                digest = sha256()
                for chunk in iter(lambda: source.read(1 << 20), b''):
                    digest.update(chunk)
            if (digest.hexdigest() != incidents[key]['trace_sha256']
                    or event != incidents[key]['event'] or digest.hexdigest() != manifest['trace_sha256']):
                raise ValueError('failed trajectories diverged across horizons')
        else:
            with gzip.open(forensic.OUT / episode['trace']['file']) as source:
                incidents[key] = _incident(source, manifest, event, summary['geometry'])
            incidents[key]['horizons'] = []
        incidents[key]['horizons'].append(episode['horizon'])
    if set(incidents) != {'9101', '9102'} or any(
            sorted(r['horizons']) != [24000, 28800] for r in incidents.values()):
        raise ValueError('missing failure evidence')
    return incidents


def parity(data):
    """Pair the two simulation engines on the same exogenous inputs and controllers."""
    index = {cap._id(r): r for r in data['fast']}
    rows = []
    for live in data['live']:
        fast = index[cap._id(live)]
        row = dict(arm=live['arm'], schedule=live['schedule'], status=live['status'],
                   fast=fast['metrics'], live=live.get('metrics'))
        if live['status'] == 'ok':
            for k in ('departures_sha256', 'timetable_sha256', 'mpc_config'):
                if live.get(k) != fast.get(k):
                    raise ValueError(f'live/fast mismatch in {k}')
            if live['arm'] != cap.screen.A0 and live['table_sha256'] != fast['table_sha256']:
                raise ValueError('live/fast floor mismatch')
            if any(live['cohorts'][k]['N'] != fast['cohorts'][k]['N'] for k in ('core', 'background')):
                raise ValueError('live/fast cohort mismatch')
            row.update(entries=live['departures_sha256'],
                       live_minus_fast={k: v - fast['metrics'][k] for k, v in live['metrics'].items()})
        rows.append(row)
    return rows


def verify_paths(data):
    """Check absolute values and all available additive decompositions, including rounded rows."""
    names = ('delta_metric', 'delta_service', 'delta_continuation')
    if isinstance(data, list):
        for row in data:
            verify_paths(row)
    elif isinstance(data, dict):
        if 'exact_numerators' in data:
            numerators = data['exact_numerators']
            shown = data['display']
            for i, name in enumerate(names):
                a, b = f'step{i}', f'step{i+1}'
                if data[a] is None or data[b] is None:
                    if data[name] is not None or name in shown:
                        raise ValueError('imputed failed contrast')
                    continue
                if (numerators[b] - numerators[a] != numerators[name]
                        or data[b] - data[a] != data[name]
                        or Decimal(shown[b]) - Decimal(shown[a]) != Decimal(shown[name])):
                    raise ValueError('bridge inconsistency')
            for k, v in numerators.items():
                if v / data['exact_denominator'] != data[k]:
                    raise ValueError('inconsistent bridge numerator')
        for row in data.values():
            verify_paths(row)

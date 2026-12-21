"""Retrospective block feasibility under explicit terminal recovery and deadheads."""
from __future__ import annotations

from functools import lru_cache
import math
from xml.etree import ElementTree

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from bus_h2o.route_a.pilot_1a_runner import resolve_sumo_root

RECOVERY_S = 300


@lru_cache(None)
def deadheads(live):
    """Free-flow bus paths from the end of one route to the next route's start.

    The stock minimum fleet allows same-line or reverse-direction continuations
    with zero deadhead. Retain that line restriction and route the empty moves
    on the actual directed network. Missing paths are infeasible connections.
    """
    import sumolib

    root = resolve_sumo_root()
    net = sumolib.net.readNet(str(root / 'b_network/5g_changsha_bus_network_with_signal_d.net.xml'),
                             withInternal=True)
    routes = ElementTree.parse(root / 'd_bus_rou/2_bus_timetable.rou.xml')
    stops = {s.get('id'): (s.get('lane').rsplit('_', 1)[0], float(s.get('endPos')))
             for s in ElementTree.parse(root / 'b_network/3_bus_station.add.xml').iter('busStop')}
    ends = {}
    for vehicle in routes.iter('vehicle'):
        line = vehicle.get('id').rsplit('_', 1)[0]
        edges = vehicle.find('route').get('edges').split()
        if live:
            pair = (edges[0], 0.), (edges[-1], net.getEdge(edges[-1]).getLength())
        else:
            calls = vehicle.findall('stop')
            pair = stops[calls[0].get('busStop')], stops[calls[-1].get('busStop')]
        if ends.setdefault(line, pair) != pair:
            raise ValueError('inconsistent route endpoints')
    links = {}
    for line, (_, last) in sorted(ends.items()):
        for successor, (first, _) in sorted(ends.items()):
            if line[:-1] != successor[:-1]:
                continue
            source, target = net.getEdge(last[0]), net.getEdge(first[0])
            # SUMO 1.25's partial-destination adjustment uses the source
            # speed. Request the whole last edge and deduct its own remainder.
            if source == target and last[1] > first[1]:
                raise ValueError('unexpected same-edge reverse turn')
            path, cost = net.getFastestPath(source, target, vClass='bus', fromPos=last[1])
            if path:
                cost -= (target.getLength() - first[1]) / target.getSpeed()
                if cost < -1e-6:
                    raise ValueError('invalid terminal travel time')
            links[line, successor] = dict(
                last=last, first=first, seconds=max(0, math.ceil(cost - 1e-9)) if path else None,
                path=[edge.getID() for edge in path] if path else [])
    return links


def matching(starts, ends, deadhead, recovery=RECOVERY_S):
    """Return a maximum chain cover and each realized connection's spare seconds."""
    if set(starts) != set(ends) or any(t >= ends[i] for i, t in starts.items()):
        raise ValueError('positive completed trip intervals required')
    order = sorted(starts, key=lambda k: (starts[k], k))
    line = {k: k.rsplit('_', 1)[0] for k in order}
    slack = {}
    for i, trip in enumerate(order):
        for j in range(i+1, len(order)):
            nxt = order[j]
            cost = deadhead.get((line[trip], line[nxt]))
            if cost is None:
                continue
            extra = starts[nxt] - ends[trip] - recovery - cost
            if extra >= 0:
                slack[i, j] = extra
    if not slack:
        return {}
    graph = csr_matrix(([1] * len(slack), tuple(zip(*slack))), shape=(len(order), len(order)))
    successors = maximum_bipartite_matching(graph, perm_type='column')
    return {(order[i], order[j]): slack[i, j] for i, j in enumerate(successors) if j >= 0}


def audit_turns(row, published, live):
    starts, ends = row['departed_trip_times'], row['completed_trip_times']
    times = {k: item['seconds'] for k, item in deadheads(live).items()}
    if starts.keys() != published.keys() or any(t < published[k] for k, t in starts.items()):
        raise ValueError('missing or early trip insertion')
    links = matching(published, ends, times)
    row['_turns'] = links
    row['_slots'] = published
    fleet = row['fleet_blocks']
    if len(starts) != 533 or len(starts) - len(links) < fleet['min_fleet_lower_bound']:
        raise ValueError('invalid fleet accounting')
    return dict(late_insertion_count=sum(starts[k] > t for k, t in published.items()),
                max_insertion_delay_s=max(starts[k] - t for k, t in published.items()),
                K_route=len(starts) - len(links), matched_turns=len(links),
                tight_turns_under_60s=sum(v < 60 for v in links.values()),
                min_turn_slack_s=min(links.values(), default=None),
                recovery_s=RECOVERY_S)


def frozen_turns(reference, candidate):
    """Replay one deterministic baseline matching without opportunistic reblocking."""
    starts, ends = reference['_slots'], reference['completed_trip_times']
    links = reference['_turns']
    slack = {f'{a}->{b}': spare + candidate['_slots'][b] - starts[b]
             + ends[a] - candidate['completed_trip_times'][a] for (a, b), spare in links.items()}
    return dict(connections=len(links), missed=sum(s < 0 for s in slack.values()),
                min_slack_s=min(slack.values(), default=None),
                worst=min(slack, key=slack.get) if slack else None)

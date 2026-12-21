"""Compile the Network B manifest to a standalone SUMO 1.25 scenario."""

from __future__ import annotations

from itertools import accumulate
from math import sqrt
from pathlib import Path
import shutil
import subprocess
from xml.etree import ElementTree as ET

from .manifest import LINES, NetworkBManifest


def _netconvert() -> str:
    try:
        import sumo
        binary = Path(sumo.SUMO_HOME) / "bin" / "netconvert"
    except ImportError:
        binary = None
    executable = str(binary) if binary and binary.is_file() else shutil.which("netconvert")
    if not executable:
        raise FileNotFoundError("Network B requires netconvert 1.25.0")
    version = subprocess.check_output([executable, "--version"], text=True).splitlines()[0]
    if version.split()[-2:] != ["netconvert", "1.25.0"]:
        raise RuntimeError(f"Network B requires netconvert 1.25.0, found {version}")
    return executable


def _write(path, root):
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def _speed(distance, seconds):
    """Invert t = d/v + v/a for equal acceleration and braking from rest.

    SUMO reports the departure step after the first acceleration increment.
    Center the target interval in its one-second time bin.
    """
    t = seconds + 0.5
    return 2 * distance / (t + sqrt(t * t - 4 * distance / 2.5))


def _add_signal(lights, node, cycle, offset):
    light = ET.SubElement(lights, "tlLogic", id=node, type="static", programID="0", offset=str(offset))
    red = cycle / 3
    yellow = min(3, red)
    for state, duration in (("G", cycle - red - yellow), ("y", yellow), ("r", red)):
        ET.SubElement(light, "phase", state=state, duration=str(duration))


def _network(manifest, routes, directory):
    cfg = manifest.config
    nodes = ET.Element("nodes")
    edges = ET.Element("edges")
    connections = ET.Element("connections")
    lights = ET.Element("tlLogics")
    stops = ET.Element("additional")
    spacing = cfg.stop_spacing_m
    speed = _speed(spacing, cfg.approach_time_s)
    merge = cfg.n_approach_stops
    split = merge + cfg.n_trunk_stops
    n = split + cfg.n_exit_stops
    # A 3 m runout after the first stop brings buses under the approach
    # speed limit on their first acceleration step. All others have 10 m,
    # so link 1 compensates for the difference in inter-stop distance.
    lengths = [63, spacing + 7] + [spacing] * (n - 2)
    limits = [15] + [speed] * (merge - 1) + [10] * (n - merge)
    x_positions = list(accumulate(lengths, initial=-sum(lengths[:merge])))
    # A berth occupies one 12 m bus and its 2.5 m standstill gap.
    # Parking bays on one shared lane would still compete at the merge and
    # during reinsertion. Split four berths across parallel through lanes
    # when no rider can transfer between the two services at the platform.
    separate = cfg.independent_lanes
    platform_length = 14.5 * cfg.berths_per_lane + 0.5
    # Prevent SUMO's default platform capacity spilling waiting people onto
    # the edge where the controller cannot observe their IDs under overload.
    platform_capacity = str(max(1, len(manifest.passengers)))

    # Separate carriageways exclude conflicts between opposing services. Only
    # the coupled topology shares nodes and edges in [merge, split].
    seen_nodes, seen_edges, seen_turns = set(), set(), set()
    for line, route in routes.items():
        branch, direction = line.split("_")
        sign = 1 if direction == "EB" else -1
        offset = (1 if branch == "A" else -1) * spacing / 4
        junctions = []
        for i, x in enumerate(x_positions):
            common = not separate and merge <= i <= split
            node = f"{direction if common else line}_j{i}"
            junctions.append(node)
            if node in seen_nodes:
                continue
            seen_nodes.add(node)
            if direction == "WB":
                x = cfg.n_trunk_stops * spacing - x
            y = -sign * 6 + (0 if common else offset)
            signal = cfg.signals and merge < i < split
            ET.SubElement(nodes, "node", id=node, x=str(x), y=str(y),
                          type="traffic_light" if signal else "priority")
            if signal:
                _add_signal(lights, node, cfg.signal_cycle_s, cfg.signal_offset(i) if hasattr(cfg, "signal_offset") else 0)

        for i, stop in enumerate(route):
            if stop in seen_edges:
                continue
            seen_edges.add(stop)
            ET.SubElement(edges, "edge", id=stop, length=str(lengths[i]),
                          speed=str(limits[i]), **{"from": junctions[i], "to": junctions[i + 1]})
            end = lengths[i] - (3 if i == 0 else 10)
            ET.SubElement(stops, "busStop", id=stop, lane=f"{stop}_0",
                          personCapacity=platform_capacity,
                          startPos=str(end - platform_length), endPos=str(end))

        for source, target in zip(route, route[1:]):
            if (source, target) not in seen_turns:
                seen_turns.add((source, target))
                ET.SubElement(connections, "connection", fromLane="0", toLane="0",
                              **{"from": source, "to": target})

    _write(directory / "corridor.nod.xml", nodes)
    _write(directory / "corridor.edg.xml", edges)
    _write(directory / "corridor.con.xml", connections)
    _write(directory / "corridor.tll.xml", lights)
    _write(directory / "busStops.add.xml", stops)
    subprocess.run([
        _netconvert(), "--node-files", "corridor.nod.xml", "--edge-files", "corridor.edg.xml",
        "--connection-files", "corridor.con.xml", "--tllogic-files", "corridor.tll.xml",
        "--no-internal-links", "--no-turnarounds", "--precision", "6",
        "--output-file", "corridor.net.xml",
    ], cwd=directory, check=True, stdout=subprocess.DEVNULL)


def _demand(manifest, routes, directory):
    cfg = manifest.config
    buses = ET.Element("routes")
    ET.SubElement(buses, "vType", id="bus", vClass="bus", length="12", minGap="2.5",
                  maxSpeed="20", accel="2.5", decel="2.5", sigma="0", speedDev="0",
                  boardingDuration="2.5", personCapacity=str(cfg.bus_capacity))
    for line, stops in routes.items():
        ET.SubElement(buses, "route", id=line, edges=" ".join(stops))
    parking = getattr(cfg, "parking", cfg.generous_berth and not cfg.independent_lanes)
    base = _speed(cfg.stop_spacing_m, cfg.approach_time_s)
    for trip in sorted(manifest.trips, key=lambda t: t.depart_time):
        # The runner restores speedFactor=1 at the pre-merge platform, so
        # the signed shock affects only the two intervening approach links.
        duration = cfg.approach_time_s + getattr(trip, "delay_link1_s", trip.delay_s / 2)
        factor = _speed(cfg.stop_spacing_m, duration) / base
        bus = ET.SubElement(buses, "vehicle", id=trip.bus_id, type="bus", line=trip.line,
                            route=trip.line, depart=str(trip.depart_time), departPos="42.1",
                            speedFactor=str(factor))
        for stop in routes[trip.line]:
            ET.SubElement(bus, "stop", busStop=stop, duration="3600.0",
                          parking="true" if parking else "false")
    _write(directory / "bus_routes.rou.xml", buses)

    passengers = ET.Element("routes")
    for p in sorted(manifest.passengers, key=lambda p: p.depart_time):
        person = ET.SubElement(passengers, "person", id=p.pid, depart=str(p.depart_time))
        # This zero-length activity puts the ID on the actual platform at
        # entry. A ride from an edge alone is invisible to busstop.getPersonIDs.
        if cfg.independent_lanes and len(p.eligible_lines) != 1:
            raise ValueError("Independent lanes require captive passengers")
        line = p.eligible_lines[0]
        ET.SubElement(person, "stop", busStop=cfg.platform_id(line, p.origin_stop), duration="0")
        ET.SubElement(person, "ride", busStop=cfg.platform_id(line, p.dest_stop),
                      lines=" ".join(p.eligible_lines))
    _write(directory / "passengers.rou.xml", passengers)


def compile_scenario(manifest: NetworkBManifest, output_dir) -> Path:
    """Compile into output_dir and return the configuration for the live runner."""
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    cfg = manifest.config
    routes = {trip.line: trip.stops for trip in manifest.trips}
    for line in LINES:
        routes.setdefault(line, cfg.route(line))
    routes = {line: tuple(cfg.platform_id(line, stop) for stop in route)
              for line, route in routes.items()}
    _network(manifest, routes, directory)
    _demand(manifest, routes, directory)
    config = ET.Element("configuration")
    config.append(ET.Comment(f"Network B manifest SHA-256 {manifest.sha256}"))
    for group, options in {
        "input": {"net-file": "corridor.net.xml", "additional-files": "busStops.add.xml",
                  "route-files": "bus_routes.rou.xml,passengers.rou.xml"},
        "time": {"begin": 0, "end": cfg.horizon_s, "step-length": 1},
        "random_number": {"seed": cfg.seed},
        "output": {"stop-output": "stops.xml", "tripinfo-output": "tripinfo.xml",
                   "tripinfo-output.write-unfinished": "true"},
        "report": {"no-step-log": "true", "no-warnings": "false", "error-log": "errors.log"},
    }.items():
        section = ET.SubElement(config, group)
        for key, value in options.items():
            ET.SubElement(section, key, value=str(value))
    target = directory / "scenario.sumocfg"
    _write(target, config)
    return target

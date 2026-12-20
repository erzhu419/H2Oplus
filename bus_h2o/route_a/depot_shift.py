"""Create a private operating timetable while retaining published targets."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from typing import Iterator
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class ShiftedScenario:
    root_dir: Path
    config_path: Path
    timetable_xml: Path
    bus_xml: Path
    published_launches: dict[str, float]
    metadata: dict


def _shift_trips(timetable, objects, delay):
    vehicles = timetable.findall("vehicle")
    buses = objects.findall("bus_obj")
    by_id = {v.attrib["id"]: v for v in vehicles}
    if len(vehicles) != 389 or len(by_id) != 389 or len(buses) != 389:
        raise ValueError("Changsha requires 389 distinct timetable and bridge trips")

    published = {}
    previous = {}
    shifted = past_end = 0
    for bus in buses:
        bus_id = bus.attrib["bus_id_s"]
        line = bus.attrib["belong_line_id_s"]
        launch = float(bus.attrib["start_time_n"])
        vehicle = by_id.get(bus_id)
        if (bus_id in published or vehicle is None or not math.isfinite(launch)
                or float(vehicle.attrib["depart"]) != launch):
            raise ValueError(f"inconsistent timetable and bridge launch for {bus_id}")
        published[bus_id] = launch
        operating = launch
        if 3600 <= launch < 18000:
            operating += delay
            shifted += 1
            past_end += int(operating >= 18000)
        # Preserve adjacency across both window boundaries. Renumbering
        # inverted trips would change the identity of each scheduled gap.
        prefix, index = bus_id.rsplit("_", 1)
        prior_idx, prior_start, prior_operating = previous.get(line, (-1, -1, -1))
        if (prefix != line or int(index) <= prior_idx
                or launch <= prior_start or operating <= prior_operating):
            raise ValueError(f"invalid trip order on line {line} at {bus_id}")
        previous[line] = int(index), launch, operating
        bus.set("start_time_n", str(operating))
        vehicle.set("depart", str(operating))

    # SUMO streams departures globally. Preserve the input order on ties.
    definitions = [e for e in timetable.getroot() if e.tag != "vehicle"]
    timetable.getroot()[:] = definitions + sorted(vehicles, key=lambda v: float(v.attrib["depart"]))
    objects.getroot()[:] = sorted(buses, key=lambda b: float(b.attrib["start_time_n"]))
    return published, shifted, past_end


@contextmanager
def shifted_scenario(
    scenario_dir: Path | str,
    shift_seconds: float = 150.0,
    *,
    online_control: Path | str | None = None,
) -> Iterator[ShiftedScenario]:
    """Yield a private SUMO config and matching bridge root for one episode.

    Pass published_launches to the strict bridge for target headways. The
    bridge measures fleet use from actual departure and arrival events.
    """
    delay = float(shift_seconds)
    if not math.isfinite(delay) or delay < 0:
        raise ValueError("shift_seconds must be a finite nonnegative delay")
    scenario_dir = Path(scenario_dir).resolve()
    config = ET.parse(scenario_dir / "scenario.sumocfg")
    routes = config.find("input/route-files")
    if routes is None:
        raise ValueError("missing SUMO route-files")
    paths = [(scenario_dir / item.strip()).resolve() for item in routes.attrib["value"].split(",")]
    sources = [p for p in paths if p.name == "2_bus_timetable.rou.xml"]
    if len(sources) != 1:
        raise ValueError("expected exactly one 2_bus_timetable.rou.xml")
    source = sources[0]
    control = Path(online_control) if online_control else source.parent.parent / "online_control"
    init = control / "initialize_obj"
    bus_source = init / "save_obj_bus.add.xml"
    timetable = ET.parse(source)
    objects = ET.parse(bus_source)
    published, shifted, past_end = _shift_trips(timetable, objects, delay)

    with TemporaryDirectory(prefix="route_a_depot_") as directory:
        root = Path(directory)
        (root / "initialize_obj").mkdir()
        for name in ("lane", "line", "stop", "signal"):
            filename = f"save_obj_{name}.add.xml"
            copyfile(init / filename, root / "initialize_obj" / filename)
        copyfile(scenario_dir / "passenger_objects.add.xml",
                 root / "initialize_obj" / "save_obj_passenger.add.xml")
        edge = Path("intersection_delay/a_sorted_busline_edge.xml")
        (root / edge.parent).mkdir()
        copyfile(control / edge, root / edge)
        bus_xml = root / "initialize_obj" / bus_source.name
        timetable_xml = root / source.name
        config_path = root / "scenario.sumocfg"
        objects.write(bus_xml, encoding="utf-8", xml_declaration=True)
        timetable.write(timetable_xml, encoding="utf-8", xml_declaration=True)

        routes.set("value", ",".join(str(timetable_xml if p == source else p) for p in paths))
        for key in ("net-file", "additional-files"):
            option = config.find("input/" + key)
            if option is not None:
                option.set("value", ",".join(
                    str((scenario_dir / p.strip()).resolve())
                    for p in option.attrib["value"].split(",")
                ))
        config.write(config_path, encoding="utf-8", xml_declaration=True)
        metadata = {
            "mode": "delayed_operation",
            "target_headways": "original_published_timetable",
            "shift_seconds": delay,
            "launch_window_seconds": [3600, 18000],
            "trip_count": len(published),
            "shifted_trips": shifted,
            "shifted_to_or_past_18000": past_end,
            "published_timetable_sha256": sha256(source.read_bytes()).hexdigest(),
            "operating_timetable_sha256": sha256(timetable_xml.read_bytes()).hexdigest(),
            "operating_bus_objects_sha256": sha256(bus_xml.read_bytes()).hexdigest(),
        }
        yield ShiftedScenario(root, config_path, timetable_xml, bus_xml, published, metadata)

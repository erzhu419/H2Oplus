"""Static holding floors. Rebuild via `python -m bus_h2o.route_a.fixed_table`.

By default replay the published service schedule against nominal training
passengers. Supply `--logs BLOCK.json ...` to fit from actual strict A2
training episodes instead. The estimators are identified in the artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from numbers import Integral
from pathlib import Path
from types import MappingProxyType

from .causal_prior import NOMINAL_SEEDS, PACKAGE, PRIOR_PATH, TRAINING, _digest, load_prior

TABLE_PATH = PACKAGE / "artifacts" / "fixed_table_F_v1.json"
SCHEMA = "route-a-fixed-table-v1"
V2_SCHEMA = "route-a-fixed-floor-v2"


@dataclass(frozen=True)
class FixedFloorTable(Mapping):
    """A run-local, immutable table. Its digest covers both cells and provenance."""

    floors: Mapping = field(hash=False)
    _provenance_json: str
    sha256: str

    def __init__(self, floors, provenance=None):
        cells = {}
        for (line, trip, stop), value in floors.items():
            if (not isinstance(line, str) or not line
                    or not all(isinstance(i, Integral) and i >= 0 for i in (trip, stop))
                    or not 0 <= float(value) <= 60):
                raise ValueError("invalid line, trip, stop or hold in fixed floor table")
            cells[line, int(trip), int(stop)] = float(value)
        encoded = json.dumps(dict(provenance or {}), sort_keys=True, allow_nan=False)
        object.__setattr__(self, "floors", MappingProxyType(cells))
        object.__setattr__(self, "_provenance_json", encoded)
        object.__setattr__(self, "sha256", _digest(self._payload()))

    @property
    def provenance(self):
        return json.loads(self._provenance_json)

    def __getitem__(self, key):
        return self.floors[key]

    def __iter__(self):
        return iter(self.floors)

    def __len__(self):
        return len(self.floors)

    def __reduce__(self):
        # MappingProxyType itself cannot cross a multiprocessing queue.
        return type(self), (dict(self.floors), self.provenance)

    def _payload(self):
        return {"schema": V2_SCHEMA, "provenance": self.provenance,
                "rows": [[*key, value] for key, value in sorted(self.floors.items())]}

    def to_json(self, path):
        path = Path(path)
        if path.resolve() in (TABLE_PATH.resolve(), PRIOR_PATH.resolve()):
            raise ValueError("refusing to overwrite a frozen Route A artifact")
        payload = dict(self._payload(), payload_sha256=self.sha256)
        path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")

    @classmethod
    def from_json(cls, path):
        payload = json.loads(Path(path).read_bytes())
        if payload.pop("payload_sha256", None) != _digest(payload):
            raise ValueError("invalid fixed floor table digest")
        width = {SCHEMA: 5, V2_SCHEMA: 4}.get(payload["schema"])
        if not width or any(len(row) != width for row in payload["rows"]):
            raise ValueError("invalid fixed floor table schema")
        cells = {tuple(row[:3]): row[-1] for row in payload["rows"]}
        if len(cells) != len(payload["rows"]):
            raise ValueError("duplicate key in fixed floor table")
        return cls(cells, payload["provenance"])


def fixed_table_starter(event) -> float:
    if event.forward_bus_present and 3600 <= event.metadata["published_launch_time"] < 18000:
        return {0: 60.0, 1: 60.0, 2: 30.0}.get(event.stop_idx, 0.0)
    return 0.0


@lru_cache(maxsize=1)
def _floors():
    payload = json.loads(TABLE_PATH.read_bytes())
    if payload.pop("payload_sha256") != _digest(payload):
        raise ValueError("invalid fixed table digest")
    if payload["schema"] != SCHEMA or payload["provenance"]["prior_sha256"] != load_prior().sha256:
        raise ValueError("fixed table schema or causal prior mismatch")
    return {(line, trip, stop): floor for line, trip, stop, _, floor in payload["rows"]}


def fixed_table_empirical(event, table=None) -> float:
    key = (event.line_id, event.metadata["trip_idx"], event.stop_idx)
    if table is None:
        return _floors().get(key, 0.0)
    value = table.get(key, 0.0)
    if not 0 <= value <= 60:
        raise ValueError("fixed holding floor must be in [0, 60] seconds")
    return value


def causal_60_active(t, forward, backward, rate, load, capacity) -> bool:
    return (3600 <= t < 18000 and forward and not backward
            and rate > 0 and load / capacity <= 0.25)


def _table(blocks, prior, method, hashes):
    # Every block gets one vote per key. An absent decision is a nonactivation.
    votes = Counter(key for active in blocks.values() for key in active)
    return {
        "schema": SCHEMA,
        "provenance": {
            "method": method,
            "prior_sha256": prior.sha256,
            "training_root": "bus_h2o/training_scenarios_v6/formal_v1",
            "nominal_seeds": sorted(blocks),
            "source_sha256": hashes,
            "activation": "3600 <= t < 18000 and I_f and not I_b and lambda > 0 and load/capacity <= 0.25",
            "threshold": "60 s iff activated in at least half of all training blocks",
        },
        "columns": ["line_id", "trip_idx_zero_based", "stop_index_zero_based",
                    "activated_blocks", "floor_seconds"],
        "default_floor_seconds": 0.0,
        "rows": [[*key, count, 60.0 if 2 * count >= len(blocks) else 0.0]
                 for key, count in sorted(votes.items())],
    }


def _manifest(seed):
    if seed not in NOMINAL_SEEDS:
        raise ValueError(f"non-training seed {seed}")
    folder = TRAINING / f"demand_1_jitter120s_seed{seed}"
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if (manifest["selection_seed"], manifest["demand_scale"]) != (seed, 1.0):
        raise ValueError(f"unexpected nominal training manifest in {folder}")
    return folder, manifest


def _schedule(hashes):
    """Reproduce Bus.get_arriver_timetable from the frozen line and trip XML."""
    def published(name):
        data = (PACKAGE.parent / "sumo_env" / "initialize_obj" / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes[name]:
            raise ValueError(f"published schedule drift in {name}")
        return ET.fromstring(data)

    launches = defaultdict(list)
    for bus in published("save_obj_bus.add.xml").iter("bus_obj"):
        launches[bus.attrib["belong_line_id_s"]].append(float(bus.attrib["start_time_n"]))
    visits = []
    active = {}
    for route in published("save_obj_line.add.xml").iter("line_obj"):
        line = route.attrib["line_id_s"]
        lengths = route.find("edge_length").attrib
        speeds = route.find("edge_average_speed").attrib
        sections = route.find("edge_between_stop").attrib
        for trip, launch in enumerate(sorted(launches[line])):
            t = launch
            hour = int(launch // 3600)
            for index, stop in enumerate(route.attrib["stop_id_l"].split()):
                for edge in sections["s_" + stop].split():
                    t += float(lengths[edge]) / (float(speeds[edge].split()[hour]) * 0.8)
                visits.append((t, line, trip, index, stop))
            active[line, trip] = launch, t
    return sorted(visits), active


def _passengers(seed, hashes):
    folder, manifest = _manifest(seed)
    arrivals = []
    for original in manifest["passenger_routes"]:
        path = folder / Path(original).name
        if path.parts[-4:] != Path(original).parts[-4:]:
            raise ValueError(f"unexpected source in training block {seed}")
        data = (path if path.exists() else Path(original)).read_bytes()
        digest = hashes[f"{folder.name}/{path.name}"]
        if hashlib.sha256(data).hexdigest() != digest or manifest["scenario_sha256"][original] != digest:
            raise ValueError(f"training route digest mismatch for {path}")
        for p in ET.fromstring(data).iter("person"):
            legs = [(r.attrib["busStop"], r.attrib["lines"].split()) for r in p.iter("ride")]
            arrivals.append((float(p.attrib["depart"]), p.attrib["id"],
                             p.find("walk").attrib["busStop"], legs))
    return sorted(arrivals)


def _replay(arrivals, visits, active, prior):
    """Schedule-only approximation with shared queues and causal transfers."""
    waiting, onboard = defaultdict(list), defaultdict(list)
    arrived, activated = set(), set()
    cursor = 0
    for t, line, trip, index, stop in visits:
        if t >= 18000:
            break
        while cursor < len(arrivals) and arrivals[cursor][0] <= t:
            _, _, origin, legs = arrivals[cursor]
            waiting[origin].append(legs)
            cursor += 1
        riding = []
        for legs in onboard[line, trip]:
            if legs[0][0] != stop:
                riding.append(legs)
            elif len(legs) > 1:
                waiting[stop].append(legs[1:])
        queue = []
        for legs in waiting[stop]:
            if line in legs[0][1] and len(riding) < 50:
                riding.append(legs)
            else:
                queue.append(legs)
        waiting[stop], onboard[line, trip] = queue, riding
        forward = (line, trip - 1, index) in arrived
        start, end = active.get((line, trip + 1), (0, 0))
        if causal_60_active(t, forward, start <= t < end, prior.rate(stop, line, t), len(riding), 50):
            activated.add((line, trip, index))
        arrived.add((line, trip, index))
    return activated


def fit_schedule():
    prior = load_prior()
    hashes = json.loads(PRIOR_PATH.read_bytes())["provenance"]["source_sha256"]
    visits, active = _schedule(hashes)
    blocks = {seed: _replay(_passengers(seed, hashes), visits, active, prior)
              for seed in NOMINAL_SEEDS}
    return _table(blocks, prior, (
        "Deterministic training schedule replay. Published stop arrivals are decision times. "
        "No traffic, dwell or hold propagation. Adjacent scheduled trips, FIFO first eligible "
        "service, capacity 50, transfer at alighting, no walking time."
    ), hashes)


def fit_from_logs(paths):
    """Use one JSON episode per nominal seed with selection_seed, arm,
    passenger_objects_sha256, prior_sha256 and decisions (bridge.decision_log).
    """
    blocks, hashes = {}, {}
    prior = load_prior()
    for path in paths:
        data = Path(path).read_bytes()
        episode = json.loads(data)
        seed = episode["selection_seed"]
        folder, manifest = _manifest(seed)
        expected = manifest["scenario_sha256"][manifest["passenger_objects"]]
        if (episode["arm"] != "A2_causal_h_H_60" or episode["prior_sha256"] != prior.sha256
                or episode["passenger_objects_sha256"] != expected or seed in blocks
                or not episode["decisions"]):
            raise ValueError(f"invalid or duplicate A2 training block {seed}")
        hashes[f"{folder.name}/decisions.json"] = hashlib.sha256(data).hexdigest()
        hashes[f"{folder.name}/passenger_objects.add.xml"] = expected
        blocks[seed] = set()
        for row in episode["decisions"]:
            if causal_60_active(row["decision_time"], row["I_f"], row["I_b"],
                                row["causal_lambda"], row["onboard_at_decision"], row["capacity"]):
                if row["commanded_hold"] != 60.0:
                    raise ValueError(f"expected a causal 60 s command in training block {seed}")
                blocks[seed].add((row["line_id"], row["trip_idx"], row["stop_index"]))
    if not blocks:
        raise ValueError("no training logs supplied")
    return _table(blocks, prior, "Strict A2 training decision logs", hashes)


def write_table(payload, path=TABLE_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frozen = dict(payload, payload_sha256=_digest(payload))
    path.write_text(json.dumps(frozen, sort_keys=True, separators=(",", ":")) + "\n")
    _floors.cache_clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=TABLE_PATH)
    args = parser.parse_args()
    table = fit_from_logs(args.logs) if args.logs else fit_schedule()
    write_table(table, args.output)
    print(f"{sum(row[-1] > 0 for row in table['rows'])} nonzero floors in {args.output}")

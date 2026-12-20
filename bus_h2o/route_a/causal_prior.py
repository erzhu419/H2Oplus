"""Historical eligible arrivals in passengers/second, frozen before evaluation.

Rebuild with `python -m bus_h2o.route_a.causal_prior` in the training checkout.
Runtime lookups require only the artifact, never a scenario or a demand scale.
"""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median

PACKAGE = Path(__file__).resolve().parent
PRIOR_PATH = PACKAGE / "artifacts" / "causal_arrival_rate_prior_v1.json"
TRAINING = PACKAGE.parent / "training_scenarios_v6" / "formal_v1"
NOMINAL_SEEDS = range(1201, 1211)
SCHEMA = "route-a-causal-arrival-rate-v1"
CONTINUATION_SCHEMA = "route-a-causal-arrival-rate-continuation-v1"
HOURS = 5


def _digest(payload: dict) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


@dataclass(frozen=True)
class CausalArrivalRatePrior:
    rates: dict[str, dict[str, list[float]]]
    sha256: str  # Artifact file or canonical in-memory continuation payload
    schema: str = SCHEMA

    @property
    def hours(self) -> int:
        return HOURS + 2 if self.schema == CONTINUATION_SCHEMA else HOURS

    def rate(self, stop_id: str, line_id: str, simulation_seconds: float) -> float:
        # A missing published pair means a schema error. True zeroes are explicit.
        hourly = self.rates[line_id][stop_id]
        hour = int(simulation_seconds // 3600)
        return hourly[hour] if 0 <= hour < self.hours else 0.0

    def required_rate(self, stop_id: str, line_id: str, simulation_seconds: float) -> float:
        """Reject missing physical-stop bins. No arrivals accrue in the drain."""
        hourly = self.rates[line_id][stop_id]
        if len(hourly) != self.hours:
            raise ValueError(f"incomplete arrival-rate prior for {line_id} at {stop_id}")
        value = self.rate(stop_id, line_id, simulation_seconds)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid arrival-rate prior for {line_id} at {stop_id}")
        return value


def extend_prior(prior: CausalArrivalRatePrior) -> CausalArrivalRatePrior:
    """Copy the last nominal training hour twice, independent of test demand."""
    if prior.schema == CONTINUATION_SCHEMA:
        return prior
    if prior.schema != SCHEMA:
        raise ValueError("unknown causal arrival-rate prior schema")
    rates = {}
    for line, stops in prior.rates.items():
        rates[line] = {}
        for stop, hourly in stops.items():
            prior.required_rate(stop, line, 14400)
            rates[line][stop] = [*hourly, hourly[4], hourly[4]]
    digest = _digest({"schema": CONTINUATION_SCHEMA, "source_sha256": prior.sha256,
                      "rates_per_second": rates})
    return CausalArrivalRatePrior(rates, digest, CONTINUATION_SCHEMA)


def load_prior(path=None, *, continuation=False) -> CausalArrivalRatePrior:
    data = Path(path or PRIOR_PATH).read_bytes()
    payload = json.loads(data)
    expected = payload.pop("payload_sha256")
    if payload["schema"] != SCHEMA or _digest(payload) != expected:
        raise ValueError("invalid causal arrival-rate prior schema or digest")
    rates = payload["rates_per_second"]
    for stops in rates.values():
        for hourly in stops.values():
            if len(hourly) != HOURS or any(not math.isfinite(x) or x < 0 for x in hourly):
                raise ValueError("invalid hourly arrival rates")
    prior = CausalArrivalRatePrior(rates, hashlib.sha256(data).hexdigest())
    return extend_prior(prior) if continuation else prior


def _training_legs(sources: dict):
    """Read only the ten nominal blocks and verify both routes against each manifest."""
    for seed in NOMINAL_SEEDS:
        block = TRAINING / f"demand_1_jitter120s_seed{seed}"
        manifest = json.loads((block / "manifest.json").read_bytes())
        if (manifest["selection_seed"], manifest["demand_scale"]) != (seed, 1.0):
            raise ValueError(f"unexpected training manifest in {block}")
        paths = [Path(p) for p in manifest["passenger_routes"]]
        if [p.name for p in paths] != ["passengers_direct.rou.xml", "passengers_transfer.rou.xml"]:
            raise ValueError(f"unexpected training route list in {block}")
        for original in paths:
            # Worktrees contain the tracked manifests, while large XML files
            # may live only in the original training checkout.
            path = block / original.name
            if not path.exists():
                if original.parts[-4:] != path.parts[-4:]:
                    raise ValueError(f"unexpected training path {original}")
                path = original
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest != manifest["scenario_sha256"][str(original)]:
                raise ValueError(f"training route digest mismatch for {path}")
            sources[f"{block.name}/{path.name}"] = digest
            for person in ET.fromstring(data).iter("person"):
                hour = int(float(person.attrib["depart"]) // 3600)
                if not 0 <= hour < HOURS:
                    raise ValueError(f"training departure outside five-hour support in {path}")
                origin = person.find("walk").attrib["busStop"]
                # As in stop.py, both legs use the original departure hour.
                for ride in person.iter("ride"):
                    yield origin, hour, tuple(sorted(ride.attrib["lines"].split()))
                    origin = ride.attrib["busStop"]


def fit_prior() -> dict:
    """Compute the nominal mean with the bridge's scheduled frequency allocation."""
    sources = {}
    init = PACKAGE.parent / "sumo_env" / "initialize_obj"

    def published_objects(name):
        data = (init / name).read_bytes()
        sources[name] = hashlib.sha256(data).hexdigest()
        return ET.fromstring(data)

    launches = defaultdict(list)
    for bus in published_objects("save_obj_bus.add.xml").iter("bus_obj"):
        launches[bus.attrib["belong_line_id_s"]].append(float(bus.attrib["start_time_n"]))
    frequencies = {}
    for line, times in launches.items():
        times.sort()
        frequencies[line] = 1.0 / median(b - a for a, b in zip(times, times[1:]))

    rates = {
        line.attrib["line_id_s"]: {
            stop: [0.0] * HOURS for stop in line.attrib["stop_id_l"].split()
        }
        for line in published_objects("save_obj_line.add.xml").iter("line_obj")
    }
    counts = Counter(_training_legs(sources))
    for (stop, hour, lines), n in sorted(counts.items()):
        total = sum(frequencies[line] for line in lines)
        for line in lines:
            rates[line][stop][hour] += n * frequencies[line] / total / (3600 * len(NOMINAL_SEEDS))
    payload = {
        "schema": SCHEMA,
        "provenance": {
            "training_root": "bus_h2o/training_scenarios_v6/formal_v1",
            "nominal_seeds": list(NOMINAL_SEEDS),
            "training_ride_legs": sum(counts.values()),
            "published_schedule_root": "bus_h2o/sumo_env/initialize_obj",
            "source_sha256": sources,
            "estimator": "Mean hourly ride legs by origin, allocated over ride lines in "
                         "proportion to inverse published median headway, divided by 3600. "
                         "Both legs use the initial departure hour. No smoothing.",
        },
        "rates_per_second": rates,
    }
    payload["payload_sha256"] = _digest(payload)
    return payload


if __name__ == "__main__":
    artifact = fit_prior()
    PRIOR_PATH.parent.mkdir(parents=True, exist_ok=True)
    PRIOR_PATH.write_text(json.dumps(artifact, sort_keys=True, indent=2) + "\n")
    print(load_prior().sha256, PRIOR_PATH)

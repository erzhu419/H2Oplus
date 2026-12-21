"""Reproducible clock, sensing, occupancy-boundary and policy diagnostics."""

from dataclasses import replace
from hashlib import sha256
import json
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import torch

from bus_h2o.network_b.manifest import LINES, NetworkBConfig, Trip
from bus_h2o.network_b.sumo_runner import run_sumo_episode
from bus_h2o.network_b_pilot1c.protocol import _PilotConfig, OFFLINE, make_tape
from bus_h2o.route_a_control_screen.run_network_b_screen import stochastic_manifest
from .controllers_p4 import CAP, FROZEN, bind
from .fast import FastSimulator
from .forecasts import ARMS, Sensor, calibrate
from .native_p4 import ANCHOR, DAYS, _compare
from .protocol_p4 import ARTIFACTS, CELLS, FRESH_DEV_P4, make_tape_p4


def golden():
    digests = []
    for day in FRESH_DEV_P4:
        for cell in CELLS:
            h, regime, rho, pressure = cell
            cfg = _PilotConfig(seed=day, headway_s=h, rho=rho, pressure_multiplier=pressure)
            legacy = stochastic_manifest(cfg, int(regime.split("_")[1]))
            actual = make_tape_p4(day, cell)
            if actual != legacy or actual.to_json() != legacy.to_json():
                raise RuntimeError("historical replay failed")
            digests.append(actual.sha256)
    return dict(replays=len(digests), ordered_digest=sha256("".join(digests).encode()).hexdigest(),
                network_b=NetworkBConfig().sha256, pilot=_PilotConfig().sha256,
                pilot_fixture=make_tape(*OFFLINE[0]).sha256)


def sensing(fits):
    results = []
    for day in DAYS:
        common = make_tape_p4(day, ANCHOR)
        def score(tape, name, kappa, sensor):
            sim = FastSimulator(tape, forecast_mode=sensor.factory(fits[kappa]))
            result = sim.run(bind(FROZEN[1], sim.tracker))
            results.append(dict(day=day, arm=name, kappa=kappa, sha256=tape.sha256,
                                Y_core=result["Y_core"], **result["forecast_errors"]))
        for name, sensor in ARMS.items():
            score(common, name, 1., sensor)
        for kappa in fits:
            m = make_tape_p4(day, ANCHOR, kappa=kappa)
            score(m, "frozen", kappa, Sensor())
            score(m, "calibrated", kappa, Sensor(calibrated=True))
    return results


def saturation(b, count):
    """Challenge the raw parking implementation with closely spaced pairs.

    Keep the independent stop XML when the native occupancy guard rejects
    a trajectory. Such a run is never admissible for welfare comparisons.
    """
    m = make_tape_p4(DAYS[0], ANCHOR, layout="panel4b", berth_capacity=b)
    trips = tuple(Trip(f"{line}{k}", line, 20*k, m.config.route(line))
                  for k in range(2) for line in LINES
                  if not k or count == 4 or line in ("B_EB", "A_WB"))
    tape = replace(m, trips=trips, passengers=())
    def hold(obs):
        return 60 if obs["stop_index"] == 3 else 0
    fast = FastSimulator(tape).run(hold)
    with TemporaryDirectory(prefix="p4-capacity-") as tmp:
        try:
            native = run_sumo_episode(tape, hold, tmp, forecast_mode="link_one", include_passenger_ledger=True)
        except RuntimeError as exc:
            if "berth capacity exceeded" not in str(exc):
                raise
            rejection = str(exc)
            native = None
        rows = ET.parse(f"{tmp}/stops.xml").findall("stopinfo")
        evidence = [{k: row.get(k) for k in ("id", "busStop", "pos", "started", "ended")}
                    for row in rows if row.get("busStop").endswith("trunk0")]
    result = dict(B=b, buses_per_direction=count, stops=evidence, accepted=native is not None)
    if native is not None:
        from .physics import mechanisms
        native["mechanisms"] = mechanisms(tape, native)
        result["comparison"] = _compare(tape, fast, native)
    else:
        result["rejection"] = rejection
    return result


def run():
    torch.set_num_threads(1)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    fits = {k: calibrate(k) for k in (1., .5, 0.)}
    print("Calibration", fits, flush=True)
    forecast = sensing(fits)
    print("Telemetry", len(forecast), flush=True)
    challengers = []
    for b in (1, 2, 4):
        m = make_tape_p4(DAYS[0], ANCHOR, layout="panel4b", berth_capacity=b)
        for arm in CAP:
            sim = FastSimulator(m)
            r = sim.run(bind(arm, sim.tracker))
            challengers.append(dict(arm=arm, B=b, day=DAYS[0], Y_core=r["Y_core"],
                                    active_hours=r["bus_hours"], sum_hold=sum(v["hold"] for v in r["log"])))
    replay = golden()
    result = dict(golden=replay, fits=list(fits.values()), sensors=forecast, challengers=challengers,
                  saturation=[saturation(b, count) for b, count in ((1, 4), (2, 3), (2, 4), (4, 4))])
    (ARTIFACTS / "audit.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    return result


if __name__ == "__main__":
    run()

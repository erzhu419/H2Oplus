"""Reproducible clock, sensing, occupancy-boundary and policy diagnostics."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET

import torch

from bus_h2o.network_b.fast_sim import FastSimulator as LegacySimulator
from bus_h2o.network_b.manifest import LINES, NetworkBConfig, Trip
from bus_h2o.network_b.sumo_runner import run_sumo_episode
from bus_h2o.network_b_pilot1c.protocol import _PilotConfig, OFFLINE, make_tape
from bus_h2o.route_a_control_screen.run_network_b_screen import stochastic_manifest
from .controllers_p4 import CAP, FROZEN, bind
from .fast import FastSimulator
from .forecasts import ARMS, Sensor, calibrate
from .native_p4 import ANCHOR, DAYS, _compare, run as replay_native
from .protocol_p4 import ARTIFACTS, CELLS, DIAGNOSTICS, FRESH_DEV_P4, make_tape_p4
from .report import render, summarize


def golden():
    """Compare independent L_MPC_p4 trajectories, including all terminal visits and riders."""
    digests = []
    visits = passengers = 0
    for day in FRESH_DEV_P4:
        for cell in CELLS:
            h, regime, rho, pressure = cell
            cfg = _PilotConfig(seed=day, headway_s=h, rho=rho, pressure_multiplier=pressure)
            legacy = stochastic_manifest(cfg, int(regime.split("_")[1]))
            actual = make_tape_p4(day, cell)
            if actual != legacy or actual.to_json() != legacy.to_json():
                raise RuntimeError("historical replay failed")
            old = LegacySimulator(legacy, forecast_mode="link_one")
            new = FastSimulator(actual, forecast_mode="link_one")
            expected = old.run(bind("L_MPC_p4", old.tracker))
            result = new.run(bind("L_MPC_p4", new.tracker), ledger=False)
            if (any(result[k] != v for k, v in expected.items())
                    or any(getattr(new, k) != getattr(old, k) for k in ("boarded", "alighted", "carrier", "denials"))):
                raise RuntimeError(f"historical trajectory changed on {day} {cell}")
            visits += expected["stop_visits"]
            passengers += expected["passenger_ids_reconciled"]
            digests.append(actual.sha256)
    print(f"Golden bridge matched {len(digests)} trajectories, {visits} visits, {passengers} riders", flush=True)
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


def verify_native(evidence, fresh=None):
    """Fail on changed detailed records, safety violations or a nonzero native difference."""
    native = evidence["native"]
    if fresh is not None:
        records = json.loads(json.dumps(fresh, allow_nan=False))
        records.pop("workers")
        if records != native:
            raise RuntimeError("live SUMO results differ from archived Stage 4.1 comparisons")
    summary = summarize(native)
    counts = ("different_visits", "different_clocks", "different_passengers", "different_actions",
              "max_abs_Y_core", "max_abs_contrast", "max_abs_fleet_s")
    if (summary != evidence["summary"] or sum(r["episodes"] for r in summary) != 150
            or any(any(r[k] for k in counts) or any(r["safety"].values()) for r in summary)):
        raise RuntimeError("Stage 4.1 parity failure")
    mode = "live" if fresh is not None else "archived"
    print(f"Stage 4.1 {mode} SUMO 1.25.0 comparisons matched 150/150 with zero differences", flush=True)


def run(*, live=False, workers=1, write_artifacts=False):
    torch.set_num_threads(1)
    base = DIAGNOSTICS / "stage41_physics_native_report"
    report = json.loads(base.with_suffix(".json").read_bytes())
    if render(report).encode() != base.with_suffix(".md").read_bytes():
        raise RuntimeError("Stage 4.1 Markdown drift")
    evidence = report["scientific_evidence"]
    verify_native(evidence, replay_native(workers, write=False) if live else None)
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
    archive = json.dumps(result, allow_nan=False, indent=2) + "\n"
    if json.loads(archive) != evidence["audit"]:
        raise RuntimeError("Stage 4.1 probes differ from archived evidence")
    path = ARTIFACTS / "audit.json"
    if write_artifacts or not path.exists():
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        path.write_text(archive)
    print("PASS Stage 4.1", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Repeat all 150 SUMO comparisons and tie fixtures")
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 7))
    parser.add_argument("--write-artifacts", action="store_true", help="Refresh the local audit.json after verification")
    run(**vars(parser.parse_args()))

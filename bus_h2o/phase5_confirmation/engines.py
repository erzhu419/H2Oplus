"""Inline service, matched-donor substitution and exact accrued clocks."""

from dataclasses import replace
from functools import lru_cache
from random import Random
from tempfile import TemporaryDirectory

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b.sumo_runner import run_sumo_episode
from bus_h2o.network_b_pilot1c import protocol as pilot
from bus_h2o.network_b_pilot1c.model import Actor
from bus_h2o.network_b_pilot1c.opponents import _DonorTracker
from bus_h2o.phase3_comparators import d1_mpc, fit_students
from bus_h2o.route_a_control_screen.network_b_live import _premature, _visits
from bus_h2o.route_a_control_screen.run_network_b_screen import stochastic_manifest

from .contract_gate import B0, B1, M1, SENTINELS, STRESS, TREE, check_day, check_job, state
from .provenance import ART, digest, require
from .train_prospective import inventory, load_winner

UNITS = dict(W="integer passenger-seconds waiting from manifest departure",
             V="integer passenger-seconds riding through alighting or 14400",
             entrants="people by entry cohort", completed="alighted people",
             waiting="people never boarded", onboard="boarded without alighting",
             unserved="waiting + onboard", denials="denied boarding events",
             bus_seconds="active vehicle-seconds", peak_fleet="simultaneously active vehicles",
             service_failures="premature departures + missed alightings + teleports + warnings",
             Y="generalized seconds per entrant", R="completed / entrants")


def generate(permission, role, day, cell):
    check_day(permission, role, day, cell)
    h, regime, rho, pressure = cell
    config = pilot._PilotConfig(seed=day, headway_s=h, rho=rho, pressure_multiplier=pressure,
                                flexible_share=.7, generous_berth=False, signals=False)
    # Frozen implementation draws once per sorted core launch, quantizes, then clips.
    return stochastic_manifest(config, int(regime.split("_")[1]))


def align(recipient, donor, cell):
    c, d = recipient.config, donor.config
    require(d.seed == c.seed + 900 and replace(d, seed=c.seed) == c
            and (c.headway_s, c.rho, c.pressure_multiplier) == (cell[0], cell[2], cell[3]),
            "donor day or layout")
    roster = [(t.bus_id, t.line, t.stops) for t in recipient.trips]
    require(roster == [(t.bus_id, t.line, t.stops) for t in donor.trips], "donor roster")
    for tape in (recipient, donor):
        h = cell[0]
        origin = Random(tape.config.seed).randrange(h // 2)
        for t in tape.trips:
            cycle = int(t.bus_id.rsplit("_", 1)[1])
            require(t.depart_time == origin + cycle * h + (h // 2 if t.line[0] == "B" else 0),
                    "dispatch phase")
    return replace(donor, trips=tuple(replace(b, depart_time=a.depart_time)
                                      for a, b in zip(recipient.trips, donor.trips)))


class History(_DonorTracker):
    """Use the frozen strict bisect_left snapshot reader, never the Pilot donor policy."""

    def __init__(self, tape, job):
        self.job = job
        super().__init__(tape, "link_one")

    def match(self, job, tracker):
        require(self.job == job and job[2] in (M1, B1) and self.config.seed == job[0] + 900
                and tracker.config.seed == job[0] and self.origin == tracker.origin
                and self.by_line == tracker.by_line, "unmatched placebo")

    def __call__(self, obs, tracker):
        require(tracker.origin == self.origin and tracker.config.seed == self.job[0],
                "nonzero offset")
        return super().__call__(obs, tracker)

    def fingerprint(self):
        return digest(dict(events={k: [(None if i == 0 else t, key, self.snapshots[key][slot])
                                       for i, (t, key, slot) in enumerate(v)]
                                   for k, v in self.timeline.items()},
                           departures=sorted(self.departures.items())))


@lru_cache(maxsize=1)
def _models(permission):
    pin = state(permission, ("execute", "dry_run"))[3]
    m = inventory(pin)
    return m, {}


def bind(permission, job, tracker, donor=None):
    check_job(permission, job)
    day, cell, arm, seed = job
    require(tracker.forecast_mode == "link_one" and tracker.cross and tracker.config.native_merge_priority
            and tracker.config.seed == (day + 900 if isinstance(tracker, History) else day),
            "tracker binding")
    if donor is not None:
        donor.match(job, tracker)
    if arm in d1_mpc.ARMS:
        return d1_mpc.make_policy(arm, tracker, donor=donor)
    if arm == "own_skip6":
        return pilot.own_skip6
    m, cache = _models(permission)
    if arm == TREE:
        if TREE not in cache:
            cache[TREE] = fit_students.load_student(TREE, 20, checkpoint(m, arm, seed))
        return fit_students.TreeActor(tracker, cache[TREE], True)
    if (seed, arm) not in cache:
        cache[seed, arm] = load_winner(m, seed, arm)
    model, live = cache[seed, arm]
    require(live is (arm == B1), "wrong rival mask")
    return Actor(tracker, model, live, donor=donor)


def checkpoint(m, arm, seed):
    if arm == TREE:
        return next(v for k, v in m["inputs"]["archives"].items() if k.endswith(TREE + "_20.npz"))
    if arm in (B0, B1):
        return next(r["checkpoint"]["sha256"] for r in m["training"]
                    if (r["public"], r["seed"]) == (arm, seed))
    return None


def integer(x):
    require(type(x) in (int, float) and int(x) == x and x >= 0, "nonintegral clock")
    return int(x)


def evidence(tape, result):
    """Rebuild passenger accounts from individual clocks. Include unserved passengers."""
    visits = _visits(result)
    require(set(visits) == {(t.bus_id, i) for t in tape.trips for i in range(len(t.stops))},
            "truncated service log")
    failures = {k: integer(result.get(k, 0)) for k in ("teleports", "missed_alightings", "warnings")}
    failures["premature_departures"] = _premature(visits)
    require(not any(failures.values()) and result["passenger_ids_reconciled"] == len(tape.passengers)
            and result["manifest_sha256"] == tape.sha256, "unclean handoff")
    # Simultaneous decisions are unordered across buses. Each bus must have ordered visits.
    ordered = sorted(visits.values(), key=lambda r: (r["decision_time"], r["bus_id"], r["stop_index"]))
    for r in ordered:
        require(r["hold"] in pilot.menu(r) and r["arrival_time"] <= r["decision_time"]
                <= r["departure_time"], "invalid visit")
    people = []
    accounts = {k: dict.fromkeys(("W", "V", "entrants", "completed", "waiting", "onboard",
                                  "denials"), 0) for k in ("core", "bg")}
    boards, exits, denied = result["passenger_ledger"]
    carriers = result["passenger_carrier"]
    require(boards.keys() == carriers.keys() and exits.keys() <= boards.keys(), "carrier census")
    for p in tape.passengers:
        pid = p.pid
        cohort = accounts["core" if p.cohort_tag == "core" else "bg"]
        b, e = integer(boards.get(pid, 14400)), integer(exits.get(pid, 14400))
        n = integer(denied[pid])
        require(p.depart_time <= b <= e <= 14400, "passenger clocks")
        cohort["W"] += b - integer(p.depart_time)
        cohort["V"] += e - b
        cohort["entrants"] += 1
        cohort["completed" if pid in exits else "onboard" if pid in boards else "waiting"] += 1
        cohort["denials"] += n
        people.append((pid, carriers.get(pid), b if pid in boards else None, e if pid in exits else None, n))
    for key, a in accounts.items():
        tag = "core" if key == "core" else "background"
        n = a["entrants"]
        require(all(result[k + "_" + tag] == a[k] for k in ("completed", "waiting", "onboard", "denials"))
                and result["N_" + tag] == n and result["W_" + tag] == a["W"] / n
                and result["V_" + tag] == a["V"] / n, "summary mismatch")
    # Normalize int/float spellings on the one-second grid before comparing hashes.
    trace = [{k: int(v) if type(v) is float and v.is_integer() else v for k, v in r.items()}
             for r in ordered]
    seconds = round(result["bus_hours"] * 3600)
    require(result["bus_hours"] == seconds / 3600, "bus clock")
    return dict(accounts, manifest_sha256=tape.sha256, bus_seconds=seconds,
                peak_fleet=integer(result["peak_active_vehicles"]), failures=failures,
                passengers=len(people), visits=len(ordered),
                opportunities=sum(v["stop_index"] in pilot.CONTROL_STOPS for v in ordered),
                visits_sha256=digest(trace), passengers_sha256=digest(people))


def _fast(permission, job, tape, history=None, donor=None):
    check_job(permission, job)
    sim = FastSimulator(tape, forecast_mode="link_one")
    if history is not None:
        sim.tracker = history
    result = sim.run(bind(permission, job, sim.tracker, donor))
    result["passenger_ledger"] = sim.boarded, sim.alighted, sim.denials
    result["passenger_carrier"] = sim.carrier
    return evidence(tape, result)


def _native(permission, job, tape):
    check_job(permission, job)
    day, cell, arm, fit = job
    require((arm, fit) in SENTINELS and cell in STRESS and day % 1000 <= 10
            and tape.config.seed == day, "native assignment")
    with TemporaryDirectory(dir=ART, prefix="inline-") as directory:
        result = run_sumo_episode(tape, None, directory, forecast_mode="link_one",
                                  include_passenger_ledger=True,
                                  policy_factory=lambda tr: bind(permission, job, tr))
        require(result["version"] == "SUMO 1.25.0" and result["peak_berth_occupancy"] == 1
                and "warnings" in result, "native audit")
        return evidence(tape, result)


def episode(permission, job):
    check_job(permission, job)
    day, cell, arm, fit = job
    cp = checkpoint(_models(permission)[0], arm, fit)
    tape = generate(permission, "recipient", day, cell)
    rows = []

    def add(role, engine, record, history=None):
        key = (role, day, cell, arm, fit, engine, None if role == "genuine" else day + 900)
        rows.append(dict(record, key=key, checkpoint_sha256=cp, history_sha256=history))

    fast = _fast(permission, job, tape)
    add("genuine", "fast", fast)
    if (arm, fit) in SENTINELS and cell in STRESS and day % 1000 <= 10:
        native = _native(permission, job, tape)
        require(native == fast, "inline parity failure")
        add("genuine", "native", native)
    if arm in (M1, B1):
        other = align(tape, generate(permission, "donor", day + 900, cell), cell)
        history = History(other, job)
        donor = _fast(permission, job, other, history=history)
        fingerprint = history.fingerprint()
        add("donor", "fast", donor, fingerprint)
        add("shuffle", "fast", _fast(permission, job, tape, donor=history), fingerprint)
    return rows

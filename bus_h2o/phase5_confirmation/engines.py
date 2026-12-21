"""Inline service, matched-donor substitution and exact accrued clocks."""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
import math
from random import Random
from tempfile import TemporaryDirectory
from typing import Optional
import warnings
from weakref import WeakKeyDictionary, ref

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b.sumo_runner import run_sumo_episode
from bus_h2o.network_b_pilot1c.model import Actor
from bus_h2o.network_b_pilot1c.opponents import _DonorTracker
from bus_h2o.network_b_pilot1c.protocol import CONTROL_STOPS, _PilotConfig, menu, own_skip6
from bus_h2o.phase3_comparators import d1_mpc, fit_students
from bus_h2o.route_a_control_screen.network_b_live import _premature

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


@dataclass(frozen=True)
class _HistoryBinding:
    cell: tuple
    generating_policy: str
    fit_seed: Optional[int]
    roster_digest: str
    dispatch_phase: float
    donor_manifest_digest: str
    donor_day: int
    unaligned_manifest_digest: str
    recipient_manifest_digest: str


@dataclass(frozen=True)
class _Source:
    permission: object
    role: str
    day: int
    cell: tuple
    manifest_digest: str
    binding: Optional[_HistoryBinding] = None


# The frozen manifest has no sigma field. Retain the actual generator arguments
# by object identity without retaining the traffic or changing its serialization.
_sources = {}
# Only a completed, validated run through the actual policy factory can issue
# a history fingerprint. A tracker supplied by a caller carries no such receipt.
_recorded = WeakKeyDictionary()


def _remember(tape, source):
    key = id(tape)
    _sources[key] = ref(tape, lambda _: _sources.pop(key, None)), source
    return tape


def _source(tape, role):
    entry = _sources.get(id(tape))
    require(entry is not None and entry[0]() is tape, "unissued traffic")
    source = entry[1]
    check_day(source.permission, role, source.day, source.cell)
    require(source.role == role and source.day == tape.config.seed, "traffic role or day")
    return source


def stochastic_manifest(permission, role, day, cell):
    check_day(permission, role, day, cell)
    from bus_h2o.route_a_control_screen.run_network_b_screen import stochastic_manifest as draw
    h, regime, rho, pressure = cell
    config = _PilotConfig(seed=day, headway_s=h, rho=rho, pressure_multiplier=pressure,
                          flexible_share=.7, generous_berth=False, signals=False)
    # Frozen implementation draws once per sorted core launch, quantizes, then clips.
    tape = draw(config, int(regime.split("_")[1]))
    return _remember(tape, _Source(permission, role, day, cell, tape.sha256))


def generate(permission, role, day, cell):
    check_day(permission, role, day, cell)
    return stochastic_manifest(permission, role, day, cell)


def _layout(permission, tape, cell, phase_day, role="recipient"):
    check_day(permission, role, phase_day, cell)
    h, _, rho, pressure = cell
    config = tape.config
    require((config.headway_s, config.rho, config.pressure_multiplier) == (h, rho, pressure),
            "traffic regime")
    origin = Random(phase_day).randrange(h // 2)
    for t in tape.trips:
        cycle = int(t.bus_id.rsplit("_", 1)[1])
        require(t.depart_time == origin + cycle * h + (h // 2 if t.line[0] == "B" else 0),
                "dispatch phase")
    return digest([(t.bus_id, t.line, t.stops) for t in tape.trips]), origin


def align(recipient, donor, job):
    own, other = _source(recipient, "recipient"), _source(donor, "donor")
    check_job(own.permission, job)
    day, cell, arm, fit = job
    require(own.permission is other.permission and other.binding is None and arm in (M1, B1)
            and own.cell == other.cell == cell and own.day == day and other.day == day + 900
            and recipient.sha256 == own.manifest_digest and donor.sha256 == other.manifest_digest,
            "donor assignment or manifest")
    c, d = recipient.config, donor.config
    roster, phase = _layout(own.permission, recipient, cell, day)
    require(replace(d, seed=c.seed) == c
            and _layout(other.permission, donor, cell, other.day, "donor")[0] == roster,
            "donor layout or roster")
    aligned = replace(donor, trips=tuple(replace(b, depart_time=a.depart_time)
                                         for a, b in zip(recipient.trips, donor.trips)))
    require(_layout(own.permission, aligned, cell, day) == (roster, phase), "unaligned roster")
    binding = _HistoryBinding(cell, arm, fit, roster, phase, aligned.sha256, other.day,
                              other.manifest_digest, own.manifest_digest)
    return _remember(aligned, replace(other, manifest_digest=binding.donor_manifest_digest,
                                      binding=binding))


class History(_DonorTracker):
    """Use the frozen strict bisect_left snapshot reader, never the Pilot donor policy."""

    def __init__(self, tape, job):
        self._tape = tape
        self._binding = _source(tape, "donor").binding
        self._reader = None
        super().__init__(tape, "link_one")
        self._check(job)

    @property
    def binding(self):
        return self._binding

    def _check(self, job):
        source = _source(self._tape, "donor")
        check_job(source.permission, job)
        day, cell, arm, fit = job
        b = self.binding
        require(b is not None and b == source.binding and b.cell == source.cell == cell
                and (arm, fit) == (b.generating_policy, b.fit_seed)
                and self.config.seed == source.day == b.donor_day == day + 900
                and self.origin == b.dispatch_phase
                and _layout(source.permission, self._tape, cell, day) == (b.roster_digest, b.dispatch_phase)
                and source.manifest_digest == b.donor_manifest_digest, "donor provenance")
        return self.fingerprint()

    def match(self, job, tracker, recipient):
        self._reader = None
        self._check(job)
        own = _source(recipient, "recipient")
        b = self.binding
        require(self in _recorded and own.permission is _source(self._tape, "donor").permission
                and own.cell == b.cell and self.forecast_mode == tracker.forecast_mode == "link_one"
                and self.cross and tracker.cross
                and own.day == tracker.config.seed == job[0] and self.origin == tracker.origin
                and self.by_line == tracker.by_line
                and replace(self.config, seed=own.day) == tracker.config
                and _layout(own.permission, recipient, own.cell, own.day) == (b.roster_digest, b.dispatch_phase)
                and recipient.sha256 == own.manifest_digest == b.recipient_manifest_digest
                and self._tape.sha256 == b.donor_manifest_digest, "unmatched placebo")
        self._reader = tracker

    def __call__(self, obs, tracker):
        require(self in _recorded and tracker is self._reader and tracker.origin == self.origin
                and tracker.config.seed == self.binding.donor_day - 900 and _clock(obs["time"]),
                "nonzero offset")
        # The inherited bisect reader consults mutable tables even after matching.
        self.fingerprint()
        return super().__call__(obs, tracker)

    def fingerprint(self):
        require(self.timeline.keys() == {t.bus_id for t in self._tape.trips}, "donor roster")
        events = {}
        for bus, timeline in self.timeline.items():
            require(timeline and all(type(event) is tuple and len(event) == 3 for event in timeline),
                    "invalid donor timeline")
            require(type(timeline[0][0]) is float and timeline[0][0] == -math.inf, "donor sentinel")
            previous = -math.inf
            for i, (t, key, slot) in enumerate(timeline):
                if i:
                    require(_clock(t) and t >= previous, "donor chronology")
                previous = t
                require(type(key) is tuple and key in self.snapshots
                        and type(slot) is int and 0 <= slot < len(self.snapshots[key]),
                        "donor snapshot index")
            events[bus] = [("-inf", *timeline[0][1:]), *timeline[1:]]
        for times in self.departures.values():
            require(all(_clock(t) for t in times) and times == sorted(times), "donor departures")
        # Include indices and complete tables, even entries not selected by a reader.
        # JSON object keys stringify integers, so enforce the native ETA index type.
        require(all(type(eta) is dict and all(type(j) is int for j in eta)
                    for entries in self.snapshots.values() for eta, _, _, _ in entries),
                "donor snapshot")
        current = digest(dict(binding=asdict(self.binding), events=events,
                              snapshots=sorted(self.snapshots.items()),
                              departures=sorted(self.departures.items())))
        require(self not in _recorded or current == _recorded[self], "changed donor history")
        return current


@lru_cache(maxsize=1)
def _models(permission):
    pin = state(permission, ("execute", "dry_run"))[3]
    m = inventory(pin)
    return m, {}


def bind(permission, job, tracker, donor=None, tape=None):
    check_job(permission, job)
    day, cell, arm, seed = job
    require(tracker.forecast_mode == "link_one" and tracker.cross and tracker.config.native_merge_priority
            and tracker.config.seed == (day + 900 if isinstance(tracker, History) else day),
            "tracker binding")
    if isinstance(tracker, History):
        tracker._check(job)
        require(tracker._tape is tape and donor is None and tracker not in _recorded
                and all(len(events) == 1 for events in tracker.timeline.values()),
                "substituted or reused history")
    if donor is not None:
        require(type(donor) is History, "unverified donor")
        donor.match(job, tracker, tape)
    if arm in d1_mpc.ARMS:
        return d1_mpc.make_policy(arm, tracker, donor=donor)
    if arm == "own_skip6":
        return own_skip6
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


def _clock(value):
    return type(value) in (float, int) and 0 <= value <= 14400 and value % 1 == 0


def _counts(result, keys):
    require(all(k in result and type(result[k]) is int and result[k] >= 0 for k in keys),
            "missing or invalid counter")


def _check_visits(tape, result):
    # Both simulators emit independent decision and terminal streams in tick order.
    routes = {trip.bus_id: trip.stops for trip in tape.trips}
    terminals = result["terminal_log"]
    require(len(routes) == len(tape.trips) and terminals.keys() == routes.keys()
            and all(bus == row["bus_id"] for bus, row in terminals.items()), "terminal roster")
    visits = {}
    for terminal, stream in ((False, result["log"]), (True, terminals.values())):
        previous = -1
        for row in stream:
            bus, index = row["bus_id"], row["stop_index"]
            key = (bus, index)
            require(bus in routes and type(index) is int and 0 <= index < len(routes[bus])
                    and row["stop_id"] == routes[bus][index] and key not in visits
                    and terminal == (index == len(routes[bus]) - 1), "invalid or duplicate visit")
            arrival, now, depart = row["arrival_time"], row["decision_time"], row["departure_time"]
            exchange = row["last_exchange"]
            require(all(_clock(t) for t in (arrival, now, depart, row["hold"]))
                    and previous <= now and arrival + 4 <= now <= depart
                    and (exchange is None or _clock(exchange) and arrival <= exchange <= depart)
                    and (terminal or row["time"] == now) and row["hold"] in menu(row),
                    "invalid or unordered visit")
            if index:
                prior = visits.get((bus, index-1))
                require(prior is not None and prior["departure_time"] <= arrival, "bus chronology")
            previous = now
            visits[key] = row
    _counts(result, ("stop_visits",))
    require(len(visits) == result["stop_visits"] == sum(map(len, routes.values())),
            "truncated service log")
    return visits


_SERVICE = ("teleports", "missed_alightings", "warnings", "premature_departures")


def _passenger_census(tape, result, *, sparse, visits):
    ids = {p.pid for p in tape.passengers}
    boards, exits, denied = result["passenger_ledger"]
    carriers = result["passenger_carrier"]
    _counts(result, ("N_combined", "passenger_ids_reconciled", "waiting_combined",
                     "onboard_combined", "completed_combined", "denials_combined"))
    require(len(ids) == len(tape.passengers) == result["N_combined"] == result["passenger_ids_reconciled"],
            "entrant census")
    if sparse:
        # Frozen engines emit only observed exchanges and a Counter of positive denials.
        require(exits.keys() <= boards.keys() == carriers.keys() <= ids
                and type(denied) is Counter and denied.keys() <= ids
                and all(v is not None for m in (boards, exits, carriers) for v in m.values()),
                "invalid sparse passenger IDs")
    else:
        require(boards.keys() == exits.keys() == carriers.keys() == denied.keys() == ids,
                "passenger map census")
    boarded = {p for p, t in boards.items() if t is not None}
    completed = {p for p, t in exits.items() if t is not None}
    require(completed <= boarded == {p for p, bus in carriers.items() if bus is not None}
            and len(completed) == result["completed_combined"]
            and len(ids - boarded) == result["waiting_combined"]
            and len(boarded - completed) == result["onboard_combined"]
            and all(type(n) is int and n >= int(sparse) for n in denied.values())
            and sum(denied.values()) == result["denials_combined"], "passenger cardinality")
    # Both frozen engines require complete service drain before returning.
    require(boarded == completed, "passenger onboard after service drain")
    lines = {t.bus_id: t.line for t in tape.trips}
    stops = {(bus, v["stop_id"]): v for (bus, _), v in visits.items()}
    require(len(stops) == len(visits), "ambiguous stop visit")
    last = {}
    for p in tape.passengers:
        if p.pid in boarded:
            bus, b, e = carriers[p.pid], boards[p.pid], exits[p.pid]
            require(lines.get(bus) in p.eligible_lines and _clock(b) and _clock(e)
                    and p.depart_time <= b <= e, "passenger carrier or clock")
            origin, dest = stops.get((bus, p.origin_stop)), stops.get((bus, p.dest_stop))
            require(origin is not None and dest is not None and origin["stop_index"] < dest["stop_index"]
                    and origin["arrival_time"] <= b <= origin["departure_time"]
                    and dest["arrival_time"] <= e <= dest["departure_time"],
                    "passenger outside carrier service window")
            for visit, clock in ((origin, b), (dest, e)):
                key = bus, visit["stop_index"]
                last[key] = max(last.get(key, -1), clock)
    # Both engines apply the same clearance to terminal alightings.
    for key, visit in visits.items():
        exchange = last.get(key)
        require(visit["last_exchange"] == exchange, "passenger last exchange mismatch")
        require(exchange is None or visit["departure_time"] >= exchange + 3,
                "incomplete passenger exchange clearance")
    return ids


def _handoff(tape, result):
    """Validate frozen simulator records before expanding sparse event maps."""
    _counts(result, _SERVICE[:-1])
    require("premature_departures" not in result, "unexpected departure counter")
    visits = _check_visits(tape, result)
    ids = _passenger_census(tape, result, sparse=True, visits=visits)
    premature = _premature(visits)
    require(not premature and not any(result[k] for k in _SERVICE[:-1]), "unclean service")
    boards, exits, denied = result["passenger_ledger"]
    return dict(result, premature_departures=premature,
                passenger_ledger=({p: boards.get(p) for p in ids}, {p: exits.get(p) for p in ids},
                                  {p: denied[p] for p in ids}),
                passenger_carrier={p: result["passenger_carrier"].get(p) for p in ids})


def evidence(tape, result):
    """Rebuild passenger accounts from individual clocks. Include unserved passengers."""
    _counts(result, _SERVICE)
    visits = _check_visits(tape, result)
    _passenger_census(tape, result, sparse=False, visits=visits)
    failures = {k: result[k] for k in _SERVICE}
    require(not any(failures.values()) and failures["premature_departures"] == _premature(visits)
            and result["manifest_sha256"] == tape.sha256, "unclean handoff")
    # Only simultaneous decisions can need a bus-ID tie break.
    ordered = sorted(visits.values(), key=lambda r: (r["decision_time"], r["bus_id"], r["stop_index"]))
    people = []
    accounts = {k: dict.fromkeys(("W", "V", "entrants", "completed", "waiting", "onboard",
                                  "denials"), 0) for k in ("core", "bg")}
    boards, exits, denied = result["passenger_ledger"]
    carriers = result["passenger_carrier"]
    for p in tape.passengers:
        pid = p.pid
        cohort = accounts["core" if p.cohort_tag == "core" else "bg"]
        boarded, completed = boards[pid] is not None, exits[pid] is not None
        b = integer(boards[pid]) if boarded else 14400
        e = integer(exits[pid]) if completed else 14400
        n = denied[pid]
        cohort["W"] += b - integer(p.depart_time)
        cohort["V"] += e - b
        cohort["entrants"] += 1
        cohort["completed" if completed else "onboard" if boarded else "waiting"] += 1
        cohort["denials"] += n
        people.append((pid, carriers[pid], b if boarded else None, e if completed else None, n))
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
    return dict(accounts, manifest_sha256=result["manifest_sha256"], bus_seconds=seconds,
                peak_fleet=integer(result["peak_active_vehicles"]), failures=failures,
                passengers=len(people), visits=len(ordered),
                opportunities=sum(v["stop_index"] in CONTROL_STOPS for v in ordered),
                visits_sha256=digest(trace), passengers_sha256=digest(people))


def contract_episode_view(row):
    """Project integer ledger evidence into the registered episode field order."""
    core, bg = row["core"], row["bg"]
    n, m = core["entrants"], bg["entrants"]
    s_core, s_bg = 2 * core["W"] + core["V"], 2 * bg["W"] + bg["V"]
    return dict(N_core=n, N_bg=m, W_core=core["W"], W_bg=bg["W"], V_core=core["V"], V_bg=bg["V"],
                completed_core=core["completed"], completed_bg=bg["completed"],
                Y_core=s_core / n, Y_bg=s_bg / m, Y_all=(s_core + s_bg) / (n + m),
                R_core=core["completed"] / n, R_bg=bg["completed"] / m,
                denials_core=core["denials"], denials_bg=bg["denials"],
                bus_hours=row["bus_seconds"] / 3600, peak_active=row["peak_fleet"],
                unserved_core=core["waiting"] + core["onboard"],
                unserved_bg=bg["waiting"] + bg["onboard"],
                service_failures=sum(row["failures"].values()))


def _fast(permission, job, tape, history=None, donor=None):
    check_job(permission, job)
    source = _source(tape, "recipient" if history is None else "donor")
    require(source.permission is permission and source.cell == job[1]
            and source.day == job[0] + (900 if history is not None else 0)
            and (history is None or type(history) is History), "fast assignment")
    sim = FastSimulator(tape, forecast_mode="link_one")
    if history is not None:
        sim.tracker = history
    policy = bind(permission, job, sim.tracker, donor, tape)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = sim.run(policy)
    require({"warnings", "passenger_ledger", "passenger_carrier"}.isdisjoint(result),
            "ambiguous fast service evidence")
    result["warnings"] = len(caught)
    result["passenger_ledger"] = sim.boarded, sim.alighted, sim.denials
    result["passenger_carrier"] = sim.carrier
    record = evidence(tape, _handoff(tape, result))
    require(record["manifest_sha256"] == source.manifest_digest, "substituted manifest")
    if history is not None:
        _recorded[history] = history._check(job)
    return record


def _native(permission, job, tape):
    check_job(permission, job)
    day, cell, arm, fit = job
    source = _source(tape, "recipient")
    require((arm, fit) in SENTINELS and cell in STRESS and day % 1000 <= 10
            and tape.config.seed == day and source.permission is permission and source.cell == cell,
            "native assignment")
    with TemporaryDirectory(dir=ART, prefix="inline-") as directory:
        result = run_sumo_episode(tape, None, directory, forecast_mode="link_one",
                                  include_passenger_ledger=True,
                                  policy_factory=lambda tr: bind(permission, job, tr))
        require(result["version"] == "SUMO 1.25.0" and result["peak_berth_occupancy"] == 1
                and "warnings" in result, "native audit")
        return evidence(tape, _handoff(tape, result))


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
        other = align(tape, generate(permission, "donor", day + 900, cell), job)
        history = History(other, job)
        donor = _fast(permission, job, other, history=history)
        fingerprint = history.fingerprint()
        add("donor", "fast", donor, fingerprint)
        add("shuffle", "fast", _fast(permission, job, tape, donor=history), fingerprint)
    return rows

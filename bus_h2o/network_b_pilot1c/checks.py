"""Executable information-set and initialization checks, independent of fresh outcomes."""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b.manifest import NetworkBManifest, ServiceTracker, Trip
from . import features, protocol
from .features import Encoder
from .model import Actor, ResidualQ, tensor_batch
from .protocol import OFFLINE, make_tape, own_skip6


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value):
    return sha256(_canonical(value)).hexdigest()


def _fixture():
    """Hash both masks at one reproducible interior decision on an assigned training day."""
    day, cell = OFFLINE[0]
    if day != 11001:
        raise ValueError("encoder fixture must use training day 11001")
    sim = FastSimulator(make_tape(day, cell), forecast_mode="link_one")
    encoder = Encoder(sim.tracker)
    while True:
        obs = sim.next_decision()
        if obs is None:
            raise ValueError("missing encoder fixture decision")
        if obs["stop_index"] in protocol.CONTROL_STOPS:
            pair = [encoder(obs, live) for live in (False, True)]
            if obs["stop_index"] == 3 and obs["time"] > 2300:
                break
        sim.apply_hold(own_skip6(obs))
    # Include dtype and shape so equal byte strings cannot conceal changed layouts.
    outputs = [[(v.dtype.str, v.shape, v.tobytes().hex()) for v in row] for row in pair]
    return dict(day=day, cell=list(cell), policy="own_skip6", stop=3,
                time=obs["time"], bus=obs["bus_id"], masks=["restricted", "live"],
                outputs_sha256=_digest(outputs))


def canonical_encoder_contract():
    """Return the JSON fields to store alongside the training records."""
    root = Path(__file__).resolve().parents[1]
    sources = ("network_b_pilot1c/features.py", "network_b_pilot1c/model.py",
               "network_b_pilot1c/protocol.py", "network_b/manifest.py",
               "network_b/fast_sim.py", "network_b/baselines.py",
               "network_b_pilot1c/trainer.py", "network_b_pilot1c/arch_b.py",
               "route_a_control_screen/run_network_b_screen.py")
    local = [
        ("forward_headway", "s", "missing -> H, /H"),
        ("backward_headway", "s", "missing -> H, /H"),
        ("forward_missing", "bool", "0/1"), ("backward_missing", "bool", "0/1"),
        *((f"stop_{i}", "bool", "0/1") for i in (2, 3, 4, 5)),
        ("headway", "s", "/600"), ("feeder_phase", "s", "/H"),
        ("eligible_queue", "pax", "/capacity"), ("onboard", "pax", "/capacity"),
        ("through_scale", "ratio", "mean own premerge load / prior, first replaced by prior"),
        ("update_age", "s", "unknown -> 0, /H"), ("single_berth", "bool", "0/1"),
        ("flexible_share", "fraction", "identity"),
        ("nominal_rate", "pax/s", "*H/(2*capacity)"),
        ("downstream_captive_rate", "pax/s", "*H/capacity"),
        ("downstream_flexible_rate", "pax/s", "*H/capacity"),
    ]
    token = [
        ("dt", "s", "last departure - now or max(0, ETA - now), /H"),
        ("update_age", "s", "elapsed since last event, unknown -> 0, /H"),
        ("rival", "bool", "0/1"), ("eligible", "bool", "own or flexible_share > 0"),
        ("load", "pax", "/capacity, unknown or past -> -1"),
        ("conflict", "s", "(dt - 4)/H if single berth, else 0"),
        ("future", "bool", "dt >= 0"),
    ]
    if (len(local), len(token)) != (features.LOCAL, 7):
        raise ValueError("inconsistent encoder field counts")

    def fields(rows):
        return [dict(name=name, unit=unit, scaling=scaling) for name, unit, scaling in rows]

    contract = dict(
        version="Pilot1C-4+4-v1",
        local_fields=fields(local), token_fields=fields(token),
        slots=dict(K_OWN=features.K_OWN, K_RIVAL=features.K_RIVAL,
                   own=[0, features.K_OWN], rival=[features.K_OWN, features.K],
                   order="independent half-open slices, ascending (abs(dt/H), complete row)",
                   padding="zero in unused slots of each slice, valid bool true only for selected rows"),
        pooling="float64 sum of valid embeddings plus mean over minimum signed dt/H ties "
                "among all valid selected rows, empty -> zeros",
        masks=dict(shared="same local and own tokens, published rates exclude realized pressure",
                   live="last rival departure and causal ETA, age and load from tracker",
                   restricted="right=(published departure + H/2 - now) mod H, left=H-right, "
                              "periodic rival tokens with age 0 and load -1, including cost prior"),
        tracker=dict(forecast_mode="link_one", native_merge_priority=True,
                     order="snapshot published ETAs at reset, observe after mandatory service, "
                           "passenger events at t precede decisions, vehicle events at t follow them",
                     updates="neutral launch, record arrival and departure load/time, estimate delay "
                             "on arrival 1 from departure 0, clip doubled deviation to [-90,250] s"),
        normalization=dict(
            inputs="float32 scaled fields, H in seconds, capacity in passengers, no fitted whitening",
            clock=["time/horizon", "clip((core_end-time)/core_duration,0,1)"],
            value="(return-mu)/sd, population moments from offline directional MC or ArchB base MC",
            advantage="reference-centered physical differences / population sd_A, BC uses logits",
            sd_floor=1e-6, heads=["core", "background", "unfinished", "bus_hours"]),
        menu=dict(stops=list(protocol.CONTROL_STOPS), otherwise=[0], grid=list(protocol.GRID),
                  reference="ceil(own_line_h_H)", feeder_phase=protocol.FEEDER_PHASE,
                  feeder="stop 4 only, ceil((feeder_phase*H - now) mod H + 1) if <= 60",
                  order="sorted unique union, int64, right pad -1", slots=features.A,
                  projection="ceil seconds then nearest feasible, smaller hold on ties",
                  prediction="minimize first difference head over valid commands, prefer reference tie",
                  phi=["a/60", "(a-reference)/60", "zero", "reference", "feeder",
                       "positive feeder shortfall/60", "(forward+a)/H", "max(0,backward-a)/H",
                       "cost delta/(60*capacity), omitted for plain"]),
        source_sha256={name: sha256((root / name).read_bytes()).hexdigest() for name in sources},
        fixture=_fixture(),
    )
    return dict(encoder_contract=contract, contract_sha256=_digest(contract))


def bind_training(fit):
    """Bind a new fit, including its normalization values and checkpoint identities."""
    if any(key in fit for key in ("encoder_contract", "contract_sha256", "training_sha256")):
        raise ValueError("refusing to replace an existing encoder contract")
    bound = dict(fit, **canonical_encoder_contract())
    return dict(bound, training_sha256=_digest(bound))


def _unique_keys(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate key in training manifest")
    return obj


def verify_training(path):
    """Fail closed before loading weights or constructing any evaluation inputs."""
    try:
        fit = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_keys)
        if not isinstance(fit, dict) or not isinstance(fit.get("training"), list) or not fit["training"]:
            raise ValueError("missing training records")
        expected = canonical_encoder_contract()
        # Canonical bytes distinguish true vs 1 and integer vs floating-point fields.
        if any(_canonical(fit.get(k)) != _canonical(v) for k, v in expected.items()):
            raise ValueError("missing or incompatible encoder contract")
        digest = fit.pop("training_sha256", None)
        if digest != _digest(fit):
            raise ValueError("training records do not match encoder contract binding")
        fit["training_sha256"] = digest
        return fit
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        raise ValueError(f"invalid training manifest or encoder contract: {exc}") from exc


def prefix_checks():
    tape = make_tape(*OFFLINE[0])
    cfg = tape.config
    own = Trip("own", "A_EB", 0, cfg.route("A_EB"))
    rival = Trip("other", "B_EB", 180, cfg.route("B_EB"))
    before, after = [], []
    for elapsed in (70, 190):
        other = replace(rival, delay_s=2*(elapsed-115))
        tracker = ServiceTracker(NetworkBManifest(cfg, (own, other), ()), forecast_mode="link_one")
        encoder = Encoder(tracker)
        tracker.launch(other, 180)
        tracker.arrive(other, 0, 186)
        tracker.depart(other, 0, 190, 4)

        def encode(t):
            obs = tracker.observe(own, 2, t, 13, 0)
            return [b"".join(v.tobytes() for v in encoder(obs, live)) for live in (False, True)]

        before.append(encode(255))
        tracker.arrive(other, 1, 190+elapsed, 4)
        after.append(encode(385))
    return dict(future_prefix=before[0] == before[1], restricted=after[0][0] == after[1][0],
                live_responds=after[0][1] != after[1][1])


@torch.no_grad()
def invariants(model):
    tape = make_tape(*OFFLINE[0])
    sim = FastSimulator(tape, forecast_mode="link_one")
    base = sim.run(own_skip6)
    twin = FastSimulator(tape, forecast_mode="link_one")
    fallback = ResidualQ()
    fallback.reference_only = True
    log = twin.run(Actor(twin.tracker, fallback, True))
    rows = []
    sim = FastSimulator(tape, forecast_mode="link_one")
    encoder = Encoder(sim.tracker)

    def trap(obs, tracker):
        raise AssertionError("A restricted actor called the placebo donor")

    guarded = Actor(sim.tracker, model, live=False, donor=trap)
    same_local = True
    while len(rows) < 32:
        obs = sim.next_decision()
        if 2 <= obs["stop_index"] <= 5:
            guarded(obs)
            restricted, live = encoder(obs, False), encoder(obs, True)
            same_local &= restricted[0].tobytes() == live[0].tobytes()
            rows.append(live)
        sim.apply_hold(own_skip6(obs))
    x = tensor_batch(rows)
    reverse = tuple(v.flip(1) if i in (1, 2) else v for i, v in enumerate(x))
    return dict(prefix_checks(), identical_local=same_local, restricted_donor_guard=bool(guarded.first),
                permutation=torch.equal(model(*x), model(*reverse)),
                trace_identity=base == log and sim.manifest == tape)

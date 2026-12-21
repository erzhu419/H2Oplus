"""Frozen policies, causal interventions and same-policy matched-origin donors."""

from dataclasses import replace
import json

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b_pilot1c.checks import verify_training
from bus_h2o.network_b_pilot1c.features import K_OWN
from bus_h2o.network_b_pilot1c.model import Actor, predict
from bus_h2o.network_b_pilot1c.opponents import _DonorTracker
from bus_h2o.network_b_pilot1c.protocol import CONTROL_STOPS
from bus_h2o.network_b_pilot1c.trainer import ARTIFACTS as PILOT, load_policies

from . import d0_static, d1_mpc, d2_classical
from .fit_students import BC, TREES, TreeActor, load_student
from .protocol_p3 import ARTIFACTS, DONOR_P3, FRESH_DEV_P3, make_tape_p3

SEEDS = (42, 43, 44)
B0, B1 = "BC_MPC_student_L0", "BC_MPC_student_L1"
M0, M1 = "L0_MPC_p4", "L_MPC_p4"
FROZEN = (B0, B1, "ArchB_L0", "ArchB_L1", "ArchB_plain", "ArchB_drop_L0",
          "ArchB_drop_L1", "RL0_hybrid", "RL1_hybrid")
ABLATIONS = {"BC_no_load": (4,), "BC_no_age": (1,), "BC_ETA_only": (1, 4)}
SUPPORT = (BC[0], BC[1], BC[2] + "_L0", BC[2] + "_L1")
SHUFFLE = "_shuffled"


def ablate(row, columns):
    """Impute after selection. Leave validity, recipient features and ETA cost intact."""
    vehicles = row[1].copy()
    rival = vehicles[K_OWN:]
    for col in columns:
        rival[row[2][K_OWN:], col] = -1. if col == 4 else 0.
    return (row[0], vehicles, *row[2:])


class AblatedActor(Actor):
    def __init__(self, tracker, model, columns):
        super().__init__(tracker, model, True)
        self.columns = columns

    def __call__(self, obs):
        if obs["stop_index"] not in CONTROL_STOPS:
            return 0
        row = ablate(self.encoder(obs, True), self.columns)
        idx, _ = predict(self.model, row, scores_only=True)
        return int(row[-2][idx])


def align_donor(donor, recipient):
    """Change only scheduled dispatch clocks, preserving the entire independent draw."""
    index = FRESH_DEV_P3.index(recipient.config.seed)
    if (donor.config.seed != DONOR_P3[index] or
            replace(donor.config, seed=recipient.config.seed) != recipient.config):
        raise ValueError("incompatible donor day or layout")
    by_id = {t.bus_id: t for t in recipient.trips}
    if set(by_id) != {t.bus_id for t in donor.trips}:
        raise ValueError("unaligned bus roster")
    return replace(donor, trips=tuple(replace(t, depart_time=by_id[t.bus_id].depart_time)
                                      for t in donor.trips))


class Portfolio:
    """Check the contract before loading any selected weights or opening a fresh day."""

    def __init__(self, groups):
        fit = verify_training(PILOT / "training.json")
        if tuple(t["seed"] for t in fit["training"]) != SEEDS:
            raise ValueError("expected three frozen training seeds")
        self.contract = fit["contract_sha256"]
        self.models, self.fit = {}, {}
        if "frozen" in groups:
            for t in fit["training"]:
                policies = load_policies(t)
                policies[B1] = policies.pop("BC_MPC_student")
                self.models[t["seed"]] = {a: policies[a] for a in FROZEN}
        for group in groups:
            if group == "frozen":
                continue
            self.fit[group] = json.loads((ARTIFACTS / (group + ".json")).read_text())
            if group in ("trees", "support"):
                for name in (TREES if group == "trees" else BC):
                    item = self.fit[group][name]
                    self.models[name] = load_student(name, item["step"], item["sha256"])

    def bind(self, arm, tracker, seed=None, donor=None):
        if not tracker.cross or tracker.forecast_mode != "link_one" or not tracker.config.native_merge_priority:
            raise ValueError("invalid Phase 3 tracker")
        if arm in d0_static.ARMS:
            return d0_static.make_policy(arm, tracker, self.fit["d0"])
        if arm in d1_mpc.ARMS:
            return d1_mpc.make_policy(arm, tracker, self.fit["d1"], donor=donor)
        if arm in d2_classical.ARMS:
            return d2_classical.make_policy(arm, tracker, self.fit["d2"])
        if arm in TREES:
            return TreeActor(tracker, self.models[arm], arm == TREES[1])
        if arm in SUPPORT:
            model = self.models[arm if arm in BC else BC[2]]
            return Actor(tracker, model, arm.endswith("_L1"), donor=donor)
        if arm in ABLATIONS:
            return AblatedActor(tracker, self.models[seed][B1][0], ABLATIONS[arm])
        return Actor(tracker, *self.models[seed][arm], donor=donor)

    def placebo(self, arm, seed, recipient, cell, layout):
        if arm not in (M1, B1, SUPPORT[1], SUPPORT[3]):
            raise ValueError("expected a live placebo recipient")
        day = DONOR_P3[FRESH_DEV_P3.index(recipient.config.seed)]
        tape = align_donor(make_tape_p3(day, cell, layout=layout), recipient)
        sim = FastSimulator(tape, forecast_mode="link_one")
        sim.tracker = _DonorTracker(tape, "link_one")
        sim.run(self.bind(arm, sim.tracker, seed))
        if sim.tracker.origin != min(t.depart_time for t in recipient.trips):
            raise ValueError("dispatch origin mismatch")
        return sim.tracker

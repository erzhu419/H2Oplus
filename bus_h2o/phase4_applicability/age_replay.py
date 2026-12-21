"""Measure noisy Panel 4C clocks and rerun stressed policies with nonnegative update ages."""

from itertools import product
from pathlib import Path

from bus_h2o.network_b_pilot1c.features import Encoder
from . import panel4a as a, panel4b as b, panel4c as c, report_panel4a as ra

CACHE = a.ARTIFACTS / "age_sensitivity"
REGIMES = ("q05", "q00")
STUDENTS = a.keys(a.B0) + a.keys(a.B1)
LIVE = a.keys(a.B1) + (a.M1,)
PLAN = {cell: tuple(q + "/" + policy for q, policy in product(
            REGIMES, STUDENTS + ((a.M1,) if cell.origin in a.STRESS else ())))
        for cell in c.PLAN if cell.kappa == 1 and cell.origin in a.BRIDGE}


def inputs(frozen):
    global _fit
    _fit = c.frozen_calibration()[1.]
    return dict(panel4a=frozen, fit=_fit, sources={
        name: a.file_sha(Path(__file__).with_name(name + ".py"))
        for name in ("age_replay", "panel4c", "forecasts")})


def header(day, cell, generation):
    b.authorize(day, cell, PLAN)
    tape = a.tape(day, cell.origin)
    info = dict(day=day, cell=list(cell), generation=generation, manifest_sha256=tape.sha256)
    return info, tape, cell


class AgeEncoder(Encoder):
    """Inspect the exact selected, unpadded BC tokens after the frozen selection rule."""

    def __init__(self, tracker, clamp):
        super().__init__(tracker)
        self.clamp = clamp
        self.incidence = dict(decisions=0, tokens=0, rival_tokens=0, negative=0,
                           negative_rival=0, affected_decisions=0)

    def __call__(self, obs, live, *, tracker=None):
        row = super().__call__(obs, live, tracker=tracker)
        local, vehicles, valid = row[:3]
        if local[13] < 0:
            raise ValueError("focal update must use the realized service event")
        # Columns 1 and 2 are the normalized age and rival indicator.
        negative = valid & (vehicles[:, 1] < 0)
        rival = valid & (vehicles[:, 2] > 0)
        counts = self.incidence
        counts["decisions"] += 1
        counts["tokens"] += int(valid.sum())
        counts["rival_tokens"] += int(rival.sum())
        counts["negative"] += int(negative.sum())
        counts["negative_rival"] += int((negative & rival).sum())
        counts["affected_decisions"] += int(negative.any())
        if self.clamp:
            vehicles[negative, 1] = 0
        return row


def clamp_mpc(policy, view):
    """Apply the same age floor at the public snapshot, keeping every ETA unchanged."""
    def choose(obs):
        view.last_event_time = {k: min(obs["time"], t) for k, t in view.last_event_time.items()}
        return policy(obs)
    return choose


@a.torch.inference_mode()
def episode(models, key, m, cell):
    regime, policy = key.split("/")
    arm, _, number = policy.partition("@")
    seed = int(number) if number else None
    mode = c.SENSORS[regime].factory(_fit)

    def replay(clamp):
        sim = a.FastSimulator(m, forecast_mode=mode)
        choose = c.deploy(models, arm, seed, sim.tracker)
        if arm == a.M1:
            if clamp:
                choose = clamp_mpc(choose, sim.tracker.policy_view)
            counts = None
        else:
            choose.encoder = AgeEncoder(sim.tracker.policy_view, clamp)
            counts = choose.encoder.incidence
        result = sim.run(choose, ledger=False)
        actions = {(v["bus_id"], v["stop_index"]): v["hold"] for v in result["log"]
                   if 2 <= v["stop_index"] <= 5}
        return ra.pack(a.ledger(sim, result)), counts, actions

    baseline, counts, original = replay(False)
    row = dict(baseline=baseline, incidence=counts)
    if cell.origin in a.STRESS and policy in LIVE:
        clipped, _, actions = replay(True)
        if original.keys() != actions.keys():
            raise ValueError("unpaired hold decisions")
        row.update(clamped=clipped, changed_holds=sum(v != original[k] for k, v in actions.items()))
    return row


if __name__ == "__main__":
    from . import age_replay
    b.main(age_replay)

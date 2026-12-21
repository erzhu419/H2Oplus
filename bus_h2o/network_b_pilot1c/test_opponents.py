"""Control authority, planner matching and matched-day negative controls."""

from collections import Counter
from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.route_a_control_screen import run_network_b_screen as screen

from . import opponents as op
from . import protocol as p
from .features import Encoder, K_OWN, K_RIVAL
from .model import Actor, ResidualQ


def _sim(*, layout="coupled"):
    tape = p.make_tape(*p.OFFLINE[2], layout=layout)
    return FastSimulator(tape, forecast_mode="link_one")


def _decision(sim, after=0):
    while True:
        obs = sim.next_decision()
        assert obs is not None
        if obs["stop_index"] == 2 and obs["time"] >= after:
            return obs
        sim.apply_hold(0)


def test_locked_schedule_and_runtime_disjointness(monkeypatch):
    p.validate_partitions()
    assert len(p.CELLS) == 16
    assert Counter(c for _, c in p.OFFLINE) == {c: 3 for c in p.CELLS}
    for allocation, seeds, passes in ((p.OFFLINE, p.OFFLINE_TRAIN_SEEDS, 6),
                                       (p.ONLINE, p.ONLINE_TRAIN_SEEDS, 3),
                                       (p.VALIDATION, p.VAL_SEEDS, 1)):
        assert tuple(day for day, _ in allocation) == seeds
        for k in range(0, len(allocation), 4):
            cells = [c for _, c in allocation[k:k+4]]
            for j in (0, 2, 3):
                assert sorted(Counter(c[j] for c in cells).values()) == [2, 2]
            assert sum(regime == {360: "sigma_75", 600: "sigma_120"}[h]
                       for h, regime, _, _ in cells) == 2
        for h, rho, pressure in product((360, 600), (0.5, 2.0), (0.6, 1.0)):
            regimes = [reg for _, (hh, reg, r, q) in allocation if (hh, r, q) == (h, rho, pressure)]
            assert len(regimes) == passes
            assert all(a != b for a, b in zip(regimes, regimes[1:]))
    with pytest.raises(ValueError, match="unauthorized"):
        p.make_tape(-1, p.CELLS[0])
    with pytest.raises(ValueError, match="overlap"):
        p.validate_partitions((1, 1))
    monkeypatch.setattr(p, "VAL_SEEDS", p.OFFLINE_TRAIN_SEEDS[:8])
    with pytest.raises(ValueError, match="overlap"):
        p.make_tape(*p.OFFLINE[2])


def test_menu_quantization_feeder_and_stop_authority():
    obs = dict(headway_s=360, control=True, time=174, stop_index=4,
               forward_headway=330, backward_headway=367)
    assert p.feeder_action(obs) == 7
    assert p.own_skip6(obs) == 19
    assert p.menu(obs) == (0, 7, 15, 19, 30, 45, 60)
    assert p.menu(dict(obs, time=162)) == (0, 15, 19, 30, 45, 60)
    assert p.menu(dict(obs, time=120, backward_headway=500)) == screen.GRID
    assert p.menu(dict(obs, stop_index=3)) == (0, 15, 19, 30, 45, 60)
    obs["stop_index"] = 6
    assert p.menu(obs) == (0,)
    sim = _sim()
    for arm in op.ARMS:
        policy = op.make_policy(arm, sim.tracker, {"matched": 1, "L0": 0, "L": 4})
        assert policy(obs) == (18.5 if arm == "own_line_h_H" else 0)


@pytest.mark.parametrize("live", (False, True))
def test_full_and_one_move_plan_on_same_eight_scenarios(live):
    sim = _sim()
    tracker = sim.tracker
    published = deepcopy(tracker.eta)
    arm = "L_MPC_matched" if live else "L0_MPC_matched"
    choose = op.make_policy(arm, tracker, {"matched": 0.25})
    cheap = op.make_policy("one_move_MPC", tracker, {"matched": 0.25})
    obs = _decision(sim)
    if not live:
        # A restricted planner must work without any rival ETA lookups.
        rival = ("B" if obs["line"][0] == "A" else "A") + obs["line"][1:]
        tracker.by_line[rival] = None
    stages = screen.corridor(dict(obs, can_use_cross_line=live), tracker, published[obs["bus_id"]])
    assert len(stages) == 4
    options = p.menu(obs)
    paths = op.paths(options, 4, False)
    limited = op.paths(options, 4, True)
    assert len(paths) == 125 * len(limited)
    np.testing.assert_array_equal(limited[:, 0], options)
    np.testing.assert_array_equal(limited[:, 1:], 0)
    costs = screen.sequence_costs(stages, limited, obs["onboard"], obs["capacity"], True, 0.25)
    assert costs.shape == (len(options), 8)
    if live:
        assert cheap(obs) == options[costs.mean(1).argmin()]
    assert choose(obs) == screen.best_sequence(stages, obs, True, 0.25)[0]


@pytest.mark.parametrize("layout", ("fixed", "split"))
def test_captive_layouts_really_supply_rival_tokens_to_actor(layout):
    sim = _sim(layout=layout)
    cfg = sim.manifest.config
    assert cfg.flexible_share == 0 and cfg.berth_capacity == 4
    assert cfg.independent_lanes == (layout == "split")
    model = ResidualQ()
    actor = Actor(sim.tracker, model, live=True)
    obs = _decision(sim, after=3000)
    sent = []
    hook = model.vehicle.register_forward_pre_hook(lambda _, args: sent.append(args[0].numpy()))
    try:
        actor(obs)
    finally:
        hook.remove()
    tokens = sent[0][0]
    rivals = tokens[tokens[:, 2] == 1]
    assert len(rivals) and (rivals[:, 1] > 0).any()
    assert (rivals[:, 3] == 0).all()


def test_day_shuffle_replaces_only_rival_channel_strictly_before_aligned_time():
    day, cell = p.OFFLINE[2]
    with pytest.raises(ValueError, match="donor"):
        op.record_donor(day, cell)
    donor = op.record_donor(p.PLACEBO_DONOR_SEEDS[0], cell)
    sim = _sim()
    tr = sim.tracker
    encode = Encoder(tr)
    obs = _decision(sim, after=3000)
    before = deepcopy(vars(tr))
    altered, view = donor(obs, tr)
    assert before == vars(tr)
    assert {k for k in obs if obs[k] != altered[k]} <= {"g_minus", "g_plus", "competing_eta"}
    for own, placebo in zip(encode(obs, False), encode(altered, False, tracker=view)):
        np.testing.assert_array_equal(own, placebo)
    assert not np.array_equal(encode(obs, True)[1], encode(altered, True, tracker=view)[1])
    assert max(view.last_event_time.values()) < obs["time"]
    assert all(tr.eta[b] == view.eta[b] for b in tr.by_line[obs["line"]])
    # At an exact donor departure tick the previous departure is still
    # visible. Only the following decision tick may see this departure.
    rival = ("B" if obs["line"][0] == "A" else "A") + obs["line"][1:]
    offset = tr.origin - donor.origin
    assert offset != 0
    key = rival, 2
    earlier, departure = donor.departures[key][2:4]
    _, at = donor(dict(obs, time=departure + offset), tr)
    _, after = donor(dict(obs, time=departure + offset + 1), tr)
    assert at.last[key] == earlier + offset
    assert after.last[key] == departure + offset
    assert sum(2 in at.eta[b] for b in tr.by_line[rival]) == 1 + sum(
        2 in after.eta[b] for b in tr.by_line[rival])


@pytest.mark.parametrize("day, donor_day, cell", (
    (12001, 12901, p.HIGHLIGHTS[0]),
    (12101, 12905, p.HIGHLIGHTS[1]),
))
def test_own_tokens_are_byte_identical_across_live_shuffle_and_restricted(day, donor_day, cell):
    assert (K_OWN, K_RIVAL) == (4, 4)
    sim = FastSimulator(p.make_tape(day, cell), forecast_mode="link_one")
    encode = Encoder(sim.tracker)
    donor = op.record_donor(donor_day, cell)
    occupancy = set()
    rival_changed = False

    def own_signature(row):
        vehicles, valid = row[1:3]
        # Find own tokens by their line flag across all slots, including duplicates.
        own = Counter(v.tobytes() for v in vehicles[valid & (vehicles[:, 2] == 0)])
        assert not vehicles[:K_OWN, 2].any()
        assert np.array_equal(vehicles[K_OWN:, 2], valid[K_OWN:])
        return vehicles[:K_OWN].tobytes(), valid[:K_OWN].tobytes(), own

    # Freeze the recipient trajectory under own_skip6 for all three views.
    while True:
        obs = sim.next_decision()
        if obs is None:
            break
        if obs["stop_index"] in p.CONTROL_STOPS:
            altered, view = donor(obs, sim.tracker)
            live = encode(obs, True)
            placebo = encode(altered, True, tracker=view)
            restricted = encode(obs, False)
            assert own_signature(live) == own_signature(placebo) == own_signature(restricted)
            occupancy.add(live[2][:K_OWN].sum())
            rival_changed |= not np.array_equal(live[1][K_OWN:], placebo[1][K_OWN:])
        sim.apply_hold(p.own_skip6(obs))
    assert occupancy == {1, 2, 3, 4}
    assert rival_changed


def test_restricted_actor_never_calls_donor():
    def trap(obs, tracker):
        pytest.fail("Restricted actor invoked a rival-day donor")

    sim = _sim()
    actor = Actor(sim.tracker, ResidualQ(), live=False, donor=trap)
    obs = _decision(sim, after=3000)
    assert actor(obs) in p.menu(obs)
    assert obs["line"][-2:] in actor.first

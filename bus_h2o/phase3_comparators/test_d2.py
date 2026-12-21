"""Hand-computed service-clock examples for the five D2 holding laws."""

from types import SimpleNamespace

import pytest

from bus_h2o.network_b.manifest import NetworkBConfig
from bus_h2o.network_b_pilot1c.protocol import project

from . import d2_classical as d2


@pytest.fixture
def tracker():
    return SimpleNamespace(
        config=NetworkBConfig(flexible_share=.6), forecast_mode="link_one", cross=True,
        local_rates=(.02, .03, .05, 0.), dwell=(10,) * 10,
        by_line={"A_EB": ("focal", "next"), "B_EB": ("other",)},
        last={("A_EB", 3): 300, ("B_EB", 3): 404, ("A_EB", 6): 339},
        eta={"focal": {3: 564, 6: 689}, "next": {3: 944, 6: 1059}, "other": {3: 764}},
    )


@pytest.fixture
def obs():
    return dict(control=True, stop_index=3, bus_id="focal", line="A_EB", time=500,
                headway_s=360, forward_headway=320, backward_headway=380, onboard=4,
                g_minus=160, g_plus=200)


def check_command(name, parameter, tracker, obs, expected):
    fit = {"selected": {name: parameter}}
    raw = d2.make_policy(name + "_continuous", tracker, fit)
    primary = d2.make_policy(name, tracker, fit)
    assert raw(obs) == pytest.approx(expected)
    assert primary(obs) == project(obs, expected)
    assert raw(dict(obs, stop_index=6)) == primary(dict(obs, stop_index=6)) == 0


def test_daganzo_2009_forward_feedback(tracker, obs):
    # 39 s shortfall at a 0.5 gain plus 0.025 nominal boarding time per second.
    check_command("Daganzo_2009", .5, tracker, dict(obs, forward_headway=321), 20.475)


def test_bartholdi_eisenstein_2012_backward_only(tracker, obs):
    check_command("Bartholdi_Eisenstein_2012", .025, tracker, obs, 9.5)
    check_command("Bartholdi_Eisenstein_2012", .025, tracker, dict(obs, backward_headway=None), 0)


def test_laskaris_2018_merge_and_joint_trunk(tracker, obs):
    # Projected first common departure 564, bracketing times 404 and 764.
    # 0.4 * 30 + 1.6 * 20 - 4 / (4 * .05) = 24. The branch g values are irrelevant.
    branch = dict(obs, stop_index=2, g_minus=1, g_plus=1)
    check_command("Laskaris_2018_merge", 2., tracker, branch, 24)
    check_command("Laskaris_2018_merge", 2., tracker, obs, 10)
    tracker.eta["other"][3] = 684
    check_command("Laskaris_2018_merge", 2., tracker, branch, 0)


def test_laskaris_2021_joint_own_and_split(tracker, obs):
    # 13/12 * 20 + 7/12 * 30 + 1/3 * 10 - 4 / (4 * .08) = 30.
    check_command("Laskaris_2021_diverge", .5, tracker, obs, 30)


def test_heterogeneous_2025_strengths_and_load(tracker, obs):
    # Stop 3 has unit gain. Expected demand masses are 7.2 own and 10.8 joint.
    strengths = (.25, 1., .5, .25)
    check_command("Heterogeneous_2025", strengths, tracker, obs, 504 / 22)
    check_command("Heterogeneous_2025", strengths, tracker, dict(obs, onboard=18), 14)


def test_training_guard_and_tracker_mode(tracker):
    with pytest.raises(ValueError):
        d2._training_day(d2.OFFLINE_P3[0][::-1])
    tracker.forecast_mode = "launch"
    with pytest.raises(ValueError):
        d2.make_policy("Laskaris_2018_merge", tracker, {})

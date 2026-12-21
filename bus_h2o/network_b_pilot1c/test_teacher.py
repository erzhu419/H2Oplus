"""Check both search teachers independently against the same physical training tape."""

import numpy as np
import pytest

from bus_h2o.network_b.fast_sim import FastSimulator
from . import offline_data
from .opponents import make_policy
from .protocol import CONTROL_STOPS, OFFLINE, make_tape


def test_reject_misallocated_archive_cell():
    with pytest.raises(ValueError, match="assigned offline"):
        offline_data._archive_day((OFFLINE[0][0], OFFLINE[1][1], 42, None))


def test_teacher_archives_match_both_costs_and_command_traces(tmp_path, monkeypatch):
    day, cell = OFFLINE[0]
    tape = make_tape(day, cell)
    monkeypatch.setattr(offline_data, "OFFLINE", ((day, cell),))
    monkeypatch.setattr(offline_data, "ARTIFACTS", tmp_path)
    prices = dict(matched=0.25, grid=[0.25], costs={})
    expected = {}
    for channel in ("L", "L0"):
        sim = FastSimulator(tape, forecast_mode="link_one")
        result = sim.run(make_policy(channel + "_MPC_matched", sim.tracker, prices))
        prices["costs"][channel] = [result["Y_core"]]
        expected[channel] = result

    _, _, records = offline_data.archives(prices, workers=1)
    for label, channel in (("teacher", "L"), ("teacher_L0", "L0")):
        record = records[label]
        assert record["teacher_arm"] == channel + "_MPC_matched"
        assert record["Y_core"] == expected[channel]["Y_core"]
        assert record["days_Y_core"] == [dict(day=day, Y_core=record["Y_core"])]
        pair = offline_data.load_archive(tmp_path / (label + ".npz"))
        assert sum(t.n_core for t in pair) == expected[channel]["N_core"]
        for trajectory in pair:
            holds = [v["hold"] for v in expected[channel]["log"]
                     if v["line"].endswith(trajectory.direction) and v["stop_index"] in CONTROL_STOPS]
            actual = [obs[channel == "L"][-2][a]
                      for obs, a in zip(trajectory.observations, trajectory.actions)]
            np.testing.assert_array_equal(actual, holds)
            np.testing.assert_array_equal(trajectory.probs, np.eye(7)[trajectory.actions])
    assert records["teacher"]["sha256"] != records["teacher_L0"]["sha256"]

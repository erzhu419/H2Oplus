"""Negative controls for the independent paired-branch simulator RL audit."""

from itertools import product

import numpy as np
import pytest

from .protocol import ONLINE, make_tape, menu
from .verify_ledgers import _fork_arrays, _fork_day


def test_fork_audit_checks_raw_reference_and_exact_branch_bus_hours():
    n = 8 * 64
    holds = np.tile([0, 15, 30, 45, 60, -1, -1], (n, 1))
    valid = holds >= 0
    prefix = np.arange(n)
    seconds = (3601 + holds) * valid
    hours = (seconds + prefix[:, None]) / 3600
    delta = np.zeros((n, 7, 4))
    delta[:, 1, :2] = [-1., 3.]
    delta[:, 2, 0] = .25
    delta[..., 3] = (hours - hours[:, :1]) * valid
    data = dict(day=np.full(n, ONLINE[0][0]), time=prefix, direction=np.full(n, "EB"),
                stop=np.full(n, 2), slot=np.zeros(n), live=np.zeros(n, bool), menu=holds,
                ref=np.zeros(n, int), command=np.zeros(n, int), bg_ratio=np.full(n, .5),
                prefix_vehicle_seconds=prefix, vehicle_seconds=seconds,
                decision_steps=valid.astype(int), delta=delta)
    raw = _fork_arrays(data, "ArchB_L0", 1)
    np.testing.assert_array_equal(raw[:, 0], np.tile([0., .5, .25, 0., 0.], n))
    assert delta[0, 1, 0] == -1.
    for index in ((0, 0, 0), (1, 1, 3)):
        value = delta[index]
        delta[index] = np.nextafter(value, np.inf)
        with pytest.raises(AssertionError):
            _fork_arrays(data, "ArchB_L0", 1)
        delta[index] = value


def test_fork_day_checks_directional_ratio_coverage_and_base_seconds():
    day, cell = ONLINE[0]
    tape = make_tape(day, cell)
    cfg = tape.config
    coverage = list(product(("EB", "WB"), (2, 3, 4, 5), range(8)))
    directions, stops, slots = map(np.array, zip(*coverage))
    ratios = {}
    for d in ("EB", "WB"):
        people = [p for p in tape.passengers if p.eligible_lines[0].endswith(d)]
        core = sum(p.cohort_tag == "core" for p in people)
        ratios[d] = (len(people) - core) / core
    times = cfg.warmup_seconds + slots * 900 + 300
    holds = np.full((64, 7), -1)
    for i, (stop, t) in enumerate(zip(stops, times)):
        actions = menu(dict(control=True, stop_index=stop, time=t, headway_s=cfg.headway_s,
                            forward_headway=None, backward_headway=None))
        holds[i, :len(actions)] = actions
    valid = holds >= 0
    data = dict(day=np.full(64, day), direction=directions, stop=stops, slot=slots, time=times,
                bg_ratio=np.array([ratios[d] for d in directions]), menu=holds, ref=np.zeros(64, int),
                live=np.zeros(64, bool), command=np.zeros(64, int), prefix_vehicle_seconds=np.full(64, 100),
                vehicle_seconds=valid * 200, decision_steps=valid.astype(int))
    record = dict(day=day, cell=cell, manifest_sha256=tape.sha256, base_episodes=1,
                  direction_vehicle_seconds=dict(EB=300, WB=300), base_vehicle_seconds=600,
                  base_decision_steps=sum(len(t.stops)-1 for t in tape.trips),
                  fork_states=64, live_states=0, suffixes=valid.sum(),
                  suffix_vehicle_seconds=200*valid.sum(), suffix_decision_steps=valid.sum(),
                  equivalent_episodes=1 + 200*valid.sum()/600)
    _fork_day(data, day, cell, record)
    for key in ("bg_ratio", "prefix_vehicle_seconds", "slot"):
        altered = dict(data)
        altered[key] = data[key].copy()
        altered[key][0] += 1
        with pytest.raises(AssertionError):
            _fork_day(altered, day, cell, record)

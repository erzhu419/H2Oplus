"""Check agreement between the physical headway baseline and its screen adapter."""

from types import SimpleNamespace

import pytest

from bus_h2o.route_a.baseline_contract import compute_uncompressed_h_H
from bus_h2o.route_a.fleet_blocks import CausalResourceMask
from bus_h2o.route_a_control_screen.run_changsha_screen import base


@pytest.mark.parametrize("front,back,expected", [
    (True, True, 2**-21), (True, False, 0.), (False, True, 60.), (False, False, 0.),
])
def test_uncompressed_baseline_precedes_actuator_rounding(front, back, expected):
    # Unequal scheduled gaps, both observed ratios above the encoder cutoff.
    bus = SimpleNamespace(forward_headway=1800., target_forward_headway=180.,
                          backward_headway=1920. + 2**-20, target_backward_headway=300.,
                          forward_bus_present=front, backward_bus_present=back)
    assert base(bus) == expected
    mask = CausalResourceMask(1)
    assert mask.project("trip", base(bus), base(bus)) == min(expected, 1.)
    assert mask.spent["trip"] == int(expected > 0)


def test_absent_headways_never_enter_arithmetic():
    absent = float("nan")
    assert compute_uncompressed_h_H(absent, absent, False, 810, 720, True) == 45
    with pytest.raises(ValueError, match="physical headway"):
        compute_uncompressed_h_H(absent, 720, True, 810, 720, True)

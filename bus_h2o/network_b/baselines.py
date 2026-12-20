"""Holding rules in seconds. Lower generalized passenger cost is better."""

from __future__ import annotations

import math


def checked_hold(value):
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 60:
        raise ValueError(f"hold outside [0, 60] seconds: {value}")
    return value


def _clip(value, upper=60.0):
    return max(0.0, min(upper, value))


def zero_policy(obs):
    return 0.0


def own_line_h_H(obs):
    """Use only the focal service's forward (leader) and backward gaps."""
    if not obs["control"]:
        return 0.0
    h = obs["headway_s"]
    front, back = obs["forward_headway"], obs["backward_headway"]
    forward = front - h if front is not None else 0.0
    backward = back - h if back is not None else 0.0
    return _clip((backward - forward) / 2)


def corridor_merge_pacing(obs, kappa=1.0):
    """The two lines each run at frequency 1/H."""
    if not obs["control"] or obs["g_minus"] is None:
        return 0.0
    return _clip(kappa * obs["headway_s"] / 2 - obs["g_minus"])


def optimal_hold(g_minus, g_plus, n, arrival_rate, w_q=2.0, w_i=1.0):
    """Constrained minimizer of w_q*lambda*(a²+(g_minus-g_plus)*a) + w_i*n*a."""
    if arrival_rate <= 0 or g_minus is None or g_plus is None:
        return 0.0
    return _clip((g_plus - g_minus) / 2 - w_i * n / (2 * w_q * arrival_rate),
                 min(60.0, g_plus))


def analytic_optimal_hold(obs):
    """Use the tracker forecast supplied to the policy at decision time."""
    return optimal_hold(obs["g_minus"], obs["g_plus"], obs["onboard"], obs["arrival_rate"])


def simple_trunk_mpc(obs):
    """Receding horizon over remaining trunk queues with a five-second action grid.

    Forecast a common shift through downstream stops and charge displaced
    flexible boardings up to available seats. L0 imputes the competing bus
    from the periodic phase. Both rates come from the same nominal prior.
    """
    if not obs["downstream_stops"]:
        return 0.0
    front, back = obs["forward_headway"], obs["backward_headway"]
    if front is None or back is None:
        return 0.0
    if not obs["arrival_rate"]:
        gm, gp = front, back
    elif obs["can_use_cross_line"]:
        gm, gp = obs["g_minus"], obs["g_plus"]
    else:
        phase = obs["headway_s"] / 2
        gm, gp = min(front, phase), min(back, phase)
    seats = obs["capacity"] - obs["onboard"]

    def cost(a):
        captive = obs["captive_rate"] * (front + a)
        flexible = obs["arrival_rate"] * (gm + a)
        displaced = max(0, captive + flexible - seats)
        delta = obs["captive_rate"] * (front - back + a) + obs["arrival_rate"] * (gm - gp + a)
        return obs["onboard"] * a + 2 * (a * delta + displaced * max(0, gp - a))

    return float(min(range(0, int(min(60, gp)) + 1, 5), key=cost))


POLICIES = {"zero": zero_policy, "own_line_h_H": own_line_h_H,
            "corridor_merge_pacing": corridor_merge_pacing,
            "analytic_optimal_hold": analytic_optimal_hold}

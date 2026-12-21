"""Locked Pilot 1C day allocation, service configurations and common actuator."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import ceil

from bus_h2o.network_b.baselines import optimal_hold, own_line_h_H
from bus_h2o.network_b.manifest import NetworkBConfig
from bus_h2o.route_a_control_screen.run_network_b_screen import (
    FEEDER_PHASE, GRID, stochastic_manifest,
)

CLOSED_DEV_SEEDS = (9801, 9802, 9941, 9942, 9943, 9944, 9945, 9946)
OFFLINE_TRAIN_SEEDS = tuple(range(11001, 11049))
ONLINE_TRAIN_SEEDS = tuple(range(11101, 11125))
VAL_SEEDS = tuple(range(11201, 11209))
FRESH_PANEL_A = (12001, 12002, 12003, 12004)
FRESH_PANEL_B = (12101, 12102, 12103, 12104)
PLACEBO_DONOR_SEEDS = tuple(range(12901, 12909))
SEALED_CONFIRM_SEEDS = tuple(range(15001, 15101))


def validate_partitions(*partitions):
    """Reject duplicate days within a partition and between any two partitions."""
    if not partitions:
        partitions = (CLOSED_DEV_SEEDS, OFFLINE_TRAIN_SEEDS, ONLINE_TRAIN_SEEDS,
                      VAL_SEEDS, FRESH_PANEL_A, FRESH_PANEL_B, PLACEBO_DONOR_SEEDS,
                      SEALED_CONFIRM_SEEDS)
    seen = set()
    for days in partitions:
        for day in days:
            if day in seen:
                raise ValueError("overlapping Pilot 1C day partitions")
            seen.add(day)


validate_partitions()
_LEVELS = {360: ("sigma_45", "sigma_75"), 600: ("sigma_75", "sigma_120")}
CELLS = tuple((h, regime, rho, pressure) for h in _LEVELS
              for regime, rho, pressure in product(_LEVELS[h], (0.5, 2.0), (0.6, 1.0)))
HIGHLIGHTS = ((360, "sigma_75", 0.5, 1.0), (600, "sigma_120", 0.5, 1.0))
CONTROL_STOPS = (2, 3, 4, 5)


def _allocate(days):
    # Each four-day batch balances H, rho, pressure and noise. Every eight
    # days cover the H x rho x pressure factorial, alternating noise by pass.
    for k, seed in enumerate(days):
        cycle, position = divmod(k, 8)
        block, h_idx, rho_idx = position // 4, position // 2 % 2, position % 2
        h = (360, 600)[h_idx]
        pressure = (0.6, 1.0)[block ^ h_idx ^ rho_idx]
        regime = _LEVELS[h][(cycle % 2) ^ h_idx ^ rho_idx]
        yield seed, (h, regime, (0.5, 2.0)[rho_idx], pressure)


OFFLINE = tuple(_allocate(OFFLINE_TRAIN_SEEDS))
ONLINE = tuple(_allocate(ONLINE_TRAIN_SEEDS))
VALIDATION = tuple(_allocate(VAL_SEEDS))


@dataclass(frozen=True)
class _PilotConfig(NetworkBConfig):
    """Include physical merge priority explicitly in the pilot manifest hash."""

    native_merge_priority: bool = True


@dataclass(frozen=True)
class _FixedLaneConfig(_PilotConfig):
    """Keep the single-lane trunk in the four-berth, all-captive control."""

    independent_lanes: bool = False


def validate_seed(seed):
    validate_partitions()
    if seed not in (OFFLINE_TRAIN_SEEDS + ONLINE_TRAIN_SEEDS + VAL_SEEDS
                    + FRESH_PANEL_A + FRESH_PANEL_B + PLACEBO_DONOR_SEEDS):
        raise ValueError("unauthorized Pilot 1C traffic day")


def make_tape(seed, cell, *, layout="coupled", signals=False):
    """Create a recurring tape only for authorized pilot days and service cells."""
    validate_seed(seed)
    if tuple(cell) not in CELLS or layout not in ("coupled", "fixed", "split"):
        raise ValueError("unknown Pilot 1C cell or layout")
    h, regime, rho, pressure = cell
    config = _FixedLaneConfig if layout == "fixed" else _PilotConfig
    cfg = config(seed=seed, headway_s=h, rho=rho, pressure_multiplier=pressure,
                 flexible_share=0.7 if layout == "coupled" else 0.0,
                 generous_berth=layout != "coupled", signals=signals)
    return stochastic_manifest(cfg, int(regime.split("_")[1]))


def own_skip6(obs):
    """Project the own-line reference onto the integer actuator clock."""
    if obs["stop_index"] not in CONTROL_STOPS:
        return 0
    return ceil(own_line_h_H(obs))


def feeder_phase(obs):
    """Seconds until the next scheduled pulse can board on the service clock."""
    h = obs["headway_s"]
    return (FEEDER_PHASE * h - obs["time"]) % h + 1


def feeder_action(obs):
    if obs["stop_index"] == 4:
        phase = feeder_phase(obs)
        if 0 < phase <= 60:
            return ceil(phase)
    return None


def menu(obs):
    if obs["stop_index"] not in CONTROL_STOPS:
        return (0,)
    return tuple(sorted({*GRID, own_skip6(obs), feeder_action(obs) or 0}))


def project(obs, command):
    """Round upward to an executable second and choose the nearest feasible hold."""
    return min(menu(obs), key=lambda a: abs(a - ceil(command)))


def analytic_own(obs):
    """Restricted single-line approximation, assigning half the flexible flow."""
    rate = obs["captive_rate"] + obs["arrival_rate"] / 2
    return project(obs, optimal_hold(obs["forward_headway"], obs["backward_headway"],
                                     obs["onboard"], rate))

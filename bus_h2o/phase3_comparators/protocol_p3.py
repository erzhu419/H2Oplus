"""Authorized traffic partitions, fixed cell allocation and physical layouts."""

from itertools import combinations
from pathlib import Path

from bus_h2o.network_b_pilot1c import protocol as pilot
from bus_h2o.route_a_control_screen.run_network_b_screen import stochastic_manifest

ARTIFACTS = Path(__file__).with_name("diagnostics") / "artifacts"
CELLS, STRESS = pilot.CELLS, pilot.HIGHLIGHTS
OFFLINE_P3, ONLINE_P3 = pilot.OFFLINE, pilot.ONLINE
VAL_P3 = tuple((11301 + i, cell) for i, cell in enumerate(CELLS * 2))
FRESH_DEV_BLOCK_1 = tuple(range(13001, 13009))
FRESH_DEV_BLOCK_2 = tuple(range(13009, 13017))
FRESH_DEV_P3 = FRESH_DEV_BLOCK_1 + FRESH_DEV_BLOCK_2
DONOR_P3 = tuple(range(13901, 13917))
SEALED_CONFIRM = tuple(range(15001, 15101))
PARTITIONS = dict(historical=pilot.CLOSED_DEV_SEEDS, offline=pilot.OFFLINE_TRAIN_SEEDS,
                  online=pilot.ONLINE_TRAIN_SEEDS, pilot_val=pilot.VAL_SEEDS,
                  pilot_a=pilot.FRESH_PANEL_A, pilot_b=pilot.FRESH_PANEL_B,
                  pilot_donor=pilot.PLACEBO_DONOR_SEEDS, validation=tuple(d for d, _ in VAL_P3),
                  fresh=FRESH_DEV_P3, donor=DONOR_P3, sealed=SEALED_CONFIRM)
LAYOUTS = {"coupled": (.7, 1), "flex_four": (.7, 4), "captive_one": (0., 1),
           "captive_four": (0., 4), "split_lanes": (0., 4)}
ASSIGNED = dict(OFFLINE_P3 + ONLINE_P3 + VAL_P3)


def validate_partitions():
    pilot.validate_partitions(*PARTITIONS.values())
    assert len(PARTITIONS) == 11
    for a, b in combinations(PARTITIONS.values(), 2):
        assert set(a).isdisjoint(b)
    assert set(FRESH_DEV_BLOCK_1).isdisjoint(FRESH_DEV_BLOCK_2)
    assert len(set(CELLS)) == 16 and set(STRESS) <= set(CELLS)
    for start in (0, 16):
        assert {c for _, c in VAL_P3[start:start+16]} == set(CELLS)


validate_partitions()


def make_tape_p3(seed, cell, *, layout="coupled"):
    """Deny unknown or closed days and unauthorized training day/cell combinations."""
    if type(seed) is not int or seed in SEALED_CONFIRM:
        raise ValueError("sealed or invalid traffic day")
    if seed not in ASSIGNED and seed not in FRESH_DEV_P3 + DONOR_P3:
        raise ValueError("unauthorized Phase 3 day")
    cell = tuple(cell)
    if cell not in CELLS or ASSIGNED.get(seed, cell) != cell or layout not in LAYOUTS:
        raise ValueError("invalid Phase 3 assignment")
    h, regime, rho, pressure = cell
    share, berths = LAYOUTS[layout]
    config = pilot._FixedLaneConfig if layout == "captive_four" else pilot._PilotConfig
    cfg = config(seed=seed, headway_s=h, rho=rho, pressure_multiplier=pressure,
                 flexible_share=share, generous_berth=berths == 4)
    assert cfg.native_merge_priority and cfg.independent_lanes == (layout == "split_lanes")
    return stochastic_manifest(cfg, int(regime.split("_")[1]))

"""Phase 4 assignments. Registration does not grant access to historical days."""

from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from bus_h2o.network_b_pilot1c import protocol as pilot
from bus_h2o.phase3_comparators import protocol_p3 as p3

DIAGNOSTICS = Path(__file__).with_name("diagnostics")
ARTIFACTS = DIAGNOSTICS / "artifacts"
TRAINING = Path("bus_h2o/network_b_pilot1c/diagnostics/artifacts/training.json")
SEEDS = (42, 43, 44)
CELLS = pilot.CELLS
CLOSED_DEV = pilot.CLOSED_DEV_SEEDS
OFFLINE = pilot.OFFLINE_TRAIN_SEEDS
ONLINE = pilot.ONLINE_TRAIN_SEEDS
PILOT_VAL = pilot.VAL_SEEDS
PANEL_A, PANEL_B = pilot.FRESH_PANEL_A, pilot.FRESH_PANEL_B
PILOT_DONORS = pilot.PLACEBO_DONOR_SEEDS
VAL_P3 = tuple(day for day, _ in p3.VAL_P3)
MARL_EXTRA_TRAIN = tuple(range(11401, 11569))
FRESH_DEV_P3, DONOR_P3 = p3.FRESH_DEV_P3, p3.DONOR_P3
SEALED_CONFIRM = p3.SEALED_CONFIRM
FRESH_DEV_P4_BLOCK_1 = tuple(range(14001, 14009))
FRESH_DEV_P4_BLOCK_2 = tuple(range(14009, 14017))
FRESH_DEV_P4 = FRESH_DEV_P4_BLOCK_1 + FRESH_DEV_P4_BLOCK_2
DONOR_P4 = tuple(range(14901, 14917))
VAL_P4 = tuple(range(14301, 14333))
VAL_ALLOCATION = tuple(zip(VAL_P4, CELLS * 2))
VAL_SHA256 = "d0ac4383762a1346ea6574b02f5ad326d9ff2a2692e489ecc43468ef75fee7d3"
ASSIGNED = dict(pilot.OFFLINE + VAL_ALLOCATION)

PARTITIONS = dict(CLOSED_DEV=CLOSED_DEV, OFFLINE=OFFLINE, ONLINE=ONLINE, PILOT_VAL=PILOT_VAL,
                  PANEL_A=PANEL_A, PANEL_B=PANEL_B, PILOT_DONORS=PILOT_DONORS, VAL_P3=VAL_P3,
                  MARL_EXTRA_TRAIN=MARL_EXTRA_TRAIN, FRESH_DEV_P3=FRESH_DEV_P3, DONOR_P3=DONOR_P3,
                  SEALED_CONFIRM=SEALED_CONFIRM, FRESH_DEV_P4=FRESH_DEV_P4,
                  DONOR_P4=DONOR_P4, VAL_P4=VAL_P4)
NOISE = {180: (0, 22.5, 36), 360: (0, 45, 72, 75), 600: (0, 75, 120)}
LAYOUTS = tuple(product((0., .35, .7), (1, 2, 4)))
PANEL_4A = tuple(product(NOISE, (.5, 2., 5.), (.6, 1., 1.15, 1.4)))
PANEL_4B = tuple((f, b, p) for f, b in LAYOUTS for p in (.6, .85, 1., 1.15))


def validate_partitions_p4(*partitions):
    pilot.validate_partitions(*(partitions or PARTITIONS.values()))
    digest = sha256(json.dumps(VAL_ALLOCATION, separators=(",", ":")).encode()).hexdigest()
    if (len(PARTITIONS) != 15 or digest != VAL_SHA256 or len(set(CELLS)) != 16
            or VAL_ALLOCATION != tuple(zip(VAL_P4, CELLS * 2))
            or ASSIGNED != dict(pilot.OFFLINE + VAL_ALLOCATION)
            or FRESH_DEV_P4 != FRESH_DEV_P4_BLOCK_1 + FRESH_DEV_P4_BLOCK_2):
        raise ValueError("invalid Phase 4 registry or validation allocation")


validate_partitions_p4()


def authorize(day, cell=None):
    validate_partitions_p4()
    if (type(day) is not int or day in SEALED_CONFIRM + FRESH_DEV_P3 + DONOR_P3
            or day not in OFFLINE + VAL_P4 + FRESH_DEV_P4 + DONOR_P4):
        raise ValueError("unauthorized Phase 4 day")
    if day in ASSIGNED and (cell is None or tuple(cell) != ASSIGNED[day]):
        raise ValueError("unassigned training or validation cell")


def make_tape_p4(day, cell, **options):
    """Use (headway, sigma or 'sigma_N', rho, pressure) for every tape."""
    authorize(day, cell)
    from .physics import generate
    return generate(day, tuple(cell), **options)

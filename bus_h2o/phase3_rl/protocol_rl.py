"""Immutable Phase 3 day assignments and the shared causal simulator contract."""

from collections import Counter
from functools import cached_property, lru_cache

from bus_h2o.network_b.fast_sim import FastSimulator
from bus_h2o.network_b.manifest import NetworkBManifest
from bus_h2o.network_b_pilot1c import protocol as pilot
from bus_h2o.network_b_pilot1c.accounting import AccountingSimulator as PilotAccounting
from bus_h2o.network_b_pilot1c.protocol import (
    CELLS, CONTROL_STOPS, FRESH_PANEL_A, HIGHLIGHTS, OFFLINE, ONLINE, menu,
)

SEEDS = (42, 43, 44)
FRESH_DEV_BLOCK_1 = tuple(range(13001, 13009))
FRESH_DEV_BLOCK_2 = tuple(range(13009, 13017))
FRESH_DEV_P3 = FRESH_DEV_BLOCK_1 + FRESH_DEV_BLOCK_2
SEALED_CONFIRM = pilot.SEALED_CONFIRM_SEEDS
VAL_P3 = tuple(pilot._allocate(range(11301, 11333)))
# Continue the allocation cycle after the first 72 days. The extra half-cycle
# complements the last eight online cells, yielding exactly 15 of every cell.
MARL_EXTRA_TRAIN = tuple(pilot._allocate(range(11401 - 8, 11569)))[8:]
PARTITIONS = {
    "CLOSED_DEV": pilot.CLOSED_DEV_SEEDS,
    "OFFLINE": pilot.OFFLINE_TRAIN_SEEDS,
    "ONLINE": pilot.ONLINE_TRAIN_SEEDS,
    "VAL_1C": pilot.VAL_SEEDS,
    "PANEL_A": FRESH_PANEL_A,
    "PANEL_B": pilot.FRESH_PANEL_B,
    "PLACEBO_DONOR": pilot.PLACEBO_DONOR_SEEDS,
    "MARL_EXTRA_TRAIN": tuple(day for day, _ in MARL_EXTRA_TRAIN),
    "VAL_P3": tuple(day for day, _ in VAL_P3),
    "FRESH_DEV_BLOCK_1": FRESH_DEV_BLOCK_1,
    "FRESH_DEV_BLOCK_2": FRESH_DEV_BLOCK_2,
    "SEALED_CONFIRM": SEALED_CONFIRM,
}


def validate_partitions(*partitions):
    pilot.validate_partitions(*(partitions or PARTITIONS.values()))
    if len(PARTITIONS) != 12 or SEALED_CONFIRM != tuple(range(15001, 15101)):
        raise ValueError("Unexpected day partitions")
    for rows, n in ((VAL_P3, 2), (OFFLINE + ONLINE + MARL_EXTRA_TRAIN, 15)):
        if Counter(cell for _, cell in rows) != {cell: n for cell in CELLS}:
            raise ValueError("Unbalanced allocation")


validate_partitions()
_ASSIGNED = dict(OFFLINE + ONLINE + MARL_EXTRA_TRAIN + VAL_P3)


def validate_seed(day):
    if (day in SEALED_CONFIRM or day not in _ASSIGNED
            and day not in FRESH_DEV_P3 + FRESH_PANEL_A):
        raise ValueError("Unauthorized Phase 3 day")


class _Tape(NetworkBManifest):
    """Avoid serializing the same immutable passenger tape for every controller."""

    @cached_property
    def sha256(self):
        return super().sha256


@lru_cache(maxsize=40)
def make_tape(day, cell):
    """Construct only assigned tapes. Manifests are immutable across policies."""
    validate_seed(day)
    if cell not in CELLS or _ASSIGNED.get(day, cell) != cell:
        raise ValueError("Unauthorized day-cell pair")
    h, regime, rho, pressure = cell
    cfg = pilot._PilotConfig(seed=day, headway_s=h, rho=rho, pressure_multiplier=pressure,
                             flexible_share=.7, generous_berth=False, signals=False,
                             native_merge_priority=True)
    base = pilot.stochastic_manifest(cfg, int(regime.split("_")[1]))
    return _Tape(cfg, base.trips, base.passengers)


class AccountingSimulator(PilotAccounting):
    """Apply the Phase 3 allowlist and reuse the full pilot interval ledger."""

    def __init__(self, manifest):
        validate_seed(manifest.config.seed)
        if not manifest.config.native_merge_priority:
            raise ValueError("Native merge priority required")
        self.retired_at = {}
        FastSimulator.__init__(self, manifest, forecast_mode="link_one")

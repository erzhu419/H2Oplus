"""Regression tests for the Phase 3 audit adapters."""

import json

import pytest

from bus_h2o.network_b_pilot1c.trainer import ARTIFACTS
from .audits import audit_day, exact_parity, parity
from .common import setup
from .protocol_rl import FRESH_DEV_BLOCK_2, FRESH_PANEL_A, HIGHLIGHTS


def test_paired_audit_reproduces_frozen_pilot_rows():
    """Compare both starts and all 16 forks, including times and raw outcomes."""
    setup(42)
    day, cell = FRESH_PANEL_A[0], HIGHLIGHTS[1]
    stored = json.loads((ARTIFACTS / "evaluation_42.json").read_text())["audit"]
    starts, rows, resources = audit_day("RL1_hybrid", 42, day, cell)
    assert (len(starts), len(rows)) == (2, 16)
    for field, raw in (("critic_rows", starts), ("fork_rows", rows)):
        expected = [r for r in stored[field] if r["day"] == day and tuple(r["cell"]) == cell]
        assert json.loads(json.dumps(raw, allow_nan=False)) == expected
    for key in ("decisions", "vehicle_seconds"):
        totals = [resources[f"{stage}_{key}"] for stage in ("base", "prefix", "suffix")]
        assert min(totals) > 0 and sum(totals) == resources[key]


def test_audits_reject_unassigned_evaluation_days():
    with pytest.raises(ValueError, match="Unassigned paired audit"):
        audit_day("RL1_hybrid", 42, FRESH_DEV_BLOCK_2[0], HIGHLIGHTS[0])
    with pytest.raises(ValueError, match="Unassigned native transfer"):
        parity("ArchA_intercept_L1", FRESH_PANEL_A[0], HIGHLIGHTS[0])


def test_exact_parity_rechecks_raw_evidence_even_with_a_cached_pass():
    metrics = dict(Y_core=700., manifest_sha256="manifest")
    trial = dict(seed=42, version="SUMO 1.25.0", libsumo_as_traci="1", forecast="link_one",
                 fast=metrics, sumo=metrics.copy(), **metrics,
                 expected_visits=10, stop_visits=10, expected_passengers=50,
                 passenger_ids_reconciled=50, fast_passenger_sha256="ledger",
                 sumo_passenger_sha256="ledger", vehicle_seconds=600,
                 fast_vehicle_seconds=600, decisions=4, fast_decisions=4,
                 premature_departures=0, fast_premature_departures=0,
                 missed_alightings=0, teleports=0, warnings=0, different_metrics=[],
                 different_visits=0, different_passengers=0, delta_Y_core=0., exact=True)
    assert exact_parity(trial)
    changes = dict(version="SUMO 1.24.0", libsumo_as_traci="0", forecast="launch",
                   different_visits=1, different_passengers=1, delta_Y_core=1e-12,
                   stop_visits=9, passenger_ids_reconciled=49, sumo_passenger_sha256="other",
                   sumo=dict(metrics, Y_core=700.1), fast_decisions=3, warnings=1)
    for field, value in changes.items():
        assert not exact_parity(dict(trial, **{field: value})), field

"""Fail-closed reconciliation of the native sentinel matrix."""

import pytest

from .native import JOBS, _summary


def _fixture():
    return [dict(day=d, cell=c, arm=arm, version="SUMO 1.25.0", forecast="link_one",
                 premature_departures=0, missed_alightings=0, teleports=0, warnings=0,
                 fast_premature_departures=0, different_visits=0, different_passengers=0,
                 stop_visits=10, passenger_ids_reconciled=25, different_metrics=[],
                 fast_passenger_sha256="a", sumo_passenger_sha256="a",
                 fast={"Y_all": 1.}, sumo={"Y_all": 1.}, delta_Y_core=0)
            for d, c, arm in JOBS]


def test_native_requires_full_locked_matrix_once():
    rows = _fixture()
    summary = _summary(rows)
    assert summary["passed"] and summary["exact_episodes"] == 32
    assert not _summary(rows[:-1])["passed"]
    assert not _summary(rows[:-1] + [rows[0]])["passed"]


@pytest.mark.parametrize("change", (
    {"version": "SUMO 1.24.0"}, {"forecast": "launch"}, {"different_visits": 1},
    {"different_passengers": 1}, {"fast_passenger_sha256": "b"}, {"warnings": 1},
    {"sumo": {"Y_all": 1.001}}, {"delta_Y_core": 1e-12}, {"premature_departures": 1},
))
def test_native_no_tolerance_for_parity_drift(change):
    rows = _fixture()
    rows[0].update(change)
    assert not _summary(rows)["passed"]

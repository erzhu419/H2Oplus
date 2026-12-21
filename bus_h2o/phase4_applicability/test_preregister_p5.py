"""Check the archived planning inputs and the one-time Phase 5 lock transition."""

import json
from math import sqrt

import pytest
from scipy.stats import chi2

from . import preregister_p5 as p5


def test_full_precision_planning_from_published_ledger():
    spec = p5.build("2026-12-21T00:00:00+00:00")
    assert spec["status"] == "SEALED_HOLD"
    assert spec["authorized"] is spec["authorization"] is False
    assert spec["supersedes_contract_sha256"] == (
        "05d9b16406632ee81903504fa57fa891e9fe8e7a1b647fd0d01ff9bfb291f990")
    power = spec["power"]
    source = power["phase3_ledger"]
    assert p5.file_sha(p5.ROOT / source["path"]) == source["sha256"]
    assert source["days"] == 16 and source["fit_seeds"] == [42, 43, 44]
    # Reference statistics from the Tier-W integer-ledger reconstruction.
    assert [row["phase3_day_sd"] for row in spec["primary"]["tests"]] == [
        0.7242315454416925, 0.7778214611316469, 0.3411258272388937,
        1.0894024576885808, 2.4420491911906677, 1.33402566971876, 1.7382816303955357]
    assert power["sd_multipliers"] == dict(
        plugin=1., k_16=sqrt(15 / chi2.ppf(.05, 15)), k_8=sqrt(7 / chi2.ppf(.05, 7)))
    for name, limits in (("plugin", (98.45958447345036, 98.96230399086357)),
                         ("k_16", (70.1887408392098, 84.43897220029845)),
                         ("k_8", (24.959666936814163, 66.18428243901387))):
        assert power["joint_bounds_pct"][name] == pytest.approx(limits, abs=1e-9, rel=0)


def test_changed_planning_archive_rejected(monkeypatch):
    monkeypatch.setattr(p5, "PLANNING_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="planning report digest"):
        p5.phase3_daily_sds()


def test_supersession_requires_exact_prior_digest(monkeypatch, tmp_path):
    path = tmp_path / "contract.json"
    path.write_bytes(b'{"status": "SEALED_HOLD"}')
    monkeypatch.setattr(p5, "DEST", path)
    monkeypatch.setattr(p5, "check_archives", lambda: None)
    previous = p5.file_sha(path)
    with pytest.raises(ValueError, match="historical contract"):
        p5.write(supersede=True)
    assert p5.file_sha(path) == previous
    monkeypatch.setattr(p5, "SUPERSEDES", previous)
    updated = p5.write(supersede=True)
    assert json.loads(path.read_bytes())["supersedes_contract_sha256"] == previous
    assert p5.write() == updated
    with pytest.raises(ValueError, match="historical contract"):
        p5.write(supersede=True)
    assert p5.file_sha(path) == updated

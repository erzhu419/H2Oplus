"""Stage 4.1 reproducibility and timing isolation."""

from copy import deepcopy
import json

import pytest

from . import audit, report


def test_runtime_separation():
    sample = dict(native=dict(workers=2, days=[14001, 14002]),
                  training=dict(workers=8, teacher_s=1., total_s=3., validation_s=1.,
                                fits=[dict(seed=42, train_s=1., selected=1500)]),
                  repeat=dict(workers=6, teacher_s=1., fits=[dict(seed=42, train_s=2.)]))
    original = report.separate_runtime(sample)
    sample["training"]["fits"][0]["train_s"] += .125
    sample["repeat"]["teacher_s"] += .25
    sample["native"]["workers"] = 6
    rerun = report.separate_runtime(sample)
    assert original["scientific_evidence"] == rerun["scientific_evidence"]
    assert original["runtime_metadata"] != rerun["runtime_metadata"]
    assert rerun["runtime_metadata"]["training"]["fits"] == [dict(seed=42, train_s=1.125)]
    assert rerun["scientific_evidence"]["training"]["fits"] == [dict(seed=42, selected=1500)]


def test_released_runtime_and_live_reconciliation():
    base = report.DIAGNOSTICS / "stage41_physics_native_report"
    released = json.loads(base.with_suffix(".json").read_bytes())
    evidence, runtime = released["scientific_evidence"], released["runtime_metadata"]
    assert report.render(released).encode() == base.with_suffix(".md").read_bytes()
    for name in ("training", "repeat"):
        assert all(key not in evidence[name] for key in ("teacher_s", "validation_s", "total_s"))
        assert all("train_s" not in row for row in evidence[name]["fits"])
        assert [f["seed"] for f in runtime[name]["fits"]] == [f["seed"] for f in evidence[name]["fits"]]
    fresh = deepcopy(evidence["native"])
    fresh["workers"] = 6
    audit.verify_native(evidence, fresh)
    fresh["records"][0]["arms"][audit.FROZEN[0]]["different_actions"] += 1
    with pytest.raises(RuntimeError, match="live SUMO"):
        audit.verify_native(evidence, fresh)

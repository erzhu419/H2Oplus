"""Screen coverage, encoder binding, restart integrity and timing."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from bus_h2o.network_b_pilot1c import checks
from . import evaluate as ev


@pytest.mark.parametrize("defect", ["unbound", "encoder", "contract_digest", "training_digest"])
def test_frozen_load_rejects_invalid_binding_before_weights(monkeypatch, defect):
    arm = "RL1_hybrid"
    legacy = dict(prices={}, training=[dict(seed=42, checkpoints={arm: {"file": "unused.pt"}})])
    bound = checks.bind_training(legacy)
    load = Mock(side_effect=AssertionError("Unverified checkpoint load"))
    monkeypatch.setattr(ev.trainer, "_load", load)
    ev.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ev.ARTIFACTS) as folder:
        monkeypatch.setattr(ev.trainer, "ARTIFACTS", Path(folder))
        path = Path(folder) / "training.json"
        ev.write_json(path, bound)
        assert ev.pilot_records() == bound
        # Replace the very same file after a good read to catch stale caches.
        if defect == "unbound":
            bound = legacy
        elif defect == "encoder":
            bound["encoder_contract"]["slots"]["K_RIVAL"] += 1
            # Even an internally consistent manifest must match the live encoder.
            bound["contract_sha256"] = checks._digest(bound["encoder_contract"])
            del bound["training_sha256"]
            bound["training_sha256"] = checks._digest(bound)
        elif defect == "contract_digest":
            bound["contract_sha256"] = "0" * 64
        else:
            bound["training_sha256"] = "0" * 64
        ev.write_json(path, bound)
        with pytest.raises(ValueError, match="encoder contract"):
            ev.load_model(arm, 42)
        with pytest.raises(ValueError, match="encoder contract"):
            ev.panel_manifest({})
        load.assert_not_called()


def test_panel_identity_includes_verified_contract(monkeypatch):
    monkeypatch.setattr(ev, "native_arms", lambda training: ())
    pilot = ev.pilot_records()
    manifest = ev.panel_manifest({})
    assert manifest["contract_sha256"] == pilot["contract_sha256"]
    assert ev._generation(manifest) != ev._generation(dict(manifest, contract_sha256="0" * 64))


def test_frozen_roster_and_task_coverage():
    assert ev.FROZEN["ArchB_drop_L1"] == "ArchB_drop"
    assert len(ev.POLICIES) == 84
    tasks = list(ev.jobs(("ArchA_intercept_L1", ev.NATIVE_D4[0], ev.D3[0])))
    assert len({ev.path_for(fn, args) for fn, args in tasks}) == len(tasks)
    assert sum(fn is ev.parity for fn, _ in tasks) == 12
    assert sum(fn is ev.audit_day for fn, _ in tasks) == 216
    assert sum(fn is ev.latency for fn, _ in tasks) == 84
    for arm, seed in ev.POLICIES:
        days = [args[-1] for fn, args in tasks if fn is ev.trial and args[:2] == (arm, seed)]
        assert tuple(days) == ev.FRESH_DEV_P3 and len(days) * len(ev.CELLS) == 256


def test_cap_reuse_requires_equal_weights_and_dtype(monkeypatch):
    short, long = ev.D3[:2]
    monkeypatch.setattr(ev, "D3", (short, long))
    records = {(arm, seed): dict(checkpoint=f"{seed}_{arm}.pt")
               for arm in ev.D3 for seed in ev.SEEDS}

    def load(path, *, weights_only, map_location):
        assert weights_only and map_location == "cpu"
        x = torch.tensor([1.])
        if path.name == records[long, 43]["checkpoint"]:
            x += 1e-6
        if path.name == records[long, 44]["checkpoint"]:
            x = x.double()
        return {"a": x}

    monkeypatch.setattr(torch, "load", load)
    assert ev._same_caps(records) == {(long, 42): short}


def test_resume_checks_each_result_and_frozen_input(monkeypatch):
    short, long = ev.D3[:2]
    days = (ev.FRESH_DEV_BLOCK_1[0], ev.FRESH_DEV_BLOCK_2[0])
    calls = []

    def trial(arm, seed, day):
        calls.append((arm, seed, day))
        return [dict(day=day, wall_s=1., seconds_core=100)]

    def pool(fn, batches, workers):
        assert workers == 2
        return map(fn, batches)

    manifest = dict(native_arms=[short], prices={"matched": .25}, contract_sha256="a" * 64)
    monkeypatch.setattr(ev, "panel_manifest", lambda training: manifest)
    monkeypatch.setattr(ev, "frozen_records", dict)
    monkeypatch.setattr(ev, "_same_caps", lambda training: {(long, 42): short})
    monkeypatch.setattr(ev, "trial", trial)
    monkeypatch.setattr(ev, "jobs", lambda arms: [(trial, (arm, 42, day))
                                                 for day in days for arm in (short, long)])
    monkeypatch.setattr(ev, "run_pool", pool)
    ev.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ev.ARTIFACTS) as folder:
        monkeypatch.setattr(ev, "PANEL", Path(folder))
        ev.evaluate(workers=2)
        assert calls == [(short, 42, day) for day in days]
        path = ev.path_for(trial, (long, 42, days[0]))
        assert json.loads(path.read_text()) == [
            dict(day=days[0], wall_s=0., seconds_core=100, reused_from=short)]
        calls.clear()
        path.write_text("[]")
        with pytest.raises(ValueError, match="invalid panel result"):
            ev.verify_panel({})
        ev.evaluate(workers=2, resume=True)
        assert calls == [] and json.loads(path.read_text())[0]["seconds_core"] == 100
        manifest["contract_sha256"] = "b" * 64
        with pytest.raises(ValueError, match="Frozen inputs changed"):
            ev.evaluate(workers=2, resume=True)
        manifest["contract_sha256"] = "a" * 64
        manifest["prices"]["matched"] = 1.
        with pytest.raises(ValueError, match="Frozen inputs changed"):
            ev.evaluate(workers=2, resume=True)


def test_latency_excludes_cold_call_and_preserves_raw_ns(monkeypatch):
    sim = SimpleNamespace(pending=("bus",), trips={"bus": None}, position={"bus": 2},
                          riders={"bus": []}, now=0, _eligible=lambda bus: (),
                          tracker=SimpleNamespace(observe=lambda *args: {}),
                          next_decision=lambda: {"stop_index": 2}, apply_hold=lambda hold: None)
    stamps = iter((0, 10000000, 0, 1000, 0, 2000, 0, 3000))
    monkeypatch.setattr(ev, "perf_counter_ns", lambda: next(stamps))
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    monkeypatch.setattr(ev, "make_tape", lambda *args: None)
    monkeypatch.setattr(ev, "FastSimulator", lambda *args, **kwargs: sim)
    monkeypatch.setattr(ev, "own_skip6", lambda obs: 0)
    monkeypatch.setattr(ev, "bind", lambda *args: lambda obs: 0)
    monkeypatch.setattr(ev, "menu", lambda obs: (0,))
    data = ev.latency(*ev.POLICIES[0], n=3)
    assert data["cold"] == 10 and data["samples_ns"] == [1000, 2000, 3000]
    for k in (50, 95, 99):
        assert data[f"p{k}"] == np.percentile(np.asarray(data["samples_ns"]) / 1e6, k)

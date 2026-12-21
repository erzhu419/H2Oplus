"""Check bounded execution and recovery from interrupted deployment-only fits."""

import os
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch

from . import common, d3_transit_marl as d3, train


@pytest.fixture
def scratch():
    common.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=common.ARTIFACTS) as directory:
        yield Path(directory)


def test_worker_limits(monkeypatch):
    for workers in (0, 9, 32):
        with pytest.raises(ValueError):
            list(common.run_pool(abs, [-1], workers))
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    for key in keys:
        monkeypatch.setenv(key, "32")
    common.worker_init()
    assert torch.get_num_threads() == 1 and all(os.environ[k] == "1" for k in keys)


def test_checkpoint_digest_and_finite_weights(scratch, monkeypatch):
    monkeypatch.setattr(common, "ARTIFACTS", scratch)
    monkeypatch.setattr(train, "ARTIFACTS", scratch)
    arm = train.D3[0]
    model = d3.build(arm)
    path = scratch / f"42_{arm}.pt"
    common.finish(arm, 42, model, common.Ledger(), {})
    with pytest.raises(ValueError, match="causal credit assignment"):
        train._saved(arm, 42)
    details = dict(credit_assignment=d3.FAITHFUL_CREDIT)
    common.finish(arm, 42, model, common.Ledger(), details)
    assert train._saved(arm, 42)["checkpoint"] == path.name
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Invalid checkpoint"):
        train._saved(arm, 42)
    with torch.no_grad():
        next(model.parameters()).fill_(torch.nan)
    common.finish(arm, 42, model, common.Ledger(), details)
    with pytest.raises(ValueError, match="Nonfinite"):
        train._saved(arm, 42)


def test_resume_keeps_each_valid_budget(monkeypatch):
    arm = d3.D3_NAMES[0]
    monkeypatch.setattr(train, "JOBS", [(arm, 42), (arm, 43), (arm, 44), (train.D4[0], 42)])
    saved = {(arm + "_72", 42): 1, (arm + "_240", 42): 2, (arm + "_72", 43): 3,
             (arm + "_240", 44): 4, (train.D4[0], 42): 5}
    monkeypatch.setattr(train, "_saved", lambda name, seed: saved.get((name, seed)))
    assert list(train.pending_jobs(True)) == [(arm, 43, 3, False), (arm, 44, None, True)]
    assert len(list(train.pending_jobs(False))) == 4


def test_reconstructed_prefix_is_verified_and_not_rewritten(scratch, monkeypatch):
    """Replay a deterministic stream without re-running any pre-cap validation."""
    for module in (common, d3):
        monkeypatch.setattr(module, "ARTIFACTS", scratch)
    monkeypatch.setattr(d3, "_episode", lambda *args: [])

    @torch.no_grad()
    def update(actor, critic, optimizer, streams, scale, ledger):
        next(actor.parameters()).add_(1.)
        ledger.add("online", 12000, 120, episodes=4)
        ledger.updates += 1

    def validate(model, ledger):
        ledger.add("validation", 6000, 60, episodes=32)
        return next(scores)

    monkeypatch.setattr(d3, "_update", update)
    monkeypatch.setattr(d3, "validate", validate)
    scores = iter([2., 1., 3.])
    name = d3.D3_NAMES[0]
    prefix, = d3.train(name, 43, stop_at_prefix=True)
    frozen = {p: p.read_bytes() for p in scratch.iterdir()}
    scores = iter([3., 4.])
    previous, extended = d3.train(name, 43, prefix=prefix)
    assert previous == prefix
    assert all(p.read_bytes() == content for p, content in frozen.items())
    assert extended["details"]["reconstruction"]["verified"]
    assert extended["details"]["episodes"] == 168
    assert extended["details"]["best_episode"] == 48
    assert extended["resources"]["stages"]["validation"]["episodes"] == 5 * 32
    bad = deepcopy(prefix)
    bad["resources"]["stages"]["online"]["decisions"] += 1
    with pytest.raises(ValueError, match="Reconstructed"):
        d3.train(name, 43, prefix=bad)

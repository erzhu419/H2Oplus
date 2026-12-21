"""Protocol, pilot equivalence, intercept and deployment regression tests."""

from collections import Counter
from itertools import combinations

import numpy as np
import pytest
import torch

from bus_h2o.network_b_pilot1c import protocol as pilot, trainer
from bus_h2o.network_b_pilot1c.features import A, ACTOR_LOCAL, K_OWN, K_RIVAL
from bus_h2o.network_b_pilot1c.model import ResidualQ, predict, tensor_batch
from . import d3_transit_marl as d3, protocol_rl as p, standard
from .common import Ledger, offline_data, setup
from .d4_offline_hybrid import ArchAIntercept, INTERCEPT_NAMES, intercept_loss
from .evaluate import NATIVE_D4, metrics, native_arms
from .train import D3, D4


@pytest.fixture(scope="module")
def archive():
    setup(42)
    ledger = Ledger()
    data = offline_data(ledger)
    assert ledger.stages["offline"] == dict(episodes=48, decisions=21504, vehicle_seconds=4425232)
    assert tuple(t.day for t in data[::2]) == tuple(range(11001, 11049))
    return data


def test_protocol_is_disjoint_and_balanced():
    assert len(p.PARTITIONS) == 12
    p.validate_partitions()
    for left, right in combinations(p.PARTITIONS.values(), 2):
        assert set(left).isdisjoint(right)
    for days in p.PARTITIONS.values():
        assert len(days) == len(set(days))
    with pytest.raises(ValueError):
        p.validate_partitions(p.FRESH_DEV_BLOCK_1, p.FRESH_DEV_P3)
    with pytest.raises(ValueError):
        p.validate_partitions((11001, 11001))
    assert p.FRESH_DEV_P3 == tuple(range(13001, 13017))
    assert p.OFFLINE == pilot.OFFLINE and p.ONLINE == pilot.ONLINE
    assert p.SEEDS == (42, 43, 44)
    assert tuple(day for day, _ in p.VAL_P3) == tuple(range(11301, 11333))
    assert tuple(day for day, _ in p.MARL_EXTRA_TRAIN) == tuple(range(11401, 11569))
    assert Counter(cell for _, cell in p.VAL_P3) == {cell: 2 for cell in p.CELLS}
    full = p.OFFLINE + p.ONLINE + p.MARL_EXTRA_TRAIN
    assert len(full) == 240 and Counter(cell for _, cell in full) == {cell: 15 for cell in p.CELLS}
    assert (K_OWN, K_RIVAL, ACTOR_LOCAL, A) == (4, 4, 19, 7)
    assert p.CONTROL_STOPS == (2, 3, 4, 5) and p.menu is pilot.menu


def test_reject_before_any_simulation():
    for day in (*p.SEALED_CONFIRM, 13017, 11201, 12901, 12101, 9801):
        with pytest.raises(ValueError, match="Unauthorized"):
            p.validate_seed(day)
    with pytest.raises(ValueError):
        p.make_tape(p.VAL_P3[0][0], p.VAL_P3[1][1])


def test_physics_are_identical_to_pilot():
    pair = p.OFFLINE[2]
    assert p.make_tape(*pair).sha256 == pilot.make_tape(*pair).sha256
    sim = p.AccountingSimulator(p.make_tape(*p.MARL_EXTRA_TRAIN[0]))
    assert sim.tracker.forecast_mode == "link_one" and sim.manifest.config.native_merge_priority


def test_intercept_matches_pilot_and_corrects_reference_gradient(archive):
    setup(42)
    base = ResidualQ()
    stream = torch.randint(21504, (trainer.BATCH,))
    setup(42)
    model = ArchAIntercept()
    assert torch.equal(torch.randint(21504, (trainer.BATCH,)), stream)
    for k, tensor in base.state_dict().items():
        assert torch.equal(tensor, model.state_dict()[k])
    x = tensor_batch([pair[1] for pair in archive[0].observations[:32]])
    idx = torch.arange(len(x[0]))
    d, shift = model.regression(x)
    assert torch.count_nonzero(d[idx, x[-1]]) == 0
    assert torch.equal(d, base.advantages(*x[:4], x[-1]))
    targets = tuple(torch.ones_like(shift) for _ in range(3))
    loss = intercept_loss(model, x, x[-1], targets, idx)
    assert torch.equal(loss, trainer._loss(base, x, x[-1], targets, idx))
    loss.backward()
    assert model.b_psi.weight.grad.abs().sum() > 0
    assert model.b_psi.bias.grad.abs().min() > 0
    assert all(torch.count_nonzero(param.grad) == 0 for param in model.difference.parameters())
    before = predict(model, archive[0].observations[0][1])
    with torch.no_grad():
        model.b_psi.bias.fill_(1.e6)
    after = predict(model, archive[0].observations[0][1])
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])


@pytest.mark.parametrize("name", D3 + D4)
def test_every_deployed_arm_respects_variable_integer_menu(name, archive):
    setup(43)
    rows = [pair[int(not name.endswith("_L0"))] for pair in archive[0].observations[:32]]
    x = tensor_batch(rows)
    if name in INTERCEPT_NAMES:
        model = ArchAIntercept()
        probabilities = trainer._student_logits(model, x).softmax(-1)
        for row in rows:
            j, _ = predict(model, row, scores_only=True)
            assert row[-2][j] >= 0
    else:
        model = d3.build(name) if name in D3 else standard.build(name)
        probabilities = model.probabilities(x)
    padding = x[-2] < 0
    assert padding.any() and torch.count_nonzero(probabilities[padding]) == 0
    torch.testing.assert_close(probabilities.sum(1), torch.ones(len(rows)))


def test_validation_only_native_selection():
    records = {(arm, 42): {"details": {"validation": float(i)}}
               for i, arm in enumerate(NATIVE_D4 + D3)}
    records[D3[-1], 42]["details"]["validation"] = -1
    assert native_arms(records) == ("ArchA_intercept_L1", NATIVE_D4[0], D3[-1])


def test_y_all_uses_absolute_passenger_seconds():
    result = dict(N_core=3, N_background=1, Y_core=100/3, Y_background=40.,
                  Y_combined=35., completed_core=3, completed_background=1,
                  R_core=1., R_background=1., denials_core=1, denials_background=0,
                  missed_alightings=0, teleports=0, bus_hours=3.)
    assert metrics(result)["Y_all"] == 35.
    with pytest.raises(AssertionError):
        metrics(dict(result, Y_combined=(100/3 + 40)/2))


def test_pooling_preserves_unequal_populations_and_block_costs():
    from .results import pool

    def trial(n, y):
        return metrics(dict(N_core=n, N_background=2, Y_core=y, Y_background=50.,
                            Y_combined=(n*y+100)/(n+2), completed_core=n-1, completed_background=2,
                            R_core=(n-1)/n, R_background=1., denials_core=1, denials_background=1,
                            missed_alightings=0, teleports=0, bus_hours=3.))

    result = pool([trial(100, 20.), trial(20, 40.)])
    assert result["Y_core"] == 30.
    assert result["Y_all"] == 3000/124
    assert result["R_core"] == 118/120
    assert result["totals"]["denials_background"] == 2


def test_traced_deployment_keeps_integer_actions_and_masks(monkeypatch, archive):
    from . import evaluate as ev

    rows = [pair[1] for pair in archive[0].observations[:8]]
    for name, model in (("ArchA_intercept_L1", ArchAIntercept()),
                        (D3[-1], d3.build(D3[-1])),
                        (standard.QR, standard.build(standard.QR))):
        monkeypatch.setattr(ev, "_frozen", lambda arm, seed: model.eval())
        with torch.inference_mode():
            traced, eager, residual = ev._trace(name, 42)
            for row in rows:
                x = tensor_batch([row])
                args = (*x[:4], x[-1]) if residual else (x,)
                assert torch.equal(eager(*args), traced(*args))
        ev._trace.cache_clear()

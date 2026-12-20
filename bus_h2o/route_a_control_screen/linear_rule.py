"""Small residual policies with equal-budget train-only pattern search."""
from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

from .features import X, safe_grid


@dataclass(frozen=True)
class Linear:
    anchor: str = "P_s"
    coeff: tuple = (0., 0., 0., 0., 0.)

    def __post_init__(self):
        if self.anchor not in ("P_s", "b") or len(self.coeff) != 5:
            raise ValueError("expected a named anchor and five coefficients")

    def act(self, z, x=X(0, 0, 0)):
        r = z.p_tick if self.anchor == "P_s" else z.b_tick
        a, f, load, arrival, gap = self.coeff
        target = r + a + f * z.floor_active + load*x.x1 + arrival*x.x2 + gap*x.x3
        if target == r:
            return r
        return min(safe_grid(z), key=lambda h: (abs(h-target), h != r, h))

    def ablate(self, keep):
        if keep not in (1, 2, 3):
            raise ValueError("expected a feature index from 1 to 3")
        return Linear(self.anchor, self.coeff[:2] + tuple(
            self.coeff[1+j] if j == keep else 0 for j in range(1, 4)))


def proposals(coeff, step, live):
    """Coarse coordinate polls, a full floor, then smaller refinements."""
    if step == 5:
        # A binary planned floor can be recovered from the b anchor.
        for intercept in (0., -5.):
            yield (intercept, 60., 0., 0., 0.)
        return
    coordinates = ((2, 12), (3, 6), (4, 10), (0, 10), (1, 15), None,
                   (0, 5), (2, 4), (3, 1.5), (4, 2), (1, 5), (0, 3))
    restricted = ((0, 10), (1, 15), (0, 5), (1, 30), (0, 20), None,
                  (1, 5), (0, 3), (1, 10), (0, 2), (1, 3), (0, 1))
    index, size = (coordinates if live else restricted)[step]
    for sign in (-1, 1):
        trial = list(coeff)
        trial[index] += sign * size
        yield tuple(trial)


def objective(coeff, rows, references, penalty=0.002):
    """Mean Y with a quadratic cost and paired protected-cohort constraints."""
    harms = {k: mean(r[k] - b[k] for r, b in zip(rows, references))
             for k in ('interior', 'background')}
    y = mean(r['Y'] for r in rows)
    return dict(coeff=coeff, Y=y, penalized=y + penalty*sum(c*c for c in coeff),
                eligible=max(harms.values()) <= 5, harms=harms)


def search(evaluate, references):
    """Evaluate maps of candidate IDs to immutable policies in batches.

    References are locked P_s scores on the same ordered training days.
    """
    ids = [(anchor, live) for anchor in ("P_s", "b") for live in (False, True)]
    audit = {k: [] for k in ids}
    winner = {}
    for step in range(-1, 12):
        candidates = {}
        for k in ids:
            if step < 0:
                options = [Linear().coeff]
            else:
                options = proposals(winner[k]["coeff"], step, k[1])
            for i, coeff in enumerate(options):
                candidates[k, i] = Linear(k[0], coeff)
        scores = evaluate(candidates)
        for (k, i), rule in candidates.items():
            audit[k].append(objective(rule.coeff, scores[k, i], references))
        for k in ids:
            feasible = [row for row in audit[k] if row["eligible"]]
            # Keep exploring from the anchor even if its initial score fails.
            winner[k] = min(feasible or audit[k][:1], key=lambda r: r["penalized"])
    if not all(row["eligible"] for row in winner.values()):
        raise ValueError("no protected linear candidate for one or more anchors")
    return {k: (Linear(k[0], winner[k]["coeff"]), audit[k]) for k in ids}

"""Synthetic coverage problems with realistic structure, for tests and benchmarks."""

from __future__ import annotations

import numpy as np

from .model import Cell, CoverageProblem, Publisher


def synthetic_problem(
    n: int = 20,
    seed: int = 0,
    *,
    cells: int = 40,
    genres: int | None = None,
    channels: int | None = None,
    budget_publishers: float = 6.0,
    budget_share: float | None = None,
    min_frequency: int = 1,
    max_frequency: int | None = None,
    max_publishers: int | None = None,
    channel_caps: bool = False,
    cap_share: float = 0.5,
) -> CoverageProblem:
    """Generate a reproducible problem.

    Publishers belong to genres; each audience cell has an affinity for each
    genre, so publishers of the same genre duplicate each other's audience.
    A publisher delivers on average 0.3-1.5 impressions per person in the
    cells it reaches, so reaching people 3+ times takes several publishers.
    Cost is impressions x a CPM drawn per publisher.

    Args:
        n: number of publishers (the QUBO has ``n`` variables plus any slack).
        cells: number of audience cells.
        budget_publishers: budget as the cost of this many average publishers,
            so problem difficulty stays comparable as ``n`` grows.
        budget_share: if given, budget as a share of buying every publisher instead.
        min_frequency / max_frequency: the effective frequency band.
        channel_caps: add a cap per channel of ``cap_share`` x its total cost.
    """
    rng = np.random.default_rng(seed)
    genres = genres or max(2, n // 4)
    channels = channels or max(1, n // 6)
    genre = rng.integers(0, genres, size=n)
    channel = rng.integers(0, channels, size=n)
    weight = np.round(rng.lognormal(mean=11.0, sigma=0.8, size=cells))
    # each cell leans towards a couple of genres
    affinity = rng.dirichlet(np.full(genres, 0.25), size=cells) * genres
    intensity = rng.uniform(0.1, 0.6, size=n)
    cpm = rng.uniform(5.0, 25.0, size=n)

    exposure = {}
    impressions = np.zeros(n)
    for i in range(n):
        f = intensity[i] * np.minimum(affinity[:, genre[i]], 3.0) * rng.uniform(0.7, 1.3, cells)
        f = np.round(np.where(f < 0.02, 0.0, f), 4)
        impressions[i] = float(f @ weight)
        for c in np.flatnonzero(f):
            exposure[(f"pub_{i:03d}_g{genre[i]}", f"cell_{c:03d}")] = float(f[c])

    cost = np.round(np.maximum(impressions, 1.0) * cpm / 1000.0, 2)
    publishers = [
        Publisher(f"pub_{i:03d}_g{genre[i]}", float(cost[i]), channel=f"ch_{channel[i]}")
        for i in range(n)
    ]
    cell_list = [Cell(f"cell_{c:03d}", float(weight[c])) for c in range(cells)]
    caps: dict[str, float] = {}
    if channel_caps:
        for c in range(channels):
            total = float(cost[channel == c].sum())
            if total:
                caps[f"ch_{c}"] = round(total * cap_share, 2)
    return CoverageProblem(
        publishers,
        cell_list,
        exposure,
        budget=round(
            float(cost.sum()) * budget_share
            if budget_share is not None
            else float(cost.mean()) * budget_publishers,
            2,
        ),
        min_frequency=min_frequency,
        max_frequency=max_frequency,
        max_publishers=max_publishers,
        channel_caps=caps,
    )

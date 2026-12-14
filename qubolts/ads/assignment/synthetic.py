"""Synthetic assignment problems with realistic structure, for tests and benchmarks."""

from __future__ import annotations

import math

import numpy as np

from .model import AssignmentProblem, Audience, Creative


def synthetic_problem(
    creatives: int = 12,
    audiences: int = 20,
    seed: int = 0,
    *,
    groups: int | None = None,
    themes: int | None = None,
    min_creatives: int = 1,
    max_creatives: int = 3,
    usage_slack: float = 1.2,
    fatigue: tuple[float, float] = (0.3, 0.9),
    exclusion_rate: float = 0.05,
) -> AssignmentProblem:
    """Generate a reproducible problem.

    Audiences belong to groups (overlapping within a group); creatives belong
    to themes with an affinity for some groups, so the best creative for one
    audience tends to be best for its overlapping neighbours too: exactly where
    fatigue bites. Creative usage caps total ``usage_slack`` x the slots
    audiences can fill, so caps bind when slack is near 1.

    Args:
        creatives / audiences: problem size (``creatives * audiences`` pairs).
        min_creatives / max_creatives: rotation bounds for every audience.
        fatigue: range for each creative's fatigue share; (0, 0) gives a pure
            b-matching where the flow reference is exactly optimal.
        exclusion_rate: share of pairs excluded for brand safety.
    """
    rng = np.random.default_rng(seed)
    groups = groups or max(1, audiences // 4)
    themes = themes or max(2, creatives // 3)
    group = rng.integers(0, groups, size=audiences)
    theme = rng.integers(0, themes, size=creatives)
    affinity = rng.uniform(0.3, 1.6, size=(themes, groups))
    volume = rng.lognormal(mean=8.0, sigma=0.6, size=audiences)  # value scale per audience
    quality = rng.uniform(0.6, 1.4, size=creatives)

    crs = [
        Creative(
            f"cr_{i:03d}_t{theme[i]}",
            max_uses=max(
                1,
                math.ceil(
                    usage_slack * audiences * (min_creatives + max_creatives) / 2 / creatives
                ),
            ),
            fatigue=round(float(rng.uniform(*fatigue)), 4),
        )
        for i in range(creatives)
    ]
    auds = [
        Audience(f"aud_{j:03d}_g{group[j]}", min_creatives, max_creatives) for j in range(audiences)
    ]

    response = {}
    exclusions = set()
    for i, cr in enumerate(crs):
        for j, au in enumerate(auds):
            if rng.random() < exclusion_rate:
                exclusions.add((cr.id, au.id))
            noise = rng.uniform(0.8, 1.2)
            response[(cr.id, au.id)] = round(
                float(volume[j] * quality[i] * affinity[theme[i], group[j]] * noise) / 100, 2
            )
    # never exclude so much that an audience cannot meet its minimum
    for au in auds:
        allowed = [c.id for c in crs if (c.id, au.id) not in exclusions]
        while len(allowed) < min_creatives:
            back = next(c.id for c in crs if (c.id, au.id) in exclusions)
            exclusions.discard((back, au.id))
            allowed.append(back)

    overlap = {}
    for j in range(audiences):
        for k in range(j + 1, audiences):
            if group[j] == group[k]:
                share = rng.uniform(0.2, 0.6)
            elif rng.random() < 0.1:
                share = rng.uniform(0.0, 0.1)
            else:
                continue
            overlap[(auds[j].id, auds[k].id)] = round(float(share), 4)

    return AssignmentProblem(crs, auds, response, overlap, exclusions)

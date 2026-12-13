"""Synthetic allocation problems with realistic structure, for tests and benchmarks."""

from __future__ import annotations

import numpy as np

from .model import AllocationProblem, LineItem


def synthetic_problem(
    n: int = 20,
    seed: int = 0,
    *,
    levels: int = 8,
    channels: int | None = None,
    groups: int | None = None,
    budget_share: float = 0.35,
    cannibalization: float = 1.0,
    s_curve: bool = True,
    channel_caps: bool = False,
    cap_share: float = 0.5,
) -> AllocationProblem:
    """Generate a reproducible problem.

    Each line item gets a Hill response curve ``rmax * s^a / (s^a + half^a)``
    sampled on an even ladder up to its max spend. Items in the same audience
    group cannibalize each other.

    Args:
        n: number of line items.
        levels: spend levels per item (the QUBO has ``n * levels`` variables).
        channels / groups: number of channels and audience groups (defaults scale with n).
        budget_share: budget as a share of funding every item at max spend.
        cannibalization: scales every overlap share; 0 gives a pure multiple-choice
            knapsack, where dynamic programming is exactly optimal.
        s_curve: Hill exponents in [1.5, 3] (threshold effects) when True, else
            in [0.6, 1] (purely diminishing returns, where greedy is near-optimal).
        channel_caps: add a cap per channel of ``cap_share`` x its max spend.
    """
    rng = np.random.default_rng(seed)
    channels = channels or max(1, n // 6)
    groups = groups or max(1, n // 4)
    channel = rng.integers(0, channels, size=n)
    group = rng.integers(0, groups, size=n)
    max_spend = np.round(rng.lognormal(mean=9.0, sigma=0.6, size=n), 2)
    roi = rng.uniform(1.5, 4.0, size=n)
    exponent = rng.uniform(1.5, 3.0, size=n) if s_curve else rng.uniform(0.6, 1.0, size=n)
    half = rng.uniform(0.25, 0.7, size=n) * max_spend

    items = []
    for i in range(n):
        spends = tuple(round(float(max_spend[i]) * k / levels, 2) for k in range(1, levels + 1))
        a, h, rmax = exponent[i], half[i], max_spend[i] * roi[i]
        responses = tuple(round(float(rmax * s**a / (s**a + h**a)), 2) for s in spends)
        items.append(
            LineItem(f"li_{i:03d}_g{group[i]}", spends, responses, channel=f"ch_{channel[i]}")
        )

    overlap: dict[tuple[str, str], float] = {}
    if cannibalization > 0:
        for i in range(n):
            for j in range(i + 1, n):
                if group[i] == group[j]:
                    share = rng.uniform(0.15, 0.5)
                elif rng.random() < 0.1:
                    share = rng.uniform(0.0, 0.08)
                else:
                    continue
                share = round(min(1.0, share * cannibalization), 4)
                if share > 0:
                    overlap[(items[i].id, items[j].id)] = share

    budget = round(float(max_spend.sum()) * budget_share, 2)
    caps: dict[str, float] = {}
    if channel_caps:
        for c in range(channels):
            total = float(max_spend[channel == c].sum())
            if total:
                caps[f"ch_{c}"] = round(total * cap_share, 2)
    return AllocationProblem(items, budget, overlap, caps)

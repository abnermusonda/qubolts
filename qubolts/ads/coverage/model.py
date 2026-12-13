"""Problem definition for publisher coverage at an effective frequency.

The decision: which publishers (platforms, networks, programs) to buy.

The audience is split into cells (demo x geo, panel clusters, clean-room
segments) of ``weight_c`` people. Buying publisher ``p`` delivers on average
``exposure[p, c]`` impressions to each person in cell ``c``. Exposures from
several publishers add up, and the number of times a person is reached is
modeled as Poisson with mean ``lambda_c = sum_p exposure[p, c] * x_p``.

Objective (maximize): expected people reached within the effective frequency band::

    sum_c weight_c * P(min_frequency <= N_c <= max_frequency),  N_c ~ Poisson(lambda_c)

With ``min_frequency = 1`` and no ``max_frequency`` this is plain unique reach
(``1 - exp(-lambda)``), which has diminishing returns and suits greedy buying.
With a minimum effective frequency of 2 or more, publishers become
complements: two that each reach a cell once are worth far more together than
apart. That is where one-at-a-time greedy buying goes wrong.

Subject to ``sum_p cost_p x_p <= budget``, optionally ``sum_p x_p <= max_publishers``
and per-channel spend caps.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from qubolts.core.validate import as_int, as_real, check_id

#: a decision is the set of publisher ids bought
Decision = frozenset[str]


@dataclass(frozen=True)
class Publisher:
    id: str
    cost: float  # media cost of the buy
    channel: str | None = None

    def __post_init__(self) -> None:
        check_id(self.id, "publisher id")
        object.__setattr__(self, "cost", as_real(self.cost, f"publisher {self.id!r} cost", lo=0.0))
        if self.channel is not None:
            check_id(self.channel, f"publisher {self.id!r} channel")


@dataclass(frozen=True)
class Cell:
    id: str
    weight: float  # people in the cell (or any population weight)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError(f"cell id must be a non-empty string, got {self.id!r}")
        object.__setattr__(self, "weight", as_real(self.weight, f"cell {self.id!r} weight", lo=0.0))


@dataclass
class CoverageProblem:
    publishers: list[Publisher]
    cells: list[Cell]
    #: ``(publisher_id, cell_id) -> average exposures per person``; missing means 0
    exposure: dict[tuple[str, str], float]
    budget: float
    min_frequency: int = 1
    max_frequency: int | None = None
    max_publishers: int | None = None
    channel_caps: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        pids = [p.id for p in self.publishers]
        cids = [c.id for c in self.cells]
        if len(pids) != len(set(pids)):
            raise ValueError("publisher ids must be unique")
        if len(cids) != len(set(cids)):
            raise ValueError("cell ids must be unique")
        self.budget = as_real(self.budget, "budget", lo=0.0, strict=True)
        self.min_frequency = as_int(self.min_frequency, "min_frequency", lo=1)
        if self.max_frequency is not None:
            self.max_frequency = as_int(self.max_frequency, "max_frequency", lo=self.min_frequency)
        if self.max_publishers is not None:
            self.max_publishers = as_int(self.max_publishers, "max_publishers", lo=0)
        self.channel_caps = {
            check_id(c, "channel"): as_real(cap, f"channel {c!r} cap", lo=0.0)
            for c, cap in self.channel_caps.items()
        }

        known_p, known_c = set(pids), set(cids)
        exposure: dict[tuple[str, str], float] = {}
        for (p, c), v in self.exposure.items():
            if p not in known_p:
                raise ValueError(f"exposure names unknown publisher {p!r}")
            if c not in known_c:
                raise ValueError(f"exposure names unknown cell {c!r}")
            f = as_real(v, f"exposure ({p!r}, {c!r})", lo=0.0)
            if f:
                exposure[(p, c)] = f
        self.exposure = exposure
        self._by_id = {p.id: p for p in self.publishers}
        self._arrays = _Arrays(self)

    def publisher(self, pid: str) -> Publisher:
        return self._by_id[pid]

    # --- serialization: the contract between Spark jobs and the resolver ---

    def to_dict(self) -> dict[str, Any]:
        return {
            "publishers": [
                {"id": p.id, "cost": p.cost, "channel": p.channel} for p in self.publishers
            ],
            "cells": [{"id": c.id, "weight": c.weight} for c in self.cells],
            "exposure": [
                {"publisher": p, "cell": c, "frequency": f}
                for (p, c), f in sorted(self.exposure.items())
            ],
            "budget": self.budget,
            "min_frequency": self.min_frequency,
            "max_frequency": self.max_frequency,
            "max_publishers": self.max_publishers,
            "channel_caps": dict(sorted(self.channel_caps.items())),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> CoverageProblem:
        return cls(
            publishers=[
                Publisher(id=p["id"], cost=p["cost"], channel=p.get("channel"))
                for p in d["publishers"]
            ],
            cells=[Cell(id=c["id"], weight=c["weight"]) for c in d["cells"]],
            exposure={(e["publisher"], e["cell"]): e["frequency"] for e in d.get("exposure", [])},
            budget=d["budget"],
            min_frequency=d.get("min_frequency", 1),
            max_frequency=d.get("max_frequency"),
            max_publishers=d.get("max_publishers"),
            channel_caps=dict(d.get("channel_caps") or {}),
        )


def poisson_pmfs(lam: np.ndarray, kmax: int) -> np.ndarray:
    """``P(N = k)`` for ``k = 0..kmax``, stacked on a new last axis."""
    lam = np.asarray(lam, dtype=float)
    out = np.empty((*lam.shape, kmax + 1))
    out[..., 0] = np.exp(-lam)
    for k in range(1, kmax + 1):
        out[..., k] = out[..., k - 1] * lam / k
    return out


def effective_share(lam: np.ndarray, fmin: int, fmax: int | None) -> np.ndarray:
    """``P(fmin <= N <= fmax)`` for ``N ~ Poisson(lam)``, elementwise."""
    top = fmin - 1 if fmax is None else fmax
    pmf = poisson_pmfs(lam, max(top, 0))
    below = pmf[..., :fmin].sum(axis=-1)  # P(N < fmin)
    if fmax is None:
        return np.clip(1.0 - below, 0.0, 1.0)
    return np.clip(pmf[..., fmin : fmax + 1].sum(axis=-1), 0.0, 1.0)


def effective_share_derivatives(
    lam: np.ndarray, fmin: int, fmax: int | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Value, first and second derivative of :func:`effective_share` in ``lam``.

    Uses ``d/dlam P(N >= F) = pmf(F - 1)`` and ``d/dlam P(N <= M) = -pmf(M)``,
    with ``pmf(-1) = 0``.
    """
    top = fmin if fmax is None else fmax + 1
    pmf = poisson_pmfs(lam, top)

    def p(k: int) -> np.ndarray:
        return pmf[..., k] if k >= 0 else np.zeros_like(lam, dtype=float)

    g0 = effective_share(lam, fmin, fmax)
    g1 = p(fmin - 1)
    g2 = p(fmin - 2) - p(fmin - 1)
    if fmax is not None:
        g1 = g1 - p(fmax)
        g2 = g2 - (p(fmax - 1) - p(fmax))
    return g0, g1, g2


class _Arrays:
    """Dense views for vectorized evaluation."""

    def __init__(self, p: CoverageProblem):
        self.ids = [x.id for x in p.publishers]
        self.index = {pid: i for i, pid in enumerate(self.ids)}
        cidx = {c.id: j for j, c in enumerate(p.cells)}
        self.F = np.zeros((len(self.ids), len(p.cells)))  # exposure matrix
        for (pid, cid), f in p.exposure.items():
            self.F[self.index[pid], cidx[cid]] = f
        self.w = np.array([c.weight for c in p.cells], dtype=float)
        self.cost = np.array([x.cost for x in p.publishers], dtype=float)
        self.budget = p.budget
        self.fmin, self.fmax = p.min_frequency, p.max_frequency
        self.max_publishers = p.max_publishers
        capped = sorted(p.channel_caps)
        ch = {c: k for k, c in enumerate(capped)}
        self.channel = np.array(
            [ch.get(x.channel, -1) if x.channel is not None else -1 for x in p.publishers],
            dtype=np.intp,
        )
        self.caps = np.array([p.channel_caps[c] for c in capped], dtype=float)

    def value(self, lam: np.ndarray) -> np.ndarray:
        """Expected effective reach for exposure vectors ``lam[..., cells]``."""
        return effective_share(lam, self.fmin, self.fmax) @ self.w

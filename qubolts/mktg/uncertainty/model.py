"""Problem definition for marketing-mix model (MMM) selection.

The decision: which candidate regressors go into a linear MMM. A *candidate* is
one column: a media channel under one transform (adstock decay, lag,
saturation), or a control (price, promotions, holidays, macro series).
Candidates of the same channel share a ``group``; at most one per group may be
chosen, so the model picks *which* transform as well as *whether*.

Why it is hard: media series are collinear (budgets move together, campaigns
overlap seasonality), so the value of a column depends on which other columns
are in. Forward stepwise adds the column that looks best alone and then cannot
undo it; the best model often swaps several transforms at once.

Objective (maximize)::

    -( n * log(RSS / n) + penalty * k )

the negative information criterion of the ordinary least squares fit: BIC
(``penalty = log n``) or AIC (``penalty = 2``). ``k`` counts the intercept and
every column in the model.

Subject to: at most one candidate per group, an optional cap on model size,
``required`` candidates always in, and (``nonnegative_media``, on by default)
no non-required media coefficient below zero: a channel that "reduces" sales
is a symptom of collinearity, not an insight.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from qubolts.core.validate import as_int, as_real, check_id

#: a decision is the set of candidate ids in the model (required ones included)
Decision = frozenset[str]

KINDS = ("media", "control")
CRITERIA = ("bic", "aic")


@dataclass(frozen=True)
class Candidate:
    """One candidate regressor.

    ``values`` is the column, one value per observation (e.g. per week), already
    transformed (adstocked, lagged, saturated) for media. ``group`` ties together
    alternatives of which at most one may enter (usually the transforms of one
    channel). ``kind`` is ``"media"`` (coefficient must be >= 0 when the problem
    asks for it) or ``"control"`` (any sign).
    """

    id: str
    values: tuple[float, ...]
    group: str | None = None
    kind: str = "media"
    required: bool = False

    def __post_init__(self) -> None:
        check_id(self.id, "candidate id")
        what = f"candidate {self.id!r}"
        if isinstance(self.values, (str, bytes)):
            raise TypeError(f"{what} values must be a sequence of numbers")
        values = tuple(as_real(v, f"{what} value") for v in self.values)
        if self.group is not None:
            check_id(self.group, f"{what} group")
        if self.kind not in KINDS:
            raise ValueError(f"{what} kind must be one of {KINDS}, got {self.kind!r}")
        if not isinstance(self.required, bool):
            raise TypeError(f"{what} required must be a bool, got {self.required!r}")
        object.__setattr__(self, "values", values)


@dataclass
class SelectionProblem:
    target: Sequence[float]
    candidates: list[Candidate]
    #: largest number of columns in the model, required ones included
    max_features: int | None = None
    nonnegative_media: bool = True
    criterion: str = "bic"
    #: names of the observations (e.g. ISO weeks); optional, for reporting
    index: Sequence[str] | None = field(default=None)

    def __post_init__(self) -> None:
        if isinstance(self.target, (str, bytes)):
            raise TypeError("target must be a sequence of numbers")
        self.target = tuple(as_real(v, "target value") for v in self.target)
        n = len(self.target)
        if n < 3:
            raise ValueError(f"need at least 3 observations, got {n}")
        if np.ptp(self.target) == 0:
            raise ValueError("target is constant: there is nothing to explain")
        ids = [c.id for c in self.candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("candidate ids must be unique")
        if not self.candidates:
            raise ValueError("need at least one candidate")
        for c in self.candidates:
            if len(c.values) != n:
                raise ValueError(
                    f"candidate {c.id!r} has {len(c.values)} values for {n} observations"
                )
            if np.ptp(c.values) == 0:
                raise ValueError(f"candidate {c.id!r} is constant (the intercept covers that)")
        required_groups = [c.group for c in self.candidates if c.required and c.group]
        if len(required_groups) != len(set(required_groups)):
            raise ValueError("at most one required candidate per group")
        n_required = sum(c.required for c in self.candidates)
        if self.max_features is not None:
            self.max_features = as_int(self.max_features, "max_features", lo=n_required)
        if not isinstance(self.nonnegative_media, bool):
            raise TypeError("nonnegative_media must be a bool")
        if self.criterion not in CRITERIA:
            raise ValueError(f"criterion must be one of {CRITERIA}, got {self.criterion!r}")
        if self.index is not None:
            self.index = tuple(str(i) for i in self.index)
            if len(self.index) != n:
                raise ValueError(f"index has {len(self.index)} labels for {n} observations")
        self._by_id = {c.id: c for c in self.candidates}
        self._arrays = _Arrays(self)

    @property
    def n_obs(self) -> int:
        return len(self.target)

    def candidate(self, cid: str) -> Candidate:
        return self._by_id[cid]

    @property
    def required(self) -> frozenset[str]:
        return frozenset(c.id for c in self.candidates if c.required)

    def resample(self, rows: Sequence[int]) -> SelectionProblem:
        """The same problem on a subset or resample of the observations (for the
        bootstrap). Raises ``ValueError`` if a column becomes constant."""
        rows = list(rows)
        t = np.asarray(self.target)[rows]
        return SelectionProblem(
            tuple(t.tolist()),
            [
                Candidate(
                    c.id,
                    tuple(np.asarray(c.values)[rows].tolist()),
                    c.group,
                    c.kind,
                    c.required,
                )
                for c in self.candidates
            ],
            self.max_features,
            self.nonnegative_media,
            self.criterion,
        )

    # --- serialization: the contract between Spark jobs and the resolver ---

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": list(self.target),
            "candidates": [
                {
                    "id": c.id,
                    "values": list(c.values),
                    "group": c.group,
                    "kind": c.kind,
                    "required": c.required,
                }
                for c in self.candidates
            ],
            "max_features": self.max_features,
            "nonnegative_media": self.nonnegative_media,
            "criterion": self.criterion,
            "index": None if self.index is None else list(self.index),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SelectionProblem:
        return cls(
            target=d["target"],
            candidates=[
                Candidate(
                    c["id"],
                    tuple(c["values"]),
                    c.get("group"),
                    c.get("kind", "media"),
                    c.get("required", False),
                )
                for c in d["candidates"]
            ],
            max_features=d.get("max_features"),
            nonnegative_media=d.get("nonnegative_media", True),
            criterion=d.get("criterion", "bic"),
            index=d.get("index"),
        )


class _Arrays:
    """Standardized design for fast subset fits.

    Columns are centered and scaled to unit norm and the target is centered, so
    the intercept drops out and ``G = Z'Z`` is the correlation matrix. Fits,
    residual sums of squares and coefficient signs match OLS with an intercept
    on the raw columns (scaling by a positive number keeps signs).
    """

    def __init__(self, p: SelectionProblem):
        self.ids = [c.id for c in p.candidates]
        self.index = {cid: i for i, cid in enumerate(self.ids)}
        X = np.array([c.values for c in p.candidates], dtype=float).T  # n x m
        y = np.asarray(p.target, dtype=float)
        self.n = len(y)
        self.x_mean = X.mean(axis=0)
        self.y_mean = float(y.mean())
        Xc = X - self.x_mean
        self.x_norm = np.linalg.norm(Xc, axis=0)
        Z = Xc / self.x_norm
        yc = y - self.y_mean
        self.G = Z.T @ Z
        self.c = Z.T @ yc
        self.yy = float(yc @ yc)
        self.Z, self.yc = Z, yc
        self.required = np.array([c.required for c in p.candidates])
        groups = sorted({c.group for c in p.candidates if c.group})
        gidx = {g: k for k, g in enumerate(groups)}
        self.group = np.array([gidx[c.group] if c.group else -1 for c in p.candidates])
        self.n_groups = len(groups)
        #: coefficient must be >= 0 (non-required media, if the problem asks)
        self.signed = np.array(
            [p.nonnegative_media and c.kind == "media" and not c.required for c in p.candidates]
        )
        self.penalty = math.log(self.n) if p.criterion == "bic" else 2.0
        self.max_size = p.max_features

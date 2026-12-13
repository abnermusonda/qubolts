"""Problem definition for budget allocation across line items.

The decision: how much to spend on each line item (campaign, channel, daypart),
chosen from a discrete spend ladder per item, or nothing at all.

Why it is hard: response curves have diminishing (or S-shaped) returns, and
line items that reach the same people cannibalize each other, so the value of
spending on one item depends on what the others spend.

Objective (maximize)::

    sum_i R_i(k_i)  -  sum_{i<j} share_ij * min(R_i(k_i), R_j(k_j))

``R_i(k)`` is the predicted response of item ``i`` at ladder level ``k``
(``R_i = 0`` when unfunded). ``share_ij`` in ``[0, 1]`` is the fraction of the
smaller of the two responses that is double counted because both items reach
the same users. Using ``min`` makes cannibalization grow with spend: two items
at low spend barely collide.

Subject to ``sum_i spend_i(k_i) <= budget`` and, optionally, per-channel caps
``sum_{i in channel c} spend_i(k_i) <= cap_c``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from qubolts.core.validate import as_real, check_id

#: a decision maps funded line-item ids to an index into that item's ladder;
#: unfunded items are absent
Decision = dict[str, int]


@dataclass(frozen=True)
class LineItem:
    """One line item and its spend ladder.

    ``spends[k]`` is the spend at level ``k`` (strictly increasing, > 0) and
    ``responses[k]`` the predicted response there (e.g. conversions or revenue
    from an MMM response curve or a bid landscape). Not spending is always an
    option and is not listed.
    """

    id: str
    spends: tuple[float, ...]
    responses: tuple[float, ...]
    channel: str | None = None

    def __post_init__(self) -> None:
        check_id(self.id, "line item id")
        what = f"line item {self.id!r}"
        if isinstance(self.spends, (str, bytes)) or isinstance(self.responses, (str, bytes)):
            raise TypeError(f"{what} spends and responses must be sequences of numbers")
        spends = tuple(as_real(s, f"{what} spend", lo=0.0, strict=True) for s in self.spends)
        responses = tuple(as_real(r, f"{what} response", lo=0.0) for r in self.responses)
        if not spends:
            raise ValueError(f"{what} needs at least one spend level")
        if len(spends) != len(responses):
            raise ValueError(
                f"{what} has {len(spends)} spend levels but {len(responses)} responses"
            )
        if any(b <= a for a, b in zip(spends, spends[1:], strict=False)):
            raise ValueError(f"{what} spends must be strictly increasing, got {spends}")
        if self.channel is not None:
            check_id(self.channel, f"{what} channel")
        object.__setattr__(self, "spends", spends)
        object.__setattr__(self, "responses", responses)

    @property
    def levels(self) -> int:
        return len(self.spends)


@dataclass
class AllocationProblem:
    line_items: list[LineItem]
    budget: float
    #: ``(a, b) -> share`` in [0, 1]; order of the pair does not matter
    overlap: dict[tuple[str, str], float] = field(default_factory=dict)
    #: optional spend cap per channel
    channel_caps: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ids = [li.id for li in self.line_items]
        if len(ids) != len(set(ids)):
            raise ValueError("line item ids must be unique")
        known = set(ids)
        self.budget = as_real(self.budget, "budget", lo=0.0, strict=True)

        overlap: dict[tuple[str, str], float] = {}
        for (a, b), v in self.overlap.items():
            if a == b:
                continue
            missing = {a, b} - known
            if missing:
                raise ValueError(
                    f"overlap ({a!r}, {b!r}) names unknown line item(s) {sorted(missing)}"
                )
            share = as_real(v, f"overlap ({a!r}, {b!r})", lo=0.0, hi=1.0)
            if share:
                overlap[_key(a, b)] = share
        self.overlap = overlap

        self.channel_caps = {
            check_id(c, "channel"): as_real(cap, f"channel {c!r} cap", lo=0.0)
            for c, cap in self.channel_caps.items()
        }
        self._by_id = {li.id: li for li in self.line_items}
        self._arrays = _Arrays(self)

    def item(self, iid: str) -> LineItem:
        return self._by_id[iid]

    def share(self, a: str, b: str) -> float:
        return self.overlap.get(_key(a, b), 0.0)

    # --- serialization: the contract between Spark jobs and the resolver ---

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_items": [
                {
                    "id": li.id,
                    "spends": list(li.spends),
                    "responses": list(li.responses),
                    "channel": li.channel,
                }
                for li in self.line_items
            ],
            "budget": self.budget,
            "overlap": [{"a": a, "b": b, "share": v} for (a, b), v in sorted(self.overlap.items())],
            "channel_caps": dict(sorted(self.channel_caps.items())),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> AllocationProblem:
        return cls(
            line_items=[
                LineItem(
                    id=li["id"],
                    spends=tuple(li["spends"]),
                    responses=tuple(li["responses"]),
                    channel=li.get("channel"),
                )
                for li in d["line_items"]
            ],
            budget=d["budget"],
            overlap={(o["a"], o["b"]): o["share"] for o in d.get("overlap", [])},
            channel_caps=dict(d.get("channel_caps") or {}),
        )


class _Arrays:
    """Dense views of a problem for vectorized search.

    Column 0 of ``R`` / ``S`` is "unfunded" (response 0, spend 0); column
    ``k + 1`` is ladder level ``k``. Ladders shorter than the longest are
    padded with spend ``inf`` so padded levels are never feasible.
    """

    def __init__(self, p: AllocationProblem):
        self.ids = [li.id for li in p.line_items]
        self.index = {iid: i for i, iid in enumerate(self.ids)}
        n = len(self.ids)
        m = 1 + max((li.levels for li in p.line_items), default=0)
        self.R = np.zeros((n, m))
        self.S = np.full((n, m), np.inf)
        self.S[:, 0] = 0.0
        for i, li in enumerate(p.line_items):
            self.R[i, 1 : li.levels + 1] = li.responses
            self.S[i, 1 : li.levels + 1] = li.spends
        self.share = np.zeros((n, n))
        for (a, b), v in p.overlap.items():
            i, j = self.index[a], self.index[b]
            self.share[i, j] = self.share[j, i] = v
        self.budget = p.budget
        # channel index per item (-1: uncapped) and cap per channel index
        capped = sorted(p.channel_caps)
        cidx = {c: k for k, c in enumerate(capped)}
        self.channel = np.array(
            [cidx.get(li.channel, -1) if li.channel is not None else -1 for li in p.line_items],
            dtype=np.intp,
        )
        self.caps = np.array([p.channel_caps[c] for c in capped], dtype=float)


def _key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)

"""Problem definition for audience segment selection.

The decision: which audience segments to activate for a campaign.

Why it is hard: segments overlap. Two "auto intender" segments from different
data vendors may share 70% of their users, so buying both pays data fees twice
for the same people. The usual "top-N by value per dollar" rule ignores this.

Objective (maximize), a second-order inclusion-exclusion estimate of unique value::

    sum_i value_i * x_i  -  sum_{i<j} overlap_ij * min(vpu_i, vpu_j) * x_i * x_j

subject to ``sum_i cost_i * x_i <= budget`` and optionally ``sum_i x_i <= max_segments``.

``value_i = size_i * vpu_i`` where ``vpu`` is expected value per reached user. The
pairwise term removes the double-counted users once, keeping the more valuable
of the two segments' per-user value. Three-way overlaps are not modeled (the
estimate is conservative when many segments overlap the same users).
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

#: prefix of slack variables added to the QUBO; segment ids may not use it
RESERVED_ID_PREFIX = "slack_"


@dataclass(frozen=True)
class Segment:
    id: str
    size: int  # reachable users
    value_per_user: float  # expected value of reaching one user (e.g. conv. rate * AOV)
    cost: float  # data fee + expected media cost to activate the segment

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError(f"segment id must be a non-empty string, got {self.id!r}")
        if self.id.startswith(RESERVED_ID_PREFIX):
            raise ValueError(
                f"segment id {self.id!r} uses the reserved prefix {RESERVED_ID_PREFIX!r} "
                "(it would be mistaken for a QUBO slack variable)"
            )
        # frozen dataclass: normalize types through object.__setattr__
        object.__setattr__(self, "size", _int(self.size, f"segment {self.id!r} size", lo=0))
        object.__setattr__(
            self,
            "value_per_user",
            _real(self.value_per_user, f"segment {self.id!r} value_per_user"),
        )
        object.__setattr__(self, "cost", _real(self.cost, f"segment {self.id!r} cost", lo=0.0))

    @property
    def value(self) -> float:
        return self.size * self.value_per_user


@dataclass
class SegmentSelectionProblem:
    segments: list[Segment]
    budget: float
    overlap: dict[tuple[str, str], int] = field(default_factory=dict)
    max_segments: int | None = None

    def __post_init__(self) -> None:
        ids = [s.id for s in self.segments]
        if len(ids) != len(set(ids)):
            raise ValueError("segment ids must be unique")
        known = set(ids)
        self.budget = _real(self.budget, "budget", lo=0.0, strict=True)
        if self.max_segments is not None:
            self.max_segments = _int(self.max_segments, "max_segments", lo=0)
        overlap: dict[tuple[str, str], int] = {}
        for (a, b), v in self.overlap.items():
            if a == b:
                continue
            missing = {a, b} - known
            if missing:
                raise ValueError(
                    f"overlap ({a!r}, {b!r}) names unknown segment(s) {sorted(missing)}"
                )
            users = _int(v, f"overlap ({a!r}, {b!r})", lo=0)
            if users:
                overlap[_key(a, b)] = users
        self.overlap = overlap
        self._by_id = {s.id: s for s in self.segments}

    def segment(self, sid: str) -> Segment:
        return self._by_id[sid]

    def pair_penalty(self, a: str, b: str) -> float:
        """Double-counted value when both ``a`` and ``b`` are active."""
        o = self.overlap.get(_key(a, b), 0)
        if not o:
            return 0.0
        return o * min(self._by_id[a].value_per_user, self._by_id[b].value_per_user)

    # --- serialization: this is the contract between Spark jobs and the resolver ---

    def to_dict(self) -> dict[str, Any]:
        return {
            "segments": [s.__dict__ for s in self.segments],
            "budget": self.budget,
            "max_segments": self.max_segments,
            "overlap": [{"a": a, "b": b, "users": v} for (a, b), v in sorted(self.overlap.items())],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SegmentSelectionProblem:
        return cls(
            segments=[Segment(**s) for s in d["segments"]],
            budget=d["budget"],
            max_segments=d.get("max_segments"),
            overlap={(o["a"], o["b"]): o["users"] for o in d.get("overlap", [])},
        )


def problem_from_memberships(
    memberships: Iterable[tuple[str, str]],
    segment_meta: Mapping[str, Mapping[str, float]],
    budget: float,
    max_segments: int | None = None,
) -> SegmentSelectionProblem:
    """Build a problem from raw ``(user_id, segment_id)`` rows.

    Pure-Python reference implementation of what ``fabric/jobs/segment_inputs.py``
    does in Spark. Use it for tests and small data; use the Spark job at scale.

    ``segment_meta`` maps segment id -> ``{"value_per_user": ..., "cost": ...}``.
    """
    users_by_segment: dict[str, set[str]] = {}
    for user, seg in memberships:
        if seg in segment_meta:
            users_by_segment.setdefault(seg, set()).add(user)
    ids = sorted(users_by_segment)
    overlap: dict[tuple[str, str], int] = {}
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            n = len(users_by_segment[a] & users_by_segment[b])
            if n:
                overlap[(a, b)] = n
    segments = [
        Segment(
            id=s,
            size=len(users_by_segment[s]),
            value_per_user=float(segment_meta[s]["value_per_user"]),
            cost=float(segment_meta[s]["cost"]),
        )
        for s in ids
    ]
    return SegmentSelectionProblem(segments, budget, overlap, max_segments)


def _is_number(v: Any) -> bool:
    # Decimal is what Spark returns for DECIMAL columns; it is not a numbers.Real
    return not isinstance(v, bool) and isinstance(v, (numbers.Real, Decimal))


def _int(v: Any, what: str, *, lo: int | None = None) -> int:
    """Accept integers (and integral floats such as 10.0); reject bools, strings, NaN."""
    if not _is_number(v):
        raise TypeError(f"{what} must be an integer, got {type(v).__name__} {v!r}")
    if not isinstance(v, numbers.Integral):
        if not math.isfinite(float(v)) or v != int(v):
            raise ValueError(f"{what} must be an integer, got {v!r}")
    out = int(v)
    if lo is not None and out < lo:
        raise ValueError(f"{what} must be >= {lo}, got {out}")
    return out


def _real(v: Any, what: str, *, lo: float | None = None, strict: bool = False) -> float:
    """Accept finite real numbers; reject bools, strings, NaN and infinities."""
    if not _is_number(v):
        raise TypeError(f"{what} must be a number, got {type(v).__name__} {v!r}")
    out = float(v)
    if not math.isfinite(out):
        raise ValueError(f"{what} must be finite, got {out}")
    if lo is not None and (out <= lo if strict else out < lo):
        raise ValueError(f"{what} must be {'>' if strict else '>='} {lo}, got {out}")
    return out


def _key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)

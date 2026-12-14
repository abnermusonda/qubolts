"""Problem definition for creative-to-audience assignment.

The decision: which creatives run against which audiences (or placements).

Each audience rotates between ``min_creatives`` and ``max_creatives``
creatives; each creative can be used at most ``max_uses`` times (rotation
limits, legal approvals); brand-safety exclusions forbid some pairs outright.

Why it is hard: audiences overlap. When the same creative runs in two
overlapping audiences, the shared users see it twice and respond less
(creative fatigue). So the best creative for each audience on its own is not
the best plan.

Objective (maximize)::

    sum_{c,a} r_ca x_ca
      -  sum_c fatigue_c * sum_{a<b} share_ab * min(r_ca, r_cb) * x_ca * x_cb

``r_ca`` is the predicted value of running creative ``c`` in audience ``a``'s
rotation (e.g. impressions x CTR x value per click). ``share_ab`` in [0, 1] is
the audience overlap and ``fatigue_c`` in [0, 1] the share of the duplicated
value lost to fatigue.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from qubolts.core.validate import as_int, as_real, check_id

#: a decision is the set of ``(creative_id, audience_id)`` pairs that run
Decision = frozenset[tuple[str, str]]


@dataclass(frozen=True)
class Creative:
    id: str
    #: at most this many audiences; None for unlimited
    max_uses: int | None = None
    #: share of duplicated value lost when overlapping audiences see it twice
    fatigue: float = 0.5

    def __post_init__(self) -> None:
        check_id(self.id, "creative id")
        if self.max_uses is not None:
            object.__setattr__(
                self, "max_uses", as_int(self.max_uses, f"creative {self.id!r} max_uses", lo=0)
            )
        object.__setattr__(
            self, "fatigue", as_real(self.fatigue, f"creative {self.id!r} fatigue", lo=0.0, hi=1.0)
        )


@dataclass(frozen=True)
class Audience:
    id: str
    min_creatives: int = 1
    max_creatives: int = 1

    def __post_init__(self) -> None:
        check_id(self.id, "audience id")
        lo = as_int(self.min_creatives, f"audience {self.id!r} min_creatives", lo=0)
        hi = as_int(self.max_creatives, f"audience {self.id!r} max_creatives", lo=lo)
        object.__setattr__(self, "min_creatives", lo)
        object.__setattr__(self, "max_creatives", hi)


@dataclass
class AssignmentProblem:
    creatives: list[Creative]
    audiences: list[Audience]
    #: ``(creative_id, audience_id) -> predicted value``; pairs absent are not eligible
    response: dict[tuple[str, str], float]
    #: ``(audience_a, audience_b) -> overlap share`` in [0, 1]
    overlap: dict[tuple[str, str], float] = field(default_factory=dict)
    #: brand-safety (or any) exclusions: ``(creative_id, audience_id)`` pairs never allowed
    exclusions: set[tuple[str, str]] = field(default_factory=set)

    def __post_init__(self) -> None:
        cids = [c.id for c in self.creatives]
        aids = [a.id for a in self.audiences]
        if len(cids) != len(set(cids)):
            raise ValueError("creative ids must be unique")
        if len(aids) != len(set(aids)):
            raise ValueError("audience ids must be unique")
        known_c, known_a = set(cids), set(aids)

        self.exclusions = {tuple(e) for e in self.exclusions}
        for c, a in self.exclusions:
            if c not in known_c or a not in known_a:
                raise ValueError(f"exclusion ({c!r}, {a!r}) names an unknown creative or audience")

        response: dict[tuple[str, str], float] = {}
        for (c, a), v in self.response.items():
            if c not in known_c:
                raise ValueError(f"response names unknown creative {c!r}")
            if a not in known_a:
                raise ValueError(f"response names unknown audience {a!r}")
            value = as_real(v, f"response ({c!r}, {a!r})", lo=0.0)
            if (c, a) not in self.exclusions:
                response[(c, a)] = value
        self.response = response

        overlap: dict[tuple[str, str], float] = {}
        for (a, b), v in self.overlap.items():
            if a == b:
                continue
            missing = {a, b} - known_a
            if missing:
                raise ValueError(
                    f"overlap ({a!r}, {b!r}) names unknown audience(s) {sorted(missing)}"
                )
            share = as_real(v, f"overlap ({a!r}, {b!r})", lo=0.0, hi=1.0)
            if share:
                overlap[_key(a, b)] = share
        self.overlap = overlap

        eligible: dict[str, int] = {}
        for _, a in self.response:
            eligible[a] = eligible.get(a, 0) + 1
        for au in self.audiences:
            if eligible.get(au.id, 0) < au.min_creatives:
                raise ValueError(
                    f"audience {au.id!r} needs {au.min_creatives} creative(s) but only "
                    f"{eligible.get(au.id, 0)} are eligible"
                )
        self._creative = {c.id: c for c in self.creatives}
        self._audience = {a.id: a for a in self.audiences}
        self._arrays = _Arrays(self)

    def creative(self, cid: str) -> Creative:
        return self._creative[cid]

    def audience(self, aid: str) -> Audience:
        return self._audience[aid]

    def eligible(self, cid: str, aid: str) -> bool:
        return (cid, aid) in self.response

    # --- serialization: the contract between Spark jobs and the resolver ---

    def to_dict(self) -> dict[str, Any]:
        return {
            "creatives": [
                {"id": c.id, "max_uses": c.max_uses, "fatigue": c.fatigue} for c in self.creatives
            ],
            "audiences": [
                {"id": a.id, "min_creatives": a.min_creatives, "max_creatives": a.max_creatives}
                for a in self.audiences
            ],
            "response": [
                {"creative": c, "audience": a, "value": v}
                for (c, a), v in sorted(self.response.items())
            ],
            "overlap": [{"a": a, "b": b, "share": v} for (a, b), v in sorted(self.overlap.items())],
            "exclusions": [{"creative": c, "audience": a} for c, a in sorted(self.exclusions)],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> AssignmentProblem:
        return cls(
            creatives=[
                Creative(id=c["id"], max_uses=c.get("max_uses"), fatigue=c.get("fatigue", 0.5))
                for c in d["creatives"]
            ],
            audiences=[
                Audience(
                    id=a["id"],
                    min_creatives=a.get("min_creatives", 1),
                    max_creatives=a.get("max_creatives", 1),
                )
                for a in d["audiences"]
            ],
            response={(r["creative"], r["audience"]): r["value"] for r in d["response"]},
            overlap={(o["a"], o["b"]): o["share"] for o in d.get("overlap", [])},
            exclusions=_pairs(d.get("exclusions", [])),
        )


def _pairs(rows: Iterable[Mapping[str, str]]) -> set[tuple[str, str]]:
    return {(r["creative"], r["audience"]) for r in rows}


class _Arrays:
    """Dense views for vectorized search: creatives on axis 0, audiences on axis 1."""

    def __init__(self, p: AssignmentProblem):
        self.cids = [c.id for c in p.creatives]
        self.aids = [a.id for a in p.audiences]
        ci = {c: i for i, c in enumerate(self.cids)}
        ai = {a: j for j, a in enumerate(self.aids)}
        self.ci, self.ai = ci, ai
        C, A = len(self.cids), len(self.aids)
        self.R = np.zeros((C, A))
        self.allowed = np.zeros((C, A), dtype=bool)
        for (c, a), v in p.response.items():
            self.R[ci[c], ai[a]] = v
            self.allowed[ci[c], ai[a]] = True
        self.S = np.zeros((A, A))
        for (a, b), v in p.overlap.items():
            self.S[ai[a], ai[b]] = self.S[ai[b], ai[a]] = v
        self.fatigue = np.array([c.fatigue for c in p.creatives], dtype=float)
        n_eligible = self.allowed.sum(axis=1)
        self.cap = np.array(
            [
                min(c.max_uses, n_eligible[i]) if c.max_uses is not None else n_eligible[i]
                for i, c in enumerate(p.creatives)
            ],
            dtype=np.intp,
        )
        self.lo = np.array([a.min_creatives for a in p.audiences], dtype=np.intp)
        self.hi = np.array([a.max_creatives for a in p.audiences], dtype=np.intp)
        # K[c, a, b]: value lost when creative c runs in both a and b
        self.K = (
            self.fatigue[:, None, None]
            * self.S[None, :, :]
            * np.minimum(self.R[:, :, None], self.R[:, None, :])
        )


def _key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)

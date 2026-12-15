"""Problem definition for scheduling jobs into time slots.

Two uses with the same formulation:

* audience refreshes and syncs to ad platforms under API rate limits
* journey / send-time scheduling for email, push and SMS under contact caps

The decision: the start slot of every job, or skipping an optional job.

Cost (minimized; the business objective is its negative, so higher is better)::

    sum_j lateness_weight_j * max(0, start_j + duration_j - due_j)   lateness
        + start_cost_j[start_j]                                       slot preference
        + skip_cost_j   if j is skipped                               shed load

Constraints:

* capacity: on every platform and slot, the load of running jobs fits the
  platform's capacity (API calls, sends)
* release: a job starts no earlier than its release slot and ends by the horizon
* dependencies: a job starts after its predecessor ends plus a lag, and is
  skipped if its predecessor is skipped (a sync cannot run without its refresh)
* contact spacing: jobs that reach a common segment start at least that
  segment's ``gap`` slots apart (e.g. one message per segment every 4 hours)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from qubolts.core.validate import as_int, as_real, check_id

#: job id -> start slot; skipped (optional) jobs are absent
Decision = dict[str, int]


@dataclass(frozen=True)
class Platform:
    id: str
    #: capacity per slot: one int for every slot, or one per slot
    capacity: int | tuple[int, ...]

    def __post_init__(self) -> None:
        check_id(self.id, "platform id")
        cap = self.capacity
        if isinstance(cap, (list, tuple)):
            cap = tuple(as_int(c, f"platform {self.id!r} capacity", lo=0) for c in cap)
        else:
            cap = as_int(cap, f"platform {self.id!r} capacity", lo=0)
        object.__setattr__(self, "capacity", cap)


@dataclass(frozen=True)
class Job:
    id: str
    platform: str
    load: int = 1
    duration: int = 1
    release: int = 0
    #: slot by which the job should have finished; None means no deadline
    due: int | None = None
    lateness_weight: float = 1.0
    #: cost of starting in each slot (length = horizon); None for no preference
    start_cost: tuple[float, ...] | None = None
    #: cost of not running the job; None makes the job mandatory
    skip_cost: float | None = None
    #: user segments the job reaches, for contact spacing
    segments: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        check_id(self.id, "job id")
        what = f"job {self.id!r}"
        check_id(self.platform, f"{what} platform")
        object.__setattr__(self, "load", as_int(self.load, f"{what} load", lo=1))
        object.__setattr__(self, "duration", as_int(self.duration, f"{what} duration", lo=1))
        object.__setattr__(self, "release", as_int(self.release, f"{what} release", lo=0))
        if self.due is not None:
            object.__setattr__(self, "due", as_int(self.due, f"{what} due", lo=0))
        object.__setattr__(
            self,
            "lateness_weight",
            as_real(self.lateness_weight, f"{what} lateness_weight", lo=0.0),
        )
        if self.start_cost is not None:
            if isinstance(self.start_cost, (str, bytes)):
                raise TypeError(f"{what} start_cost must be a sequence of numbers")
            object.__setattr__(
                self,
                "start_cost",
                tuple(as_real(c, f"{what} start_cost") for c in self.start_cost),
            )
        if self.skip_cost is not None:
            object.__setattr__(
                self, "skip_cost", as_real(self.skip_cost, f"{what} skip_cost", lo=0.0)
            )
        if isinstance(self.segments, str):
            raise TypeError(f"{what} segments must be a sequence of segment ids")
        object.__setattr__(
            self, "segments", tuple(check_id(s, f"{what} segment") for s in self.segments)
        )

    @property
    def optional(self) -> bool:
        return self.skip_cost is not None


@dataclass(frozen=True)
class Dependency:
    """``after`` starts at least ``lag`` slots after ``before`` ends."""

    before: str
    after: str
    lag: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "lag", as_int(self.lag, "dependency lag", lo=0))


@dataclass
class SchedulingProblem:
    horizon: int  # number of slots
    platforms: list[Platform]
    jobs: list[Job]
    dependencies: list[Dependency] = field(default_factory=list)
    #: segment id -> minimum slots between starts of jobs that reach it
    segment_gaps: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.horizon = as_int(self.horizon, "horizon", lo=1)
        pids = [p.id for p in self.platforms]
        jids = [j.id for j in self.jobs]
        if len(pids) != len(set(pids)):
            raise ValueError("platform ids must be unique")
        if len(jids) != len(set(jids)):
            raise ValueError("job ids must be unique")
        for p in self.platforms:
            if isinstance(p.capacity, tuple) and len(p.capacity) != self.horizon:
                raise ValueError(f"platform {p.id!r} capacity needs {self.horizon} slots")
        known_p = set(pids)
        for j in self.jobs:
            if j.platform not in known_p:
                raise ValueError(f"job {j.id!r} uses unknown platform {j.platform!r}")
            if j.start_cost is not None and len(j.start_cost) != self.horizon:
                raise ValueError(f"job {j.id!r} start_cost needs {self.horizon} values")
            if j.release + j.duration > self.horizon:
                raise ValueError(f"job {j.id!r} cannot fit in the horizon after its release")
        self._job = {j.id: j for j in self.jobs}
        for d in self.dependencies:
            if d.before not in self._job or d.after not in self._job:
                raise ValueError(f"dependency {d.before!r} -> {d.after!r} names an unknown job")
            if d.before == d.after:
                raise ValueError(f"job {d.before!r} cannot depend on itself")
            if self._job[d.before].optional and not self._job[d.after].optional:
                raise ValueError(
                    f"mandatory job {d.after!r} cannot depend on optional job {d.before!r}: "
                    "skipping the predecessor would force skipping it"
                )
        self._check_acyclic()
        self.segment_gaps = {
            check_id(s, "segment"): as_int(g, f"segment {s!r} gap", lo=1)
            for s, g in self.segment_gaps.items()
        }
        self._platform = {p.id: p for p in self.platforms}
        self._arrays = _Arrays(self)

    def _check_acyclic(self) -> None:
        succ: dict[str, list[str]] = {}
        for d in self.dependencies:
            succ.setdefault(d.before, []).append(d.after)
        state: dict[str, int] = {}

        def visit(u: str) -> None:
            state[u] = 1
            for v in succ.get(u, []):
                if state.get(v) == 1:
                    raise ValueError(f"dependency cycle through {v!r}")
                if v not in state:
                    visit(v)
            state[u] = 2

        for j in self.jobs:
            if j.id not in state:
                visit(j.id)

    def job(self, jid: str) -> Job:
        return self._job[jid]

    def capacity(self, pid: str) -> np.ndarray:
        cap = self._platform[pid].capacity
        return np.array(cap if isinstance(cap, tuple) else [cap] * self.horizon, dtype=np.intp)

    def starts(self, jid: str) -> range:
        """Start slots that respect release and fit the horizon."""
        j = self._job[jid]
        return range(j.release, self.horizon - j.duration + 1)

    def job_cost(self, jid: str, start: int | None) -> float:
        """Lateness plus start preference of one job, or its skip cost."""
        j = self._job[jid]
        if start is None:
            return float("inf") if j.skip_cost is None else j.skip_cost
        cost = j.start_cost[start] if j.start_cost is not None else 0.0
        if j.due is not None:
            cost += j.lateness_weight * max(0, start + j.duration - j.due)
        return cost

    # --- serialization: the contract between Spark jobs and the resolver ---

    def to_dict(self) -> dict[str, Any]:
        return {
            "horizon": self.horizon,
            "platforms": [
                {
                    "id": p.id,
                    "capacity": list(p.capacity) if isinstance(p.capacity, tuple) else p.capacity,
                }
                for p in self.platforms
            ],
            "jobs": [
                {
                    "id": j.id,
                    "platform": j.platform,
                    "load": j.load,
                    "duration": j.duration,
                    "release": j.release,
                    "due": j.due,
                    "lateness_weight": j.lateness_weight,
                    "start_cost": list(j.start_cost) if j.start_cost is not None else None,
                    "skip_cost": j.skip_cost,
                    "segments": list(j.segments),
                }
                for j in self.jobs
            ],
            "dependencies": [
                {"before": d.before, "after": d.after, "lag": d.lag} for d in self.dependencies
            ],
            "segment_gaps": dict(sorted(self.segment_gaps.items())),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SchedulingProblem:
        def seq(v: Sequence | None):
            return tuple(v) if v is not None else None

        return cls(
            horizon=d["horizon"],
            platforms=[
                Platform(
                    p["id"],
                    seq(p["capacity"]) if isinstance(p["capacity"], list) else p["capacity"],
                )
                for p in d["platforms"]
            ],
            jobs=[
                Job(
                    id=j["id"],
                    platform=j["platform"],
                    load=j.get("load", 1),
                    duration=j.get("duration", 1),
                    release=j.get("release", 0),
                    due=j.get("due"),
                    lateness_weight=j.get("lateness_weight", 1.0),
                    start_cost=seq(j.get("start_cost")),
                    skip_cost=j.get("skip_cost"),
                    segments=tuple(j.get("segments", ())),
                )
                for j in d["jobs"]
            ],
            dependencies=[
                Dependency(x["before"], x["after"], x.get("lag", 0))
                for x in d.get("dependencies", [])
            ],
            segment_gaps=dict(d.get("segment_gaps") or {}),
        )


class _Arrays:
    """Dense views: per-job start costs (inf where not allowed) and capacities."""

    def __init__(self, p: SchedulingProblem):
        self.ids = [j.id for j in p.jobs]
        self.index = {jid: i for i, jid in enumerate(self.ids)}
        n, T = len(self.ids), p.horizon
        self.T = T
        self.cost = np.full((n, T), np.inf)
        for i, j in enumerate(p.jobs):
            for s in p.starts(j.id):
                self.cost[i, s] = p.job_cost(j.id, s)
        self.skip = np.array(
            [j.skip_cost if j.skip_cost is not None else np.inf for j in p.jobs], dtype=float
        )
        self.dur = np.array([j.duration for j in p.jobs], dtype=np.intp)
        self.load = np.array([j.load for j in p.jobs], dtype=np.intp)
        pidx = {pl.id: k for k, pl in enumerate(p.platforms)}
        self.plat = np.array([pidx[j.platform] for j in p.jobs], dtype=np.intp)
        self.cap = np.array([p.capacity(pl.id) for pl in p.platforms], dtype=np.intp).reshape(
            len(p.platforms), T
        )
        self.deps = [(self.index[d.before], self.index[d.after], d.lag) for d in p.dependencies]
        # pairs of jobs sharing a segment, with the largest gap among shared segments
        gaps: dict[tuple[int, int], int] = {}
        by_seg: dict[str, list[int]] = {}
        for i, j in enumerate(p.jobs):
            for s in j.segments:
                by_seg.setdefault(s, []).append(i)
        for s, members in by_seg.items():
            g = p.segment_gaps.get(s)
            if not g:
                continue
            for a in range(len(members)):
                for b in range(a + 1, len(members)):
                    key = (members[a], members[b])
                    gaps[key] = max(gaps.get(key, 0), g)
        self.gaps = gaps

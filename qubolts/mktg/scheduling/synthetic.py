"""Synthetic scheduling problems with realistic structure, for tests and benchmarks."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .model import Dependency, Job, Platform, SchedulingProblem


def synthetic_problem(
    n: int = 20,
    seed: int = 0,
    *,
    horizon: int = 24,
    ad_platforms: int = 2,
    utilization: float = 0.6,
    optional_share: float = 0.3,
    chain_share: float = 0.4,
    segments: int | None = None,
    gap: int = 3,
    peak: tuple[int, int] = (9, 18),
    peak_cost: float = 0.5,
) -> SchedulingProblem:
    """Generate a reproducible problem.

    A warehouse platform runs audience refreshes; ad platforms run syncs and
    sends. ``chain_share`` of the jobs come as refresh -> sync pairs. Releases
    cluster early in the horizon so demand peaks. Capacity per platform is
    set so average utilization over the horizon is ``utilization``, but never
    below the peak of a planted schedule that meets every rule (see
    ``_plant``), so every problem is feasible. Above roughly 0.6 the planted
    peak usually binds and higher values change little. Starting in
    peak hours costs ``peak_cost`` per unit of load. Optional jobs can be
    skipped at a cost of 4-10x their lateness weight. Jobs on ad platforms
    reach one of ``segments`` user segments, which need ``gap`` slots between
    touches. A job whose drawn segment could no longer fit it (the spacing
    chain would run past the horizon) moves to the segment that frees up
    first, or to a new one, so spacing alone never makes a problem infeasible.
    """
    rng = np.random.default_rng(seed)
    segments = segments or max(1, n // 5)
    plat_ids = ["warehouse"] + [f"ads_{k}" for k in range(ad_platforms)]

    def make(i: int, platform: str, release: int, optional: bool) -> Job:
        duration = int(rng.integers(1, 4))
        load = int(rng.integers(1, 4))
        release = min(release, horizon - duration)
        due = min(horizon, release + duration + int(rng.integers(0, 7)))
        weight = round(float(rng.uniform(1.0, 5.0)), 2)
        start_cost = tuple(
            round(peak_cost * load, 4) if peak[0] <= t < peak[1] else 0.0 for t in range(horizon)
        )
        segs = () if platform == "warehouse" else (f"seg_{int(rng.integers(0, segments))}",)
        return Job(
            f"job_{i:03d}",
            platform,
            load=load,
            duration=duration,
            release=release,
            due=due,
            lateness_weight=weight,
            start_cost=start_cost,
            skip_cost=round(weight * float(rng.uniform(4, 10)), 2) if optional else None,
            segments=segs,
        )

    jobs: list[Job] = []
    deps: list[Dependency] = []
    while len(jobs) < n:
        release = int(min(rng.exponential(horizon / 4), horizon - 4))
        if len(jobs) + 2 <= n and rng.random() < chain_share:
            refresh = make(len(jobs), "warehouse", release, optional=False)
            jobs.append(refresh)
            sync = make(
                len(jobs),
                plat_ids[1 + int(rng.integers(0, ad_platforms))],
                min(release + refresh.duration, horizon - 3),
                optional=rng.random() < optional_share,
            )
            if refresh.release + refresh.duration + sync.duration > horizon:
                # pull the refresh earlier so the pair fits before the horizon
                refresh = replace(refresh, release=horizon - refresh.duration - sync.duration)
                jobs[-1] = refresh
                sync = replace(sync, release=refresh.release + refresh.duration)
            jobs.append(sync)
            deps.append(Dependency(refresh.id, sync.id))
        else:
            platform = plat_ids[int(rng.integers(0, len(plat_ids)))]
            jobs.append(make(len(jobs), platform, release, rng.random() < optional_share))

    jobs, peaks, _ = _plant(jobs, deps, horizon, gap, plat_ids)
    n_segments = max([segments] + [int(j.segments[0][4:]) + 1 for j in jobs if j.segments])
    platforms = []
    for pid in plat_ids:
        demand = sum(j.load * j.duration for j in jobs if j.platform == pid)
        cap = max(peaks[pid], math.ceil(demand / (horizon * utilization)))
        platforms.append(Platform(pid, cap))
    return SchedulingProblem(
        horizon, platforms, jobs, deps, {f"seg_{s}": gap for s in range(n_segments)}
    )


def _plant(
    jobs: list[Job], deps: list[Dependency], horizon: int, gap: int, plat_ids: list[str]
) -> tuple[list[Job], dict[str, int], dict[str, int]]:
    """Plant a schedule that meets every release, precedence and spacing rule,
    and return the jobs (some moved to another segment) with the planted peak
    load per platform. Capacity of at least that peak makes the problem
    feasible by construction.

    Jobs go in release order (refreshes are released before their syncs),
    each at its least-loaded start. A touch keeps its drawn segment unless that
    segment's spacing would push it past the horizon; then it moves to the
    segment that frees up first, or to a new one.
    """
    pred = {d.after: d.before for d in deps}
    succ_dur = {d.before: next(j.duration for j in jobs if j.id == d.after) for d in deps}
    usage = {pid: np.zeros(horizon, dtype=int) for pid in plat_ids}
    start: dict[str, int] = {}
    free: dict[str, int] = {}  # segment -> earliest start of its next touch
    out = {j.id: j for j in jobs}
    for j in sorted(jobs, key=lambda j: (j.release, j.id)):
        latest = horizon - j.duration - succ_dur.get(j.id, 0)
        earliest = j.release
        if j.id in pred:
            b = out[pred[j.id]]
            earliest = max(earliest, start[b.id] + b.duration)
        if j.segments:
            seg = j.segments[0]
            if max(earliest, free.get(seg, 0)) > latest:
                fits = [k for k, t in free.items() if max(earliest, t) <= latest]
                if fits:
                    seg = min(fits, key=lambda k: (free[k], k))
                else:
                    seg = f"seg_{len(free)}"
                    while seg in free:
                        seg = f"seg_{int(seg[4:]) + 1}"
                out[j.id] = j = replace(j, segments=(seg,))
            earliest = max(earliest, free.get(seg, 0))
        u = usage[j.platform]
        s = min(
            range(earliest, latest + 1),
            key=lambda t: (int(u[t : t + j.duration].max()), t),  # noqa: B023
        )
        u[s : s + j.duration] += j.load
        start[j.id] = s
        if j.segments:
            free[j.segments[0]] = s + gap
    peaks = {pid: max(1, int(u.max())) for pid, u in usage.items()}
    return [out[j.id] for j in jobs], peaks, start

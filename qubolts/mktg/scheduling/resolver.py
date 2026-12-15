"""The scheduling qubolt."""

from __future__ import annotations

import heapq

import dimod
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from qubolts.core.contract import Resolver
from qubolts.core.qubo import default_penalty

from .model import Decision, SchedulingProblem, _Arrays

_EPS = 1e-9
SKIP = -1  # optional job not run
UNSET = -2  # not placed yet (repair / greedy internals only)


class Scheduling(Resolver[SchedulingProblem, Decision]):
    """Schedule jobs into slots under capacity, dependencies and contact spacing.

    Encoding: ``(job_id, s)`` = job starts in slot ``s`` (only release- and
    horizon-feasible slots get a variable) plus ``(job_id, -1)`` = skip for
    optional jobs, one-hot per job. Capacity per platform and slot is a linear
    inequality penalty; dependencies and contact spacing are pairwise
    penalties on conflicting start pairs, which is where a QUBO is natural.

    Classical reference: earliest-due-date list scheduling (topological order,
    then due date and weight), which is also the fallback, followed by local
    search. The strongest classical tools for scheduling are constraint
    programming and MILP (e.g. OR-Tools CP-SAT); they are not dependencies of
    qubolts, so benchmark against them before claiming an advantage.

    Args:
        penalty_factor: multiplier on the automatic constraint penalty weight.
        polish: run local search on every repaired sample.
        max_rounds: local search iteration limit.
    """

    name = "mktg.scheduling"

    def __init__(self, penalty_factor: float = 1.5, polish: bool = True, max_rounds: int = 300):
        self.penalty_factor = penalty_factor
        self.polish = polish
        self.max_rounds = max_rounds

    # --- encoding ---------------------------------------------------------------

    def build_bqm(self, problem: SchedulingProblem) -> dimod.BinaryQuadraticModel:
        A = problem._arrays
        finite = np.isfinite(A.cost)
        costs = [c for c in A.cost[finite]] + [c for c in A.skip if np.isfinite(c)]
        scale = max((abs(c) for c in costs), default=1.0) or 1.0
        bqm = dimod.BinaryQuadraticModel(vartype="BINARY")
        starts = {i: np.flatnonzero(finite[i]).tolist() for i in range(len(A.ids))}
        for i, jid in enumerate(A.ids):
            for s in starts[i]:
                bqm.add_linear((jid, s), A.cost[i, s] / scale)
            if np.isfinite(A.skip[i]):
                bqm.add_linear((jid, SKIP), A.skip[i] / scale)
        lam = max(1.0, default_penalty(bqm, self.penalty_factor))

        for i, jid in enumerate(A.ids):
            terms = [((jid, s), 1) for s in starts[i]]
            if np.isfinite(A.skip[i]):
                terms.append(((jid, SKIP), 1))
            bqm.add_linear_equality_constraint(terms, lagrange_multiplier=lam, constant=-1)

        # capacity per platform and slot
        for k in range(A.cap.shape[0]):
            for t in range(A.T):
                terms = [
                    ((A.ids[i], s), int(A.load[i]))
                    for i in np.flatnonzero(A.plat == k)
                    for s in starts[i]
                    if s <= t < s + A.dur[i]
                ]
                most = sum(
                    int(A.load[i])
                    for i in np.flatnonzero(A.plat == k)
                    if any(s <= t < s + A.dur[i] for s in starts[i])
                )
                cap = int(A.cap[k, t])
                if most <= cap or not terms:
                    continue
                if cap == 0:
                    for v, _ in terms:
                        bqm.add_linear(v, lam)
                    continue
                bqm.add_linear_inequality_constraint(
                    terms, lagrange_multiplier=lam, label=f"cap_{k}_{t}", lb=0, ub=cap
                )

        # dependencies: after must start once before has ended (+ lag); a skipped
        # predecessor forces the successor to be skipped too
        for b, a, lag in A.deps:
            for sb in starts[b]:
                for sa in starts[a]:
                    if sa < sb + A.dur[b] + lag:
                        bqm.add_quadratic((A.ids[b], sb), (A.ids[a], sa), lam)
            if np.isfinite(A.skip[b]):
                for sa in starts[a]:
                    bqm.add_quadratic((A.ids[b], SKIP), (A.ids[a], sa), lam)

        # contact spacing between jobs that reach a common segment
        for (a, b), g in A.gaps.items():
            for sa in starts[a]:
                for sb in starts[b]:
                    if abs(sa - sb) < g:
                        bqm.add_quadratic((A.ids[a], sa), (A.ids[b], sb), lam)
        return bqm

    def decode(self, problem: SchedulingProblem, sample: dict) -> Decision:
        """Start per job. Several starts: keep the cheapest. None: skip if
        optional, otherwise the cheapest allowed start (repair fixes conflicts)."""
        A = problem._arrays
        picked: dict[int, list[int]] = {}
        for v, x in sample.items():
            if x and isinstance(v, tuple) and len(v) == 2 and v[0] in A.index:
                i, s = A.index[v[0]], v[1]
                if isinstance(s, int) and (s == SKIP or 0 <= s < A.T):
                    picked.setdefault(i, []).append(s)
        out: Decision = {}
        for i, jid in enumerate(A.ids):
            options = [s for s in picked.get(i, []) if s == SKIP or np.isfinite(A.cost[i, s])]
            if not options:
                if np.isfinite(A.skip[i]):
                    continue
                options = [int(np.argmin(A.cost[i]))]
            best = min(options, key=lambda s: A.skip[i] if s == SKIP else A.cost[i, s])
            if best != SKIP:
                out[jid] = int(best)
        return out

    # --- business logic ---------------------------------------------------------

    def objective(self, problem: SchedulingProblem, decision: Decision) -> float:
        """Negative total cost: lateness + start preferences + skipped jobs."""
        return -self._cost(problem._arrays, self._to_state(problem._arrays, decision))

    def is_feasible(self, problem: SchedulingProblem, decision: Decision) -> bool:
        A = problem._arrays
        if any(jid not in A.index for jid in decision):
            return False
        if any(
            isinstance(s, bool) or not isinstance(s, (int, np.integer)) for s in decision.values()
        ):
            return False
        return not self._violating_jobs(A, self._to_state(A, decision))

    def timetable(self, problem: SchedulingProblem, decision: Decision) -> dict[str, np.ndarray]:
        """Load per platform and slot, for checking a plan against rate limits."""
        A = problem._arrays
        U = self._usage(A, self._to_state(A, decision))
        return {pl.id: U[k] for k, pl in enumerate(problem.platforms)}

    # --- baselines --------------------------------------------------------------

    def baseline(self, problem: SchedulingProblem) -> Decision:
        """Earliest-due-date list scheduling: jobs in dependency order, most
        urgent first, each at its cheapest feasible start or (second pass) its
        earliest one, keeping the better plan; optional jobs that
        fit nowhere are skipped. Mandatory jobs that fit nowhere are placed at
        their least-conflicting start, so the result can be infeasible when
        capacity is truly short."""
        A = problem._arrays
        st = np.full(len(A.ids), UNSET, dtype=np.intp)
        return self._to_decision(A, self._best_insert(problem, A, st, range(len(A.ids))))

    def _cached_baseline(self, problem: SchedulingProblem) -> Decision:
        """The baseline, computed once per problem (repair may need it per sample)."""
        cached = problem.__dict__.get("_baseline_cache")
        if cached is None:
            cached = problem.__dict__["_baseline_cache"] = self.baseline(problem)
        return dict(cached)

    # --- repair and local search -----------------------------------------------

    def repair(self, problem: SchedulingProblem, decision: Decision) -> Decision:
        """Pull every job in a conflict (and everything that depends on it) out
        of the schedule and re-insert them in earliest-due-date order."""
        A = problem._arrays
        st = self._to_state(A, decision)
        bad = self._violating_jobs(A, st)
        if bad:
            pulled = self._with_descendants(A, bad)
            st[list(pulled)] = UNSET
            st = self._best_insert(problem, A, st, pulled)
        if self._violating_jobs(A, st):  # the sample's frame is unworkable: rebuild
            st = self._to_state(A, self._cached_baseline(problem))
        if self.polish and not self._violating_jobs(A, st):
            st = self._local_search(problem, A, st)
        return self._to_decision(A, st)

    def local_search(self, problem: SchedulingProblem, decision: Decision) -> Decision:
        """Best-improvement search from a feasible schedule.

        Moves: move one job to its best feasible start (or skip / un-skip an
        optional job); exchange the starts of two jobs; and eject: put a job
        at a cheaper start, pull out the few jobs it now conflicts with (and
        their dependants) and re-insert them elsewhere.
        """
        A = problem._arrays
        return self._to_decision(A, self._local_search(problem, A, self._to_state(A, decision)))

    # --- internals (st[i] = start slot, SKIP or UNSET) ---------------------------

    @staticmethod
    def _to_state(A: _Arrays, decision: Decision) -> np.ndarray:
        st = np.full(len(A.ids), SKIP, dtype=np.intp)
        for jid, s in decision.items():
            st[A.index[jid]] = s
        return st

    @staticmethod
    def _to_decision(A: _Arrays, st: np.ndarray) -> Decision:
        return {A.ids[i]: int(s) for i, s in enumerate(st) if s >= 0}

    @staticmethod
    def _cost(A: _Arrays, st: np.ndarray) -> float:
        total = 0.0
        for i, s in enumerate(st):
            if s >= 0:
                total += A.cost[i, s] if 0 <= s < A.T else np.inf
            else:
                total += A.skip[i]
        return float(total)

    @staticmethod
    def _usage(A: _Arrays, st: np.ndarray, exclude: int | None = None) -> np.ndarray:
        U = np.zeros_like(A.cap)
        for i, s in enumerate(st):
            if s >= 0 and i != exclude:
                U[A.plat[i], s : s + A.dur[i]] += A.load[i]
        return U

    @staticmethod
    def _preds_succs(A: _Arrays):
        preds: dict[int, list[tuple[int, int]]] = {}
        succs: dict[int, list[tuple[int, int]]] = {}
        for b, a, lag in A.deps:
            preds.setdefault(a, []).append((b, lag))
            succs.setdefault(b, []).append((a, lag))
        return preds, succs

    def _violating_jobs(self, A: _Arrays, st: np.ndarray) -> set[int]:
        bad: set[int] = set()
        for i, s in enumerate(st):
            if s == SKIP and not np.isfinite(A.skip[i]):
                bad.add(i)  # mandatory job not run
            elif s >= 0 and not (s < A.T and np.isfinite(A.cost[i, s])):
                bad.add(i)  # before release or past the horizon
        U = self._usage(A, st)
        over = U > A.cap
        if over.any():
            for i, s in enumerate(st):
                if s >= 0 and over[A.plat[i], s : s + A.dur[i]].any():
                    bad.add(i)
        # both sides of a broken dependency or spacing clash: either may be the
        # one that has to move (the other can be pinned by its window)
        for b, a, lag in A.deps:
            if st[a] >= 0 and (st[b] < 0 or st[a] < st[b] + A.dur[b] + lag):
                bad.update((a, b))
        for (a, b), g in A.gaps.items():
            if st[a] >= 0 and st[b] >= 0 and abs(int(st[a]) - int(st[b])) < g:
                bad.update((a, b))
        return bad

    def _with_descendants(self, A: _Arrays, jobs: set[int]) -> set[int]:
        _, succs = self._preds_succs(A)
        out, stack = set(jobs), list(jobs)
        while stack:
            for a, _ in succs.get(stack.pop(), []):
                if a not in out:
                    out.add(a)
                    stack.append(a)
        return out

    def _allowed_starts(self, A: _Arrays, st: np.ndarray, i: int, U: np.ndarray, preds, succs):
        """Bool over slots: job i can start there given every other placed job
        (``U`` must exclude job i). Unset jobs are ignored."""
        d = int(A.dur[i])
        ok = np.isfinite(A.cost[i]).copy()
        slack = A.cap[A.plat[i]] - U[A.plat[i]]
        fits = sliding_window_view(slack, d).min(axis=1) >= A.load[i]
        ok[: len(fits)] &= fits
        ok[len(fits) :] = False
        slots = np.arange(A.T)
        for b, lag in preds.get(i, []):
            if st[b] == SKIP:
                ok[:] = False
            elif st[b] >= 0:
                ok &= slots >= st[b] + A.dur[b] + lag
        for a, lag in succs.get(i, []):
            if st[a] >= 0:
                ok &= slots + d + lag <= st[a]
        for (a, b), g in A.gaps.items():
            other = b if a == i else a if b == i else None
            if other is not None and st[other] >= 0:
                ok &= np.abs(slots - st[other]) >= g
        return ok

    def _skip_allowed(self, A: _Arrays, st: np.ndarray, i: int, succs) -> bool:
        return bool(np.isfinite(A.skip[i])) and all(st[a] < 0 for a, _ in succs.get(i, []))

    def _order(self, problem: SchedulingProblem, A: _Arrays, jobs) -> list[int]:
        """Topological order within ``jobs``, most urgent first."""
        jobs = set(jobs)
        preds, succs = self._preds_succs(A)
        indeg = {i: sum(1 for b, _ in preds.get(i, []) if b in jobs) for i in jobs}

        def key(i: int):
            j = problem.jobs[i]
            due = j.due if j.due is not None else A.T * 10
            return (due, -j.lateness_weight, i)

        heap = [(key(i), i) for i in jobs if indeg[i] == 0]
        heapq.heapify(heap)
        order = []
        while heap:
            _, i = heapq.heappop(heap)
            order.append(i)
            for a, _ in succs.get(i, []):
                if a in indeg:
                    indeg[a] -= 1
                    if indeg[a] == 0:
                        heapq.heappush(heap, (key(a), a))
        return order

    def _insert(
        self, problem: SchedulingProblem, A: _Arrays, st: np.ndarray, jobs, mode: str = "cheapest"
    ) -> np.ndarray:
        """Place ``jobs`` in dependency / urgency order. ``mode="cheapest"`` puts
        each at its cheapest feasible start; ``"earliest"`` at its earliest
        (classic serial list scheduling, which packs capacity tightly)."""
        st = st.copy()
        preds, succs = self._preds_succs(A)
        for i in self._order(problem, A, jobs):
            U = self._usage(A, st, exclude=i)
            ok = self._allowed_starts(A, st, i, U, preds, succs)
            if ok.any():
                if mode == "earliest":
                    st[i] = int(np.argmax(ok))
                else:
                    st[i] = int(np.argmin(np.where(ok, A.cost[i], np.inf)))
            elif np.isfinite(A.skip[i]):
                st[i] = SKIP
            else:  # mandatory and nowhere fits: least overflow, then cheapest
                d = int(A.dur[i])
                over = np.full(A.T, np.inf)
                for s in np.flatnonzero(np.isfinite(A.cost[i])):
                    over[s] = np.maximum(
                        U[A.plat[i], s : s + d] + A.load[i] - A.cap[A.plat[i], s : s + d], 0
                    ).sum()
                st[i] = int(np.lexsort((A.cost[i], over))[0])
        return st

    def _best_insert(
        self, problem: SchedulingProblem, A: _Arrays, st: np.ndarray, jobs, rescue: bool = True
    ) -> np.ndarray:
        """Insert with both modes; prefer feasible, then cheaper. If neither is
        feasible and ``rescue`` is set, run min-conflicts from the less violated one."""
        trials = [self._insert(problem, A, st, jobs, mode) for mode in ("cheapest", "earliest")]
        best = min(trials, key=lambda t: (self._violation_score(A, t), self._cost(A, t)))
        if rescue and self._violation_score(A, best):
            best = self._min_conflicts(A, best)
        return best

    def _violation_score(self, A: _Arrays, st: np.ndarray) -> float:
        """Capacity overflow units + broken dependencies + spacing clashes +
        unplaced mandatory jobs + starts outside a job's window."""
        score = float(np.maximum(self._usage(A, st) - A.cap, 0).sum())
        for i, s in enumerate(st):
            if s < 0 and not np.isfinite(A.skip[i]):
                score += 10.0
            elif s >= 0 and not (s < A.T and np.isfinite(A.cost[i, s])):
                score += 10.0
        for b, a, lag in A.deps:
            if st[a] >= 0 and (st[b] < 0 or st[a] < st[b] + A.dur[b] + lag):
                score += 1.0
        for (a, b), g in A.gaps.items():
            if st[a] >= 0 and st[b] >= 0 and abs(int(st[a]) - int(st[b])) < g:
                score += 1.0
        return score

    def _violations_by_start(self, A: _Arrays, st: np.ndarray, i: int, preds, succs):
        """Violations job ``i`` adds at each start slot (inf outside its window)
        and if skipped, holding every other job fixed. Vectorized over slots."""
        d, k = int(A.dur[i]), A.plat[i]
        U = self._usage(A, st, exclude=i)[k]
        cap = A.cap[k]
        extra = np.maximum(U + A.load[i] - cap, 0) - np.maximum(U - cap, 0)
        by_start = np.full(A.T, np.inf)
        window = sliding_window_view(extra, d).sum(axis=1).astype(float)
        by_start[: len(window)] = window
        by_start[~np.isfinite(A.cost[i])] = np.inf
        slots = np.arange(A.T)
        skip = 0.0 if np.isfinite(A.skip[i]) else 10.0
        for b, lag in preds.get(i, []):
            if st[b] == SKIP:
                by_start += 1.0
            elif st[b] >= 0:
                by_start += slots < st[b] + A.dur[b] + lag
        for a, lag in succs.get(i, []):
            if st[a] >= 0:
                by_start += slots + d + lag > st[a]
                skip += 1.0  # the successor would run without its predecessor
        for (a, b), g in A.gaps.items():
            other = b if a == i else a if b == i else None
            if other is not None and st[other] >= 0:
                by_start += np.abs(slots - st[other]) < g
        return by_start, skip

    def _min_conflicts(self, A: _Arrays, st: np.ndarray, iters: int | None = None) -> np.ndarray:
        """Min-conflicts repair: move a job in conflict to the start (or skip,
        for optional jobs) adding the fewest violations, cheapest on ties. A
        seeded random choice of job and an occasional random move (random
        walk) escape plateaus; returns the schedule with the fewest
        conflicting jobs seen."""
        rng = np.random.default_rng(0)
        preds, succs = self._preds_succs(A)
        st = st.copy()
        st[st == UNSET] = SKIP
        best, best_bad = st.copy(), len(self._violating_jobs(A, st))
        # stops as soon as the schedule is feasible, so the budget only binds
        # on hard (or infeasible) problems
        for _ in range(iters or min(500 * max(1, len(st)), 50_000)):
            bad = sorted(self._violating_jobs(A, st))
            if not bad:
                return st
            if len(bad) < best_bad:
                best, best_bad = st.copy(), len(bad)
            i = bad[int(rng.integers(len(bad)))]
            if rng.random() < 0.1:  # random walk: escape plateaus
                window = np.flatnonzero(np.isfinite(A.cost[i]))
                st[i] = int(window[int(rng.integers(len(window)))])
                continue
            by_start, skip = self._violations_by_start(A, st, i, preds, succs)
            # rank by violations, then own cost, then a random tie-break
            noise = rng.random(A.T) * 1e-6
            key = by_start * 1e6 + np.where(np.isfinite(A.cost[i]), A.cost[i], 0.0) + noise
            s = int(np.argmin(key))
            skip_key = skip * 1e6 + (A.skip[i] if np.isfinite(A.skip[i]) else 0.0)
            st[i] = SKIP if np.isfinite(A.skip[i]) and skip_key < key[s] else s
        return st if not self._violating_jobs(A, st) else best

    def _conflicts(
        self, A: _Arrays, st: np.ndarray, i: int, s: int, preds, succs
    ) -> set[int] | None:
        """Jobs to pull out if job i starts at s; None if s breaks i's own
        predecessors (those stay put)."""
        d = int(A.dur[i])
        for b, lag in preds.get(i, []):
            if st[b] == SKIP or (st[b] >= 0 and s < st[b] + A.dur[b] + lag):
                return None
        out: set[int] = set()
        for a, lag in succs.get(i, []):
            if st[a] >= 0 and st[a] < s + d + lag:
                out.add(a)
        for (a, b), g in A.gaps.items():
            other = b if a == i else a if b == i else None
            if other is not None and st[other] >= 0 and abs(int(st[other]) - s) < g:
                out.add(other)
        k = A.plat[i]
        U = self._usage(A, st, exclude=i)
        if (U[k, s : s + d] + A.load[i] > A.cap[k, s : s + d]).any():
            for j in np.flatnonzero((st >= 0) & (A.plat == k)):
                if j != i and st[j] < s + d and s < st[j] + A.dur[j]:
                    out.add(int(j))
        return out

    def _local_search(self, problem: SchedulingProblem, A: _Arrays, st: np.ndarray) -> np.ndarray:
        st = st.copy()
        n = len(st)
        if n == 0:
            return st
        preds, succs = self._preds_succs(A)
        tol = _EPS * max(1.0, float(np.nanmax(np.where(np.isfinite(A.cost), A.cost, 0.0))))

        def current(i: int) -> float:
            return A.cost[i, st[i]] if st[i] >= 0 else A.skip[i]

        for _ in range(self.max_rounds):
            best_gain, best = tol, None
            for i in range(n):
                U = self._usage(A, st, exclude=i)
                ok = self._allowed_starts(A, st, i, U, preds, succs)
                cur = current(i)
                if ok.any():
                    s = int(np.argmin(np.where(ok, A.cost[i], np.inf)))
                    if cur - A.cost[i, s] > best_gain:
                        best_gain, best = cur - A.cost[i, s], {i: s}
                if st[i] >= 0 and self._skip_allowed(A, st, i, succs):
                    if cur - A.skip[i] > best_gain:
                        best_gain, best = cur - A.skip[i], {i: SKIP}
            # exchange the starts of two scheduled jobs
            placed = np.flatnonzero(st >= 0)
            for x, i in enumerate(placed):
                for j in placed[x + 1 :]:
                    si, sj = int(st[i]), int(st[j])
                    if si == sj:
                        continue
                    gain = A.cost[i, si] + A.cost[j, sj] - A.cost[i, sj] - A.cost[j, si]
                    if not gain > best_gain:
                        continue
                    trial = st.copy()
                    trial[i], trial[j] = sj, si
                    if not self._violating_jobs(A, trial):
                        best_gain, best = gain, {int(i): sj, int(j): si}
            # eject: a cheaper start for i, re-inserting the jobs it displaces
            base = self._cost(A, st)
            for i in range(n):
                cur = current(i)
                for s in np.flatnonzero(A.cost[i] < cur - best_gain):
                    s = int(s)
                    hit = self._conflicts(A, st, i, s, preds, succs)
                    if hit is None or not hit or len(hit) > 3:
                        continue  # no conflict means a plain move covers it
                    pulled = self._with_descendants(A, hit) - {i}
                    trial = st.copy()
                    trial[list(pulled)] = UNSET
                    trial[i] = s
                    trial = self._best_insert(problem, A, trial, pulled, rescue=False)
                    gain = base - self._cost(A, trial)
                    if gain > best_gain and not self._violating_jobs(A, trial):
                        best_gain = gain
                        best = {j: int(trial[j]) for j in range(n) if trial[j] != st[j]}
            if best is None:
                return st
            for i, s in best.items():
                st[i] = s
        return st

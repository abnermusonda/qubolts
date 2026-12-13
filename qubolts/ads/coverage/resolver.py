"""The coverage qubolt."""

from __future__ import annotations

import dimod
import numpy as np

from qubolts.core.contract import Resolver
from qubolts.core.qubo import add_budget_constraint, default_penalty, is_slack

from .model import CoverageProblem, Decision, _Arrays, effective_share_derivatives

_EPS = 1e-9
#: cap on elements per pair-move tensor chunk (keeps memory ~ tens of MB)
_CHUNK_ELEMS = 4_000_000


class Coverage(Resolver[CoverageProblem, Decision]):
    """Choose publishers that maximize reach at an effective frequency within budget.

    Encoding: the true objective is not quadratic (Poisson tail probabilities),
    so the QUBO is its second-order Taylor expansion around an *operating
    point*: the exposure levels of the greedy + local search plan. Per cell, with
    ``lambda = sum_p f_p x_p`` and ``g`` the effective share::

        g(lambda) ~ g(l0) + g'(l0) (lambda - l0) + g''(l0) / 2 (lambda - l0)^2

    which expands into linear and pairwise terms in ``x``. Where a cell's
    operating exposure is below the inflection of its frequency curve (``g''
    > 0``, common for a minimum frequency of 2+), the pairwise terms reward
    complementary publishers: the structure greedy buying misses. Past the
    inflection they penalize duplication, as in plain reach. The expansion is
    local, so it is exact at the operating point and approximate elsewhere;
    decoded samples are repaired and polished against the *exact* objective,
    so it only has to point the sampler at good regions.

    Args:
        penalty_factor: multiplier on the automatic constraint penalty weight.
        budget_method / budget_resolution: see ``add_budget_constraint``.
        polish: run local search on every repaired sample.
        max_rounds: local search iteration limit.
    """

    name = "ads.coverage"

    def __init__(
        self,
        penalty_factor: float = 0.5,
        budget_method: str = "unbalanced",
        budget_resolution: float = 1 / 200,
        polish: bool = True,
        max_rounds: int = 200,
    ):
        self.penalty_factor = penalty_factor
        self.budget_method = budget_method
        self.budget_resolution = budget_resolution
        self.polish = polish
        self.max_rounds = max_rounds

    # --- encoding ---------------------------------------------------------------

    def surrogate(self, problem: CoverageProblem) -> tuple[float, np.ndarray, np.ndarray]:
        """Quadratic model ``offset + h.x + x.J.x`` (J strictly upper) of the objective.

        Exposed for inspection and testing; ``build_bqm`` minimizes its negative.
        """
        A = problem._arrays
        x0 = self._operating_point(problem)
        l0 = x0 @ A.F
        g0, g1, g2 = effective_share_derivatives(l0, A.fmin, A.fmax)
        g0, g1, g2 = g0 * A.w, g1 * A.w, g2 * A.w
        F = A.F
        # g0 + g1 (l - l0) + g2/2 (l - l0)^2, l = F.T x, x_p^2 = x_p
        offset = float(np.sum(g0 - g1 * l0 + 0.5 * g2 * l0**2))
        h = F @ g1 + 0.5 * (F**2) @ g2 - F @ (g2 * l0)
        J = np.triu((F * g2) @ F.T, k=1)
        return offset, h, J

    def _operating_point(self, problem: CoverageProblem) -> np.ndarray:
        """Greedy plus local search: the best cheap classical plan.

        Expanding around it rather than plain greedy keeps the quadratic model
        accurate where good plans are; on the synthetic benchmark at 120
        publishers and min frequency 3 this turned a 1.2% deficit against
        greedy + local search into a 2% gain.
        """
        A = problem._arrays
        x = self._greedy_fill(A, np.zeros(len(A.ids), dtype=bool))
        return self._local_search(A, x).astype(float)

    def build_bqm(self, problem: CoverageProblem) -> dimod.BinaryQuadraticModel:
        A = problem._arrays
        _, h, J = self.surrogate(problem)
        scale = float(np.max(np.abs(h), initial=0.0)) or 1.0
        bqm = dimod.BinaryQuadraticModel(vartype="BINARY")
        for i, pid in enumerate(A.ids):
            bqm.add_linear(pid, -h[i] / scale)
        rows, cols = np.nonzero(J)
        for i, j in zip(rows, cols, strict=True):
            bqm.add_quadratic(A.ids[i], A.ids[j], -J[i, j] / scale)

        penalty = default_penalty(bqm, self.penalty_factor)
        costs = {p.id: p.cost for p in problem.publishers}
        add_budget_constraint(
            bqm,
            costs,
            problem.budget,
            penalty=penalty,
            method=self.budget_method,
            resolution=problem.budget * self.budget_resolution,
            label="budget",
        )
        for ch, cap in sorted(problem.channel_caps.items()):
            ch_costs = {p.id: p.cost for p in problem.publishers if p.channel == ch}
            if not ch_costs:
                continue
            if cap <= 0:
                for v, c in ch_costs.items():
                    if c > 0:
                        bqm.add_linear(v, penalty)
                continue
            add_budget_constraint(
                bqm,
                ch_costs,
                cap,
                penalty=penalty,
                method=self.budget_method,
                resolution=cap * self.budget_resolution,
                label=f"cap_{ch}",
            )
        if problem.max_publishers is not None and problem.max_publishers < len(A.ids):
            bqm.add_linear_inequality_constraint(
                [(pid, 1) for pid in A.ids],
                lagrange_multiplier=penalty,
                label="max_publishers",
                lb=0,
                ub=problem.max_publishers,
            )
        return bqm

    def decode(self, problem: CoverageProblem, sample: dict) -> Decision:
        known = problem._by_id
        return frozenset(v for v, x in sample.items() if x and not is_slack(v) and v in known)

    # --- business logic ---------------------------------------------------------

    def objective(self, problem: CoverageProblem, decision: Decision) -> float:
        A = problem._arrays
        return float(A.value(self._to_x(A, decision) @ A.F))

    def cost(self, problem: CoverageProblem, decision: Decision) -> float:
        return sum(problem.publisher(p).cost for p in decision)

    def reach_report(self, problem: CoverageProblem, decision: Decision) -> dict[str, float]:
        """Expected people per frequency outcome, for planners: total population,
        people reached at least once, and reached within the effective band."""
        A = problem._arrays
        lam = self._to_x(A, decision) @ A.F
        return {
            "population": float(A.w.sum()),
            "reach_1plus": float((1.0 - np.exp(-lam)) @ A.w),
            "effective_reach": float(A.value(lam)),
            "avg_frequency_reached": float((lam @ A.w) / max((1.0 - np.exp(-lam)) @ A.w, _EPS)),
        }

    def is_feasible(self, problem: CoverageProblem, decision: Decision) -> bool:
        if any(p not in problem._by_id for p in decision):
            return False
        A = problem._arrays
        return bool(self._feasible_x(A, self._to_x(A, decision)))

    # --- baselines --------------------------------------------------------------

    def baseline(self, problem: CoverageProblem) -> Decision:
        """Greedy: repeatedly buy the publisher adding the most effective reach per dollar."""
        A = problem._arrays
        return self._to_decision(A, self._greedy_fill(A, np.zeros(len(A.ids), dtype=bool)))

    def naive_baseline(self, problem: CoverageProblem) -> Decision:
        """What a planner does with standalone reach curves: rank publishers by
        their own 1+ reach per dollar, ignoring duplication and the frequency target."""
        A = problem._arrays
        solo = (1.0 - np.exp(-A.F)) @ A.w
        order = np.argsort(-solo / np.maximum(A.cost, _EPS), kind="stable")
        x = np.zeros(len(A.ids), dtype=bool)
        for i in order:
            x[i] = True
            if not self._feasible_x(A, x):
                x[i] = False
        return self._to_decision(A, x)

    # --- repair and local search -----------------------------------------------

    def repair(self, problem: CoverageProblem, decision: Decision) -> Decision:
        """Drop the least efficient publishers until feasible, then top up greedily."""
        A = problem._arrays
        x = self._to_x(A, decision)
        x = self._greedy_fill(A, self._drop_until_feasible(A, x))
        if self.polish:
            x = self._local_search(A, x)
        return self._to_decision(A, x)

    def local_search(self, problem: CoverageProblem, decision: Decision) -> Decision:
        """Best-improvement search on the exact objective from a feasible decision.

        Moves: add one, drop one, swap one for one, add two at once. Adding a
        pair is what lets the search find complementary publishers that are
        each worthless alone at a high minimum frequency.
        """
        A = problem._arrays
        return self._to_decision(A, self._local_search(A, self._to_x(A, decision)))

    # --- vectorized internals ---------------------------------------------------

    @staticmethod
    def _to_x(A: _Arrays, decision) -> np.ndarray:
        x = np.zeros(len(A.ids), dtype=bool)
        for p in decision:
            x[A.index[p]] = True
        return x

    @staticmethod
    def _to_decision(A: _Arrays, x: np.ndarray) -> Decision:
        return frozenset(A.ids[i] for i in np.flatnonzero(x))

    @staticmethod
    def _channel_spend(A: _Arrays, x: np.ndarray) -> np.ndarray:
        out = np.zeros(len(A.caps))
        mask = x & (A.channel >= 0)
        np.add.at(out, A.channel[mask], A.cost[mask])
        return out

    def _feasible_x(self, A: _Arrays, x: np.ndarray) -> bool:
        if A.cost[x].sum() > A.budget + _EPS:
            return False
        if A.max_publishers is not None and x.sum() > A.max_publishers:
            return False
        return not (len(A.caps) and np.any(self._channel_spend(A, x) > A.caps + _EPS))

    def _drop_until_feasible(self, A: _Arrays, x: np.ndarray) -> np.ndarray:
        x = x.copy()
        while x.any() and not self._feasible_x(A, x):
            lam = x @ A.F
            cur = A.value(lam)
            sel = np.flatnonzero(x)
            # restrict to publishers in violated constraints when only caps bind
            over_budget = A.cost[x].sum() > A.budget + _EPS
            over_count = A.max_publishers is not None and x.sum() > A.max_publishers
            cand = sel
            if not (over_budget or over_count) and len(A.caps):
                over = self._channel_spend(A, x) > A.caps + _EPS
                ch = A.channel[sel]
                cand = sel[(ch >= 0) & over[np.where(ch >= 0, ch, 0)]]
            loss = cur - A.value(lam[None, :] - A.F[cand])
            if over_count and not over_budget:
                score = loss  # dropping any one helps equally: lose the least value
            else:
                score = loss / np.maximum(A.cost[cand], _EPS)
            x[cand[int(np.argmin(score))]] = False
        return x

    def _greedy_fill(self, A: _Arrays, x: np.ndarray) -> np.ndarray:
        x = x.copy()
        while True:
            free = np.flatnonzero(~x)
            if not len(free):
                return x
            lam = x @ A.F
            gain = A.value(lam[None, :] + A.F[free]) - A.value(lam)
            ok = gain > _EPS
            for k, i in enumerate(free):
                if ok[k]:
                    x[i] = True
                    ok[k] = self._feasible_x(A, x)
                    x[i] = False
            if not ok.any():
                return x
            ratio = np.where(ok, gain / np.maximum(A.cost[free], _EPS), -np.inf)
            x[free[int(np.argmax(ratio))]] = True

    def _cap_ok(self, A: _Arrays, chs, add_idx, drop_idx=None) -> np.ndarray:
        """Channel-cap feasibility of adding ``add_idx`` (and dropping ``drop_idx``)."""
        shape = np.shape(add_idx)
        if drop_idx is not None:
            shape = np.broadcast_shapes(shape, np.shape(drop_idx))
        ok = np.ones(shape, dtype=bool)
        for c in range(len(A.caps)):
            delta = np.where(A.channel[add_idx] == c, A.cost[add_idx], 0.0)
            if drop_idx is not None:
                delta = delta - np.where(A.channel[drop_idx] == c, A.cost[drop_idx], 0.0)
            ok &= (delta <= 0) | (chs[c] + delta <= A.caps[c] + _EPS)
        return ok

    def _best_move(self, A: _Arrays, x: np.ndarray):
        """Best ``(gain, adds, drops)`` over add / drop / swap / add-pair moves."""
        n, C = A.F.shape
        lam = x @ A.F
        cur = A.value(lam)
        spend = A.cost[x].sum()
        count = int(x.sum())
        room = A.max_publishers - count if A.max_publishers is not None else n
        chs = self._channel_spend(A, x) if len(A.caps) else None
        sel, free = np.flatnonzero(x), np.flatnonzero(~x)
        best = (-np.inf, (), ())

        def pick(gains: np.ndarray, ok: np.ndarray):
            g = np.where(ok, gains, -np.inf)
            k = int(np.argmax(g)) if g.size else 0
            return (float(g.flat[k]) if g.size else -np.inf), k

        if len(sel):  # drop one: always feasible from a feasible start
            g, k = pick(A.value(lam[None, :] - A.F[sel]) - cur, np.ones(len(sel), dtype=bool))
            if g > best[0]:
                best = (g, (), (sel[k],))
        if len(free) and room >= 1:  # add one
            ok = spend + A.cost[free] <= A.budget + _EPS
            if chs is not None:
                ok &= self._cap_ok(A, chs, free)
            g, k = pick(A.value(lam[None, :] + A.F[free]) - cur, ok)
            if g > best[0]:
                best = (g, (free[k],), ())
        step = max(1, _CHUNK_ELEMS // max(1, len(free) * C))
        if len(sel) and len(free):  # swap one out, one in
            for lo in range(0, len(sel), step):
                out = sel[lo : lo + step]
                lam2 = lam[None, None, :] - A.F[out][:, None, :] + A.F[free][None, :, :]
                ok = spend - A.cost[out][:, None] + A.cost[free][None, :] <= A.budget + _EPS
                if chs is not None:
                    ok &= self._cap_ok(A, chs, free[None, :], out[:, None])
                g, k = pick(A.value(lam2) - cur, ok)
                if g > best[0]:
                    best = (g, (free[k % len(free)],), (out[k // len(free)],))
        if len(free) >= 2 and room >= 2:  # add two at once
            for lo in range(0, len(free), step):
                first = free[lo : lo + step]
                lam2 = lam[None, None, :] + A.F[first][:, None, :] + A.F[free][None, :, :]
                ok = spend + A.cost[first][:, None] + A.cost[free][None, :] <= A.budget + _EPS
                ok &= first[:, None] < free[None, :]
                if chs is not None:
                    for c in range(len(A.caps)):
                        d1 = np.where(A.channel[first] == c, A.cost[first], 0.0)[:, None]
                        d2 = np.where(A.channel[free] == c, A.cost[free], 0.0)[None, :]
                        ok &= (d1 + d2 <= 0) | (chs[c] + d1 + d2 <= A.caps[c] + _EPS)
                g, k = pick(A.value(lam2) - cur, ok)
                if g > best[0]:
                    best = (g, (first[k // len(free)], free[k % len(free)]), ())
        return best

    def _local_search(self, A: _Arrays, x: np.ndarray) -> np.ndarray:
        x = x.copy()
        if len(A.ids) == 0:
            return x
        tol = _EPS * max(1.0, float(A.w.sum()))
        for _ in range(self.max_rounds):
            gain, adds, drops = self._best_move(A, x)
            if not gain > tol:
                return x
            x[list(drops)] = False
            x[list(adds)] = True
        return x

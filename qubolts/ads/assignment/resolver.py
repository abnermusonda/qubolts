"""The assignment qubolt."""

from __future__ import annotations

import heapq

import dimod
import numpy as np

from qubolts.core.contract import Resolver
from qubolts.core.qubo import default_penalty

from .model import AssignmentProblem, Decision, _Arrays

_EPS = 1e-9


class Assignment(Resolver[AssignmentProblem, Decision]):
    """Assign creatives to audiences, aware of fatigue across overlapping audiences.

    Encoding: one binary variable ``(creative_id, audience_id)`` per eligible
    pair; excluded pairs have no variable. Audience rotation bounds and
    creative usage caps become ``add_linear_inequality_constraint`` penalties
    (equalities when an audience's bounds coincide). Fatigue is the only
    quadratic objective term, between the same creative in two overlapping
    audiences.

    Without fatigue the problem is a bipartite b-matching that min-cost flow
    solves exactly (:meth:`flow_reference`); that is the fallback baseline and
    the bar a QUBO backend has to clear.

    Args:
        penalty_factor: multiplier on the automatic constraint penalty weight.
        polish: run local search on every repaired sample.
        max_rounds: local search iteration limit.
    """

    name = "ads.assignment"

    def __init__(self, penalty_factor: float = 1.0, polish: bool = True, max_rounds: int = 500):
        self.penalty_factor = penalty_factor
        self.polish = polish
        self.max_rounds = max_rounds

    # --- encoding ---------------------------------------------------------------

    def build_bqm(self, problem: AssignmentProblem) -> dimod.BinaryQuadraticModel:
        A = problem._arrays
        scale = float(A.R.max(initial=0.0)) or 1.0
        bqm = dimod.BinaryQuadraticModel(vartype="BINARY")
        pairs = list(problem.response)
        for c, a in pairs:
            bqm.add_linear((c, a), -problem.response[(c, a)] / scale)
        by_creative: dict[str, list[str]] = {}
        for c, a in pairs:
            by_creative.setdefault(c, []).append(a)
        for c, auds in by_creative.items():
            i = A.ci[c]
            for k, a in enumerate(auds):
                for b in auds[k + 1 :]:
                    w = A.K[i, A.ai[a], A.ai[b]]
                    if w:
                        bqm.add_quadratic((c, a), (c, b), w / scale)

        penalty = default_penalty(bqm, self.penalty_factor)
        by_audience: dict[str, list[str]] = {}
        for c, a in pairs:
            by_audience.setdefault(a, []).append(c)
        for au in problem.audiences:
            terms = [((c, au.id), 1) for c in by_audience.get(au.id, [])]
            if not terms:
                continue
            lo, hi = au.min_creatives, min(au.max_creatives, len(terms))
            if lo == 0 and hi >= len(terms):
                continue
            if lo == hi:
                bqm.add_linear_equality_constraint(terms, lagrange_multiplier=penalty, constant=-lo)
            else:
                bqm.add_linear_inequality_constraint(
                    terms, lagrange_multiplier=penalty, label=f"aud_{au.id}", lb=lo, ub=hi
                )
        for cr in problem.creatives:
            auds = by_creative.get(cr.id, [])
            if cr.max_uses is None or cr.max_uses >= len(auds):
                continue
            terms = [((cr.id, a), 1) for a in auds]
            if cr.max_uses == 0:
                for v, _ in terms:
                    bqm.add_linear(v, penalty)
                continue
            bqm.add_linear_inequality_constraint(
                terms, lagrange_multiplier=penalty, label=f"use_{cr.id}", lb=0, ub=cr.max_uses
            )
        return bqm

    def decode(self, problem: AssignmentProblem, sample: dict) -> Decision:
        return frozenset(
            v
            for v, x in sample.items()
            if x and isinstance(v, tuple) and len(v) == 2 and v in problem.response
        )

    # --- business logic ---------------------------------------------------------

    def objective(self, problem: AssignmentProblem, decision: Decision) -> float:
        A = problem._arrays
        x = self._to_x(A, decision)
        P = np.einsum("cab,cb->ca", A.K, x)
        return float((A.R * x).sum() - 0.5 * (P * x).sum())

    def is_feasible(self, problem: AssignmentProblem, decision: Decision) -> bool:
        if any(pair not in problem.response for pair in decision):
            return False
        A = problem._arrays
        x = self._to_x(A, decision)
        return bool(self._violation(A, x) == 0)

    def plan(self, problem: AssignmentProblem, decision: Decision) -> dict[str, list[str]]:
        """Creatives per audience, in input order."""
        out: dict[str, list[str]] = {a.id: [] for a in problem.audiences}
        for c, a in sorted(decision):
            out[a].append(c)
        return out

    # --- baselines --------------------------------------------------------------

    def baseline(self, problem: AssignmentProblem) -> Decision:
        """The flow reference: exact optimum ignoring fatigue (always feasible)."""
        return self.flow_reference(problem)

    def flow_reference(self, problem: AssignmentProblem) -> Decision:
        """Exact optimum of the fatigue-free problem by min-cost flow.

        Raises ``ValueError`` when no assignment meets every audience minimum
        under the creative usage caps.
        """
        A = problem._arrays
        x = _max_weight_bmatching(A, A.R)
        if self._violation(A, x):
            raise ValueError(
                "no feasible assignment: audience minimums cannot be met under the "
                "creative usage caps and exclusions"
            )
        return self._to_decision(A, x)

    def greedy(self, problem: AssignmentProblem) -> Decision:
        """Fatigue-aware greedy: fill each audience's minimum with the best available
        creative, then add any remaining positive-value pairs best first. Fast,
        but it can paint itself into a corner; the result may be infeasible."""
        A = problem._arrays
        x = self._fill_minimums(A, np.zeros_like(A.allowed))
        return self._to_decision(A, self._greedy_fill(A, x))

    # --- repair and local search -----------------------------------------------

    def repair(self, problem: AssignmentProblem, decision: Decision) -> Decision:
        """Drop pairs over caps, fill audience minimums, fall back to flow if stuck,
        top up positive pairs, then polish."""
        A = problem._arrays
        x = self._to_x(A, decision)
        x = self._drop_over(A, x)
        x = self._fill_minimums(A, x)
        if self._violation(A, x):
            # keep as much of the sample as possible: bonus for its pairs
            x = _max_weight_bmatching(A, A.R + x * (A.R.max(initial=0.0) + 1.0))
        x = self._greedy_fill(A, x)
        if self.polish and not self._violation(A, x):
            x = self._local_search(A, x)
        return self._to_decision(A, x)

    def local_search(self, problem: AssignmentProblem, decision: Decision) -> Decision:
        """Best-improvement search on the exact objective from a feasible decision.

        Moves: add a pair, drop a pair, replace a creative within an audience,
        relocate a creative to another audience, and exchange two creatives
        between two audiences (keeps every count and cap unchanged).
        """
        A = problem._arrays
        return self._to_decision(A, self._local_search(A, self._to_x(A, decision)))

    # --- vectorized internals (x is a creatives x audiences bool matrix) ---------

    @staticmethod
    def _to_x(A: _Arrays, decision) -> np.ndarray:
        x = np.zeros(A.allowed.shape, dtype=bool)
        for c, a in decision:
            x[A.ci[c], A.ai[a]] = True
        return x

    @staticmethod
    def _to_decision(A: _Arrays, x: np.ndarray) -> Decision:
        return frozenset((A.cids[i], A.aids[j]) for i, j in zip(*np.nonzero(x), strict=True))

    @staticmethod
    def _violation(A: _Arrays, x: np.ndarray) -> int:
        cnt, use = x.sum(axis=0), x.sum(axis=1)
        return int(
            np.maximum(A.lo - cnt, 0).sum()
            + np.maximum(cnt - A.hi, 0).sum()
            + np.maximum(use - A.cap, 0).sum()
            + (x & ~A.allowed).sum()
        )

    @staticmethod
    def _gain(A: _Arrays, x: np.ndarray) -> np.ndarray:
        """``g[c, a]``: value of pair (c, a) given the rest of x (add gain if off)."""
        return A.R - np.einsum("cab,cb->ca", A.K, x)

    def _drop_over(self, A: _Arrays, x: np.ndarray) -> np.ndarray:
        x = x & A.allowed
        while True:
            over_a = x.sum(axis=0) > A.hi
            over_c = x.sum(axis=1) > A.cap
            cand = x & (over_a[None, :] | over_c[:, None])
            if not cand.any():
                return x
            g = np.where(cand, self._gain(A, x), np.inf)
            i, j = np.unravel_index(np.argmin(g), g.shape)
            x[i, j] = False

    def _fill_minimums(self, A: _Arrays, x: np.ndarray) -> np.ndarray:
        x = x.copy()
        while True:
            need = x.sum(axis=0) < A.lo
            ok = A.allowed & ~x & need[None, :] & (x.sum(axis=1) < A.cap)[:, None]
            if not ok.any():
                return x
            g = np.where(ok, self._gain(A, x), -np.inf)
            i, j = np.unravel_index(np.argmax(g), g.shape)
            x[i, j] = True

    def _greedy_fill(self, A: _Arrays, x: np.ndarray) -> np.ndarray:
        x = x.copy()
        while True:
            ok = A.allowed & ~x & (x.sum(axis=0) < A.hi)[None, :] & (x.sum(axis=1) < A.cap)[:, None]
            g = np.where(ok, self._gain(A, x), -np.inf)
            if not (g > _EPS).any():
                return x
            i, j = np.unravel_index(np.argmax(g), g.shape)
            x[i, j] = True

    def _best_move(self, A: _Arrays, x: np.ndarray):
        """Best ``(gain, adds, drops)``; adds/drops are lists of (c, a) index pairs."""
        g = self._gain(A, x)
        cnt, use = x.sum(axis=0), x.sum(axis=1)
        free_c = use < A.cap
        best = (-np.inf, [], [])

        def take(gains, ok):
            m = np.where(ok, gains, -np.inf)
            k = int(np.argmax(m)) if m.size else 0
            return (float(m.flat[k]) if m.size else -np.inf), k

        # add one
        ok = A.allowed & ~x & (cnt < A.hi)[None, :] & free_c[:, None]
        v, k = take(g, ok)
        if v > best[0]:
            i, j = np.unravel_index(k, g.shape)
            best = (v, [(i, j)], [])
        # drop one
        ok = x & (cnt > A.lo)[None, :]
        v, k = take(-g, ok)
        if v > best[0]:
            i, j = np.unravel_index(k, g.shape)
            best = (v, [], [(i, j)])
        # replace c by c2 in audience a: [a, c, c2]
        out_ok = x.T[:, :, None]
        in_ok = (A.allowed & ~x & free_c[:, None]).T[:, None, :]
        gains = -g.T[:, :, None] + g.T[:, None, :]
        v, k = take(gains, out_ok & in_ok)
        if v > best[0]:
            a, c, c2 = np.unravel_index(k, gains.shape)
            best = (v, [(c2, a)], [(c, a)])
        # relocate creative c from a to b: [c, a, b]
        reloc = -g[:, :, None] + g[:, None, :] + A.K
        mov = x[:, :, None] & (A.allowed & ~x)[:, None, :]  # c in a, c could go to b
        ok = mov & (cnt > A.lo)[None, :, None] & (cnt < A.hi)[None, None, :]
        v, k = take(reloc, ok)
        if v > best[0]:
            c, a, b = np.unravel_index(k, reloc.shape)
            best = (v, [(c, b)], [(c, a)])
        # exchange: c moves a -> b while c2 moves b -> a (different creatives,
        # since c is not in b but c2 is); every count and cap is unchanged
        r = np.where(mov, reloc, -np.inf)  # [c, a, b]
        best_ab = r.max(axis=0)  # best mover a -> b
        arg_ab = r.argmax(axis=0)
        ex = best_ab + best_ab.T
        if ex.size:
            k = int(np.argmax(ex))
            v = float(ex.flat[k])
            if v > best[0]:
                a, b = np.unravel_index(k, ex.shape)
                c, c2 = arg_ab[a, b], arg_ab[b, a]
                best = (v, [(c, b), (c2, a)], [(c, a), (c2, b)])
        return best

    def _local_search(self, A: _Arrays, x: np.ndarray) -> np.ndarray:
        x = x.copy()
        if x.size == 0:
            return x
        tol = _EPS * max(1.0, float(A.R.max()))
        for _ in range(self.max_rounds):
            gain, adds, drops = self._best_move(A, x)
            if not gain > tol:
                return x
            for i, j in drops:
                x[i, j] = False
            for i, j in adds:
                x[i, j] = True
        return x


def _max_weight_bmatching(A: _Arrays, W: np.ndarray) -> np.ndarray:
    """Max-weight assignment meeting audience minimums when possible.

    Min-cost flow: source -> creative (capacity = usage cap) -> audience (1 per
    eligible pair, cost -W) -> sink. Each audience has two sink edges: its
    first ``min`` slots carry a bonus larger than any total weight, so the flow
    fills minimums first, and the remaining ``max - min`` slots carry none.
    Successive shortest paths with Johnson potentials, augmenting while a path
    still adds value. Exact for the linear (fatigue-free) objective.
    """
    C, Na = A.allowed.shape
    big = 1.0 + float(np.abs(W[A.allowed]).sum())
    src, snk = C + Na, C + Na + 1
    n = C + Na + 2
    graph: list[list[int]] = [[] for _ in range(n)]
    to, cap, cost = [], [], []

    def edge(u: int, v: int, c: int, w: float) -> int:
        graph[u].append(len(to))
        to.append(v)
        cap.append(c)
        cost.append(w)
        graph[v].append(len(to))
        to.append(u)
        cap.append(0)
        cost.append(-w)
        return len(to) - 2

    for i in range(C):
        if A.cap[i] > 0:
            edge(src, i, int(A.cap[i]), 0.0)
    pair_edge = {}
    for i, j in zip(*np.nonzero(A.allowed), strict=True):
        pair_edge[(i, j)] = edge(i, C + j, 1, -float(W[i, j]))
    for j in range(Na):
        if A.lo[j] > 0:
            edge(C + j, snk, int(A.lo[j]), -big)
        if A.hi[j] > A.lo[j]:
            edge(C + j, snk, int(A.hi[j] - A.lo[j]), 0.0)

    # initial potentials: shortest distances in the DAG src -> creatives -> audiences -> sink
    pot = np.zeros(n)
    for j in range(Na):
        ws = [cost[pair_edge[(i, j)]] for i in range(C) if (i, j) in pair_edge and A.cap[i] > 0]
        pot[C + j] = min(ws) if ws else 0.0
    sink_in = [pot[C + j] + cost[e] for j in range(Na) for e in graph[C + j] if to[e] == snk]
    pot[snk] = min(sink_in) if sink_in else 0.0

    while True:
        dist = np.full(n, np.inf)
        prev = np.full(n, -1, dtype=np.intp)
        dist[src] = 0.0
        heap = [(0.0, src)]
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist[u]:
                continue
            for e in graph[u]:
                if cap[e] <= 0:
                    continue
                v = to[e]
                nd = d + cost[e] + pot[u] - pot[v]
                if nd < dist[v] - 1e-12:
                    dist[v] = nd
                    prev[v] = e
                    heapq.heappush(heap, (nd, v))
        if not np.isfinite(dist[snk]):
            break
        path_cost = dist[snk] + pot[snk] - pot[src]
        if path_cost >= -_EPS:  # no more value to add
            break
        finite = np.isfinite(dist)
        pot[finite] += dist[finite]
        v = snk
        while v != src:
            e = prev[v]
            cap[e] -= 1
            cap[e ^ 1] += 1
            v = to[e ^ 1]

    x = np.zeros((C, Na), dtype=bool)
    for (i, j), e in pair_edge.items():
        x[i, j] = cap[e] == 0
    return x

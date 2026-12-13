"""The allocation qubolt."""

from __future__ import annotations

import math

import dimod
import numpy as np

from qubolts.core.contract import Resolver
from qubolts.core.qubo import add_budget_constraint, default_penalty

from .model import AllocationProblem, Decision, _Arrays

_EPS = 1e-9
#: cap on elements per pair-move tensor chunk (keeps memory ~ tens of MB)
_PAIR_CHUNK_ELEMS = 2_000_000


class Allocation(Resolver[AllocationProblem, Decision]):
    """Split a budget across line items, aware of diminishing returns and cannibalization.

    Encoding: one binary variable ``(item_id, k)`` per ladder level; "unfunded"
    has no variable, so the per-item constraint is *at most one* level, a
    pairwise penalty with no slack bits. Budget and channel caps use
    :func:`~qubolts.core.add_budget_constraint`.

    Args:
        penalty_factor: multiplier on the automatic budget / cap penalty weight.
        one_hot_strength: penalty on picking two levels of one item, in units of
            the largest response. Must exceed 1 to make double picks unprofitable.
        budget_method / budget_resolution: see ``add_budget_constraint``.
        polish: run local search on every repaired sample.
        max_rounds: local search iteration limit.
    """

    name = "ads.allocation"

    def __init__(
        self,
        penalty_factor: float = 0.5,
        one_hot_strength: float = 1.5,
        budget_method: str = "unbalanced",
        budget_resolution: float = 1 / 200,
        polish: bool = True,
        max_rounds: int = 200,
    ):
        if one_hot_strength <= 1.0:
            raise ValueError("one_hot_strength must exceed 1 to forbid double picks")
        self.penalty_factor = penalty_factor
        self.one_hot_strength = one_hot_strength
        self.budget_method = budget_method
        self.budget_resolution = budget_resolution
        self.polish = polish
        self.max_rounds = max_rounds

    # --- encoding ---------------------------------------------------------------

    def build_bqm(self, problem: AllocationProblem) -> dimod.BinaryQuadraticModel:
        items = problem.line_items
        scale = max((r for li in items for r in li.responses), default=1.0) or 1.0
        bqm = dimod.BinaryQuadraticModel(vartype="BINARY")
        for li in items:
            for k, r in enumerate(li.responses):
                bqm.add_linear((li.id, k), -r / scale)  # minimize negative response
        for (a, b), share in problem.overlap.items():
            la, lb = problem.item(a), problem.item(b)
            for k, ra in enumerate(la.responses):
                for m, rb in enumerate(lb.responses):
                    w = share * min(ra, rb) / scale
                    if w:
                        bqm.add_quadratic((a, k), (b, m), w)

        penalty = default_penalty(bqm, self.penalty_factor)
        # at most one level per item. A second level can lower the objective
        # energy by at most 1 (responses are scaled to <= 1), so a pair weight
        # above 1 makes every double pick a net loss.
        for li in items:
            for k in range(li.levels):
                for m in range(k + 1, li.levels):
                    bqm.add_quadratic((li.id, k), (li.id, m), self.one_hot_strength)

        costs = {(li.id, k): s for li in items for k, s in enumerate(li.spends)}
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
            ch_costs = {v: c for v, c in costs.items() if problem.item(v[0]).channel == ch}
            if not ch_costs:
                continue
            if cap <= 0:  # nothing in this channel may be funded
                for v in ch_costs:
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
        return bqm

    def decode(self, problem: AllocationProblem, sample: dict) -> Decision:
        """Selected ``(item, level)`` variables to a decision; ignores slack variables.

        If a sample turns on several levels of one item, the one with the
        highest response is kept (the cheapest possible repair).
        """
        out: Decision = {}
        for v, x in sample.items():
            if not x or not isinstance(v, tuple) or len(v) != 2:
                continue
            iid, k = v
            li = problem._by_id.get(iid)
            if li is None or not isinstance(k, int) or not 0 <= k < li.levels:
                continue
            if iid not in out or li.responses[k] > li.responses[out[iid]]:
                out[iid] = k
        return out

    # --- business logic ---------------------------------------------------------

    def objective(self, problem: AllocationProblem, decision: Decision) -> float:
        resp = {iid: problem.item(iid).responses[k] for iid, k in decision.items()}
        total = sum(resp.values())
        for (a, b), share in problem.overlap.items():
            if a in resp and b in resp:
                total -= share * min(resp[a], resp[b])
        return total

    def spend(self, problem: AllocationProblem, decision: Decision) -> float:
        return sum(problem.item(iid).spends[k] for iid, k in decision.items())

    def spend_plan(self, problem: AllocationProblem, decision: Decision) -> dict[str, float]:
        """Spend per line item (0 for unfunded), in input order."""
        return {
            li.id: (li.spends[decision[li.id]] if li.id in decision else 0.0)
            for li in problem.line_items
        }

    def is_feasible(self, problem: AllocationProblem, decision: Decision) -> bool:
        by_channel: dict[str, float] = {}
        total = 0.0
        for iid, k in decision.items():
            li = problem._by_id.get(iid)
            if li is None or isinstance(k, bool) or not isinstance(k, int):
                return False
            if not 0 <= k < li.levels:
                return False
            total += li.spends[k]
            if li.channel is not None:
                by_channel[li.channel] = by_channel.get(li.channel, 0.0) + li.spends[k]
        if total > problem.budget + _EPS:
            return False
        return all(
            by_channel.get(ch, 0.0) <= cap + _EPS for ch, cap in problem.channel_caps.items()
        )

    # --- baselines --------------------------------------------------------------

    def baseline(self, problem: AllocationProblem) -> Decision:
        """Cannibalization-aware greedy: repeatedly make the upgrade with the best
        marginal response per extra dollar. Upgrades may jump several ladder
        levels, so S-shaped curves past their threshold are reachable."""
        A = problem._arrays
        return self._to_decision(A, self._greedy_fill(A, np.zeros(len(A.ids), dtype=np.intp)))

    def dp_reference(self, problem: AllocationProblem, steps: int = 1000) -> Decision:
        """Exact optimum ignoring cannibalization and channel caps, made feasible.

        Allocation without cannibalization is a multiple-choice knapsack, which
        dynamic programming solves exactly (spends rounded *up* to
        ``budget / steps`` units, so the result always fits the budget). This is
        what a careful team without a QUBO solver would ship: the plan is then
        stepped down to respect channel caps and topped up greedily.
        """
        A = problem._arrays
        n, m = A.R.shape
        unit = problem.budget / steps
        U = steps
        units = np.full((n, m), U + 1, dtype=np.intp)
        finite = np.isfinite(A.S)
        units[finite] = np.ceil(A.S[finite] / unit - 1e-9).astype(np.intp)
        units[:, 0] = 0

        dp = np.zeros(U + 1)  # dp[b]: best response with spend <= b units
        choice = np.zeros((n, U + 1), dtype=np.intp)
        for i in range(n):
            new = dp.copy()
            pick = np.zeros(U + 1, dtype=np.intp)
            for c in range(1, m):
                u = units[i, c]
                if u > U:
                    continue
                cand = np.full(U + 1, -np.inf)
                cand[u:] = dp[: U + 1 - u] + A.R[i, c]
                better = cand > new
                new[better] = cand[better]
                pick[better] = c
            dp, choice[i] = new, pick
        cols = np.zeros(n, dtype=np.intp)
        b = U
        for i in range(n - 1, -1, -1):
            c = choice[i, b]
            cols[i] = c
            b -= units[i, c] if c else 0
        cols = self._step_down(A, cols)
        return self._to_decision(A, self._greedy_fill(A, cols))

    # --- repair and local search -----------------------------------------------

    def repair(self, problem: AllocationProblem, decision: Decision) -> Decision:
        """Step down the least efficient levels until feasible, then top up greedily."""
        A = problem._arrays
        cols = self._to_cols(A, decision)
        cols = self._greedy_fill(A, self._step_down(A, cols))
        if self.polish:
            cols = self._local_search(A, cols)
        return self._to_decision(A, cols)

    def local_search(self, problem: AllocationProblem, decision: Decision) -> Decision:
        """Best-improvement search from a feasible decision.

        Moves: change one item to any level (including unfunded); change two
        items at once (e.g. free budget on one to fund another). It cannot make
        the objective worse.
        """
        A = problem._arrays
        return self._to_decision(A, self._local_search(A, self._to_cols(A, decision)))

    # --- vectorized internals (cols[i] = 0 unfunded, k + 1 for ladder level k) ---

    @staticmethod
    def _to_cols(A: _Arrays, decision: Decision) -> np.ndarray:
        cols = np.zeros(len(A.ids), dtype=np.intp)
        for iid, k in decision.items():
            cols[A.index[iid]] = k + 1
        return cols

    @staticmethod
    def _to_decision(A: _Arrays, cols: np.ndarray) -> Decision:
        return {A.ids[i]: int(c) - 1 for i, c in enumerate(cols) if c}

    @staticmethod
    def _single_moves(A: _Arrays, cols: np.ndarray):
        """Objective change ``d1[i, c]`` and spend change ``ds[i, c]`` of moving item i to col c."""
        idx = np.arange(len(cols))
        r = A.R[idx, cols]
        s = A.S[idx, cols]
        cur_pair = np.minimum(r[:, None], r[None, :])  # n x n
        new_pair = np.minimum(A.R[:, :, None], r[None, None, :])  # n x m x n
        cann = np.einsum("ij,icj->ic", A.share, new_pair - cur_pair[:, None, :])
        d1 = (A.R - r[:, None]) - cann
        ds = A.S - s[:, None]
        return r, s, d1, ds

    @staticmethod
    def _channel_spend(A: _Arrays, s: np.ndarray) -> np.ndarray:
        out = np.zeros(len(A.caps))
        mask = A.channel >= 0
        np.add.at(out, A.channel[mask], s[mask])
        return out

    def _single_feasible(self, A: _Arrays, s: np.ndarray, ds: np.ndarray) -> np.ndarray:
        ok = s.sum() + ds <= A.budget + _EPS
        if len(A.caps):
            chs = self._channel_spend(A, s)
            has = A.channel >= 0
            ch = np.where(has, A.channel, 0)
            ok &= ~has[:, None] | (chs[ch][:, None] + ds <= A.caps[ch][:, None] + _EPS)
        return ok

    def _violations(self, A: _Arrays, cols: np.ndarray) -> np.ndarray | None:
        """Mask of items whose step-down would help, or None if feasible."""
        s = A.S[np.arange(len(cols)), cols]
        culprits = np.zeros(len(cols), dtype=bool)
        if s.sum() > A.budget + _EPS:
            culprits |= cols > 0
        if len(A.caps):
            over = self._channel_spend(A, s) > A.caps + _EPS
            has = A.channel >= 0
            culprits |= has & over[np.where(has, A.channel, 0)] & (cols > 0)
        return culprits if culprits.any() else None

    def _step_down(self, A: _Arrays, cols: np.ndarray) -> np.ndarray:
        """Lower levels, least response lost per dollar saved first, until feasible."""
        cols = cols.copy()
        m = A.R.shape[1]
        while (culprits := self._violations(A, cols)) is not None:
            _, _, d1, ds = self._single_moves(A, cols)
            lower = np.arange(m)[None, :] < cols[:, None]
            valid = lower & culprits[:, None]
            saved = np.where(valid, -ds, 1.0)
            loss_per_dollar = np.where(valid, -d1 / np.maximum(saved, _EPS), np.inf)
            i, c = np.unravel_index(np.argmin(loss_per_dollar), loss_per_dollar.shape)
            cols[i] = c
        return cols

    def _greedy_fill(self, A: _Arrays, cols: np.ndarray) -> np.ndarray:
        """Upgrade with the best positive gain per extra dollar while anything fits."""
        cols = cols.copy()
        while True:
            _, s, d1, ds = self._single_moves(A, cols)
            ok = (ds > _EPS) & (d1 > _EPS) & self._single_feasible(A, s, ds)
            if not ok.any():
                return cols
            ratio = np.where(ok, d1 / np.where(ok, ds, 1.0), -np.inf)
            i, c = np.unravel_index(np.argmax(ratio), ratio.shape)
            cols[i] = c

    def _local_search(self, A: _Arrays, cols: np.ndarray) -> np.ndarray:
        cols = cols.copy()
        n, m = A.R.shape
        if n == 0:
            return cols
        tol = _EPS * max(1.0, float(A.R.max()))
        has = A.channel >= 0
        ch = np.where(has, A.channel, 0)
        for _ in range(self.max_rounds):
            r, s, d1, ds = self._single_moves(A, cols)
            ok1 = self._single_feasible(A, s, ds)
            g1 = np.where(ok1, d1, -np.inf)
            i1, c1 = np.unravel_index(np.argmax(g1), g1.shape)
            best_gain, best_move = g1[i1, c1], ((i1, c1),)

            total = s.sum()
            chs = self._channel_spend(A, s) if len(A.caps) else None
            step = max(1, _PAIR_CHUNK_ELEMS // (m * n * m))
            for lo in range(0, n, step):
                hi = min(n, lo + step)
                Ri = A.R[lo:hi, :, None, None]  # chunk x m x 1 x 1
                Rj = A.R[None, None, :, :]  # 1 x 1 x n x m
                ri = r[lo:hi, None, None, None]
                rj = r[None, None, :, None]
                corr = (
                    np.minimum(Ri, Rj)
                    - np.minimum(Ri, rj)
                    - np.minimum(ri, Rj)
                    + np.minimum(ri, rj)
                )
                gain = (
                    d1[lo:hi, :, None, None]
                    + d1[None, None, :, :]
                    - A.share[lo:hi, None, :, None] * corr
                )
                dsi = ds[lo:hi, :, None, None]
                dsj = ds[None, None, :, :]
                ok = total + dsi + dsj <= A.budget + _EPS
                if chs is not None:
                    same = (has[lo:hi, None] & has[None, :]) & (ch[lo:hi, None] == ch[None, :])
                    same = same[:, None, :, None]
                    ok_i = ~has[lo:hi, None, None, None] | (
                        chs[ch[lo:hi]][:, None, None, None] + dsi + np.where(same, dsj, 0.0)
                        <= A.caps[ch[lo:hi]][:, None, None, None] + _EPS
                    )
                    ok_j = ~has[None, None, :, None] | (
                        chs[ch][None, None, :, None] + dsj + np.where(same, dsi, 0.0)
                        <= A.caps[ch][None, None, :, None] + _EPS
                    )
                    ok &= ok_i & ok_j
                diag = np.arange(lo, hi)[:, None] == np.arange(n)[None, :]
                ok &= ~diag[:, None, :, None]
                gain = np.where(ok, gain, -np.inf)
                flat = int(np.argmax(gain))
                if gain.flat[flat] > best_gain:
                    a, ca, b, cb = np.unravel_index(flat, gain.shape)
                    best_gain, best_move = gain.flat[flat], ((lo + a, ca), (b, cb))

            if not best_gain > tol:
                return cols
            for i, c in best_move:
                cols[i] = c
        return cols


def ladder_from_curve(max_spend: float, levels: int, response) -> tuple[tuple, tuple]:
    """Evenly spaced spend ladder ``max_spend * k / levels`` and its responses.

    ``response`` is any callable spend -> response, e.g. a fitted Hill curve
    from an MMM: ``lambda s: rmax * s**a / (s**a + half**a)``.
    """
    if levels < 1 or not math.isfinite(max_spend) or max_spend <= 0:
        raise ValueError("need levels >= 1 and a positive, finite max_spend")
    spends = tuple(max_spend * k / levels for k in range(1, levels + 1))
    return spends, tuple(float(response(s)) for s in spends)

"""The uncertainty qubolt: MMM model selection with bootstrap uncertainty."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import dimod
import numpy as np

from qubolts.core.contract import Resolver
from qubolts.core.qubo import default_penalty, is_slack

from .model import Decision, SelectionProblem, _Arrays

_RIDGE = 1e-10  # keeps near-duplicate columns (transforms of one channel) solvable
_SINGULAR = 1e-10  # a column this close to the span of the model adds nothing


@dataclass(frozen=True)
class Fit:
    """OLS fit of one model, in the units of the raw columns."""

    intercept: float
    coefficients: dict[str, float]
    rss: float
    r2: float
    criterion: float  # BIC or AIC (lower is better); objective() is its negative
    n_obs: int


class Uncertainty(Resolver[SelectionProblem, Decision]):
    """Choose the regressors of a marketing-mix model, then quantify uncertainty.

    Encoding: ``-BIC`` is not quadratic in the inclusion bits (``log RSS`` of a
    least squares fit), so the QUBO is its second-order *inclusion-exclusion*
    expansion around an operating point ``S0``, the stepwise + local search
    model. With ``t_i`` the bit "toggle candidate ``i`` relative to ``S0``"::

        f(S) ~ f(S0) + sum_i D_i t_i + sum_{i<j} D_ij t_i t_j
        D_i  = f(S0 ^ {i}) - f(S0)
        D_ij = f(S0 ^ {i, j}) - f(S0) - D_i - D_j

    It is exact for every model within two toggles of ``S0``. ``D_ij`` is where
    collinearity lives: two transforms that explain the same variance get a
    positive penalty for entering together, and a suppressor pair (useless alone,
    useful together) gets a reward greedy selection cannot see. At most one
    candidate per group is a pair penalty and the size cap a slack inequality.
    The nonnegative-media rule depends on the fit, so it is not encoded;
    ``repair`` enforces it, then local search polishes on the exact objective.

    Uncertainty: ``coefficient_intervals`` (moving-block bootstrap of a fixed
    model) and ``selection_frequency`` (how often each candidate is chosen when
    the selection is rerun on resamples): the classical Monte Carlo path that
    quantum amplitude estimation would one day speed up.

    Args:
        penalty_factor: multiplier on the automatic constraint penalty weight.
        trust: objective units charged per toggle away from the operating point
            (a Hamming trust region). The expansion is only exact near it, so a
            sampler that finds its far-away minimum can be misled; on the
            synthetic benchmark a trust of 2 removed SA's worst cases but also
            half its gains, so the default is off.
        polish: run local search on every repaired sample.
        max_rounds: local search iteration limit.
    """

    name = "mktg.uncertainty"

    def __init__(
        self,
        penalty_factor: float = 1.5,
        trust: float = 0.0,
        polish: bool = True,
        max_rounds: int = 200,
    ):
        self.penalty_factor = penalty_factor
        self.trust = trust
        self.polish = polish
        self.max_rounds = max_rounds

    # --- encoding ---------------------------------------------------------------

    def surrogate(self, problem: SelectionProblem) -> tuple[float, np.ndarray, np.ndarray]:
        """Quadratic model ``offset + h.x + x.J.x`` (J strictly upper) of the
        objective over all candidates (required ones have zero terms).

        Exposed for inspection and testing; ``build_bqm`` minimizes its negative.
        """
        A = problem._arrays
        m = len(A.ids)
        x0 = self._operating_point(problem)
        S0 = np.flatnonzero(x0)
        f0 = self._f(A, len(S0), self._fit(A, S0)[1])
        free = np.flatnonzero(~A.required)
        # f(S0 ^ {i}) for every i
        f1 = np.full(m, f0)
        f1[free] = self._toggle_all(A, S0, free)
        # f(S0 ^ {i, j}): toggle i, then every j at once
        F2 = np.zeros((m, m))
        for i in free:
            Si = np.flatnonzero(self._flip(x0, i))
            others = free[free != i]
            F2[i, others] = self._toggle_all(A, Si, others)
        D1 = np.where(A.required, 0.0, f1 - f0)
        D2 = F2 - f0 - D1[:, None] - D1[None, :]
        D2 = 0.5 * (D2 + D2.T)  # equal up to rounding
        same = (A.group[:, None] == A.group[None, :]) & (A.group[:, None] >= 0)
        D2[same | A.required[:, None] | A.required[None, :]] = 0.0
        np.fill_diagonal(D2, 0.0)
        # t_i = s_i + e_i x_i with e_i = 1 - 2 s_i (t = x when out of S0, 1 - x when in)
        s = x0.astype(float)
        e = np.where(A.required, 0.0, 1.0 - 2.0 * s)
        a = np.where(A.required, 0.0, s)
        U = np.triu(D2, k=1)
        offset = float(f0 + D1 @ a + a @ U @ a)
        h = D1 * e + e * (D2 @ a)
        J = U * np.outer(e, e)
        return offset, h, J

    def _operating_point(self, problem: SelectionProblem) -> np.ndarray:
        cache = problem.__dict__.setdefault("_qubolts_cache", {})
        if "op" not in cache:
            A = problem._arrays
            cache["op"] = self._local_search(A, self._stepwise(A))
        return cache["op"].copy()

    def build_bqm(self, problem: SelectionProblem) -> dimod.BinaryQuadraticModel:
        A = problem._arrays
        _, h, J = self.surrogate(problem)
        if self.trust:
            # trust region: each toggle away from the operating point costs
            # `trust` objective units (sum_i t_i is linear in x)
            x0 = self._operating_point(problem)
            h = h - self.trust * np.where(A.required, 0.0, 1.0 - 2.0 * x0)
        free = np.flatnonzero(~A.required)
        scale = float(np.max(np.abs(h[free]), initial=0.0)) or 1.0
        bqm = dimod.BinaryQuadraticModel(vartype="BINARY")
        for i in free:
            bqm.add_linear(A.ids[i], -h[i] / scale)
        rows, cols = np.nonzero(J)
        for i, j in zip(rows, cols, strict=True):
            bqm.add_quadratic(A.ids[i], A.ids[j], -J[i, j] / scale)

        penalty = max(1.0, default_penalty(bqm, self.penalty_factor))
        for g in range(A.n_groups):
            members = [i for i in free if A.group[i] == g]
            if np.any(A.required & (A.group == g)):
                for i in members:  # the group is taken by a required candidate
                    bqm.add_linear(A.ids[i], penalty)
                continue
            for k, i in enumerate(members):
                for j in members[k + 1 :]:
                    bqm.add_quadratic(A.ids[i], A.ids[j], penalty)
        if A.max_size is not None:
            room = A.max_size - int(A.required.sum())
            if room == 0:
                for i in free:
                    bqm.add_linear(A.ids[i], penalty)
            elif room < len(free):
                bqm.add_linear_inequality_constraint(
                    [(A.ids[i], 1) for i in free],
                    lagrange_multiplier=penalty,
                    label="max_features",
                    lb=0,
                    ub=room,
                )
        return bqm

    def decode(self, problem: SelectionProblem, sample: dict) -> Decision:
        known = problem._by_id
        chosen = {v for v, x in sample.items() if x and not is_slack(v) and v in known}
        return frozenset(chosen | problem.required)

    # --- business logic ---------------------------------------------------------

    def objective(self, problem: SelectionProblem, decision: Decision) -> float:
        A = problem._arrays
        S = np.flatnonzero(self._to_x(A, decision))
        return self._f(A, len(S), self._fit(A, S)[1])

    def is_feasible(self, problem: SelectionProblem, decision: Decision) -> bool:
        if any(c not in problem._by_id for c in decision):
            return False
        A = problem._arrays
        return self._feasible(A, self._to_x(A, decision))

    def fit(self, problem: SelectionProblem, decision: Decision) -> Fit:
        """Coefficients in raw units, intercept, R^2 and criterion of a model."""
        A = problem._arrays
        S = np.flatnonzero(self._to_x(A, decision))
        b, rss, _ = self._fit(A, S)
        raw = b / A.x_norm[S]
        return Fit(
            intercept=float(A.y_mean - raw @ A.x_mean[S]),
            coefficients={A.ids[i]: float(v) for i, v in zip(S, raw, strict=True)},
            rss=float(rss),
            r2=float(1.0 - rss / A.yy),
            criterion=-self._f(A, len(S), rss),
            n_obs=A.n,
        )

    # --- uncertainty ------------------------------------------------------------

    def coefficient_intervals(
        self,
        problem: SelectionProblem,
        decision: Decision,
        *,
        n_boot: int = 500,
        block: int = 4,
        level: float = 0.9,
        seed: int = 0,
    ) -> dict[str, tuple[float, float, float]]:
        """``id -> (low, estimate, high)`` percentile intervals of each raw
        coefficient under a moving-block bootstrap of the observations (blocks
        keep the autocorrelation of weekly data). The model is held fixed, so
        this is coefficient uncertainty *given* the selection; see
        ``selection_frequency`` for uncertainty in the selection itself."""
        if not 0 < level < 1:
            raise ValueError(f"level must be in (0, 1), got {level}")
        A = problem._arrays
        S = np.flatnonzero(self._to_x(A, decision))
        est = self.fit(problem, decision).coefficients
        X = np.column_stack([np.ones(A.n), A.Z[:, S] * A.x_norm[S] + A.x_mean[S]])
        y = A.yc + A.y_mean
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(n_boot):
            rows = _block_rows(rng, A.n, block)
            beta, *_ = np.linalg.lstsq(X[rows], y[rows], rcond=None)
            draws.append(beta[1:])
        D = np.array(draws).reshape(n_boot, len(S))
        lo, hi = np.quantile(D, [(1 - level) / 2, (1 + level) / 2], axis=0)
        return {A.ids[i]: (float(lo[k]), est[A.ids[i]], float(hi[k])) for k, i in enumerate(S)}

    def selection_frequency(
        self,
        problem: SelectionProblem,
        *,
        n_boot: int = 50,
        block: int = 4,
        seed: int = 0,
        select: Callable[[SelectionProblem], Decision] | None = None,
    ) -> dict[str, float]:
        """Share of moving-block bootstrap resamples in which each candidate is
        selected. ``select`` defaults to stepwise + local search; pass e.g.
        ``lambda q: solve(Uncertainty(), q, backend="sa").decision`` to measure
        the QUBO pipeline's stability instead. A channel picked in 95% of
        resamples is a finding; one picked in 40% is a coin flip the point
        estimate hides. Resamples on which a column is constant are skipped."""
        select = select or (lambda q: self.local_search(q, self.baseline(q)))
        A = problem._arrays
        rng = np.random.default_rng(seed)
        counts = dict.fromkeys(A.ids, 0)
        used = 0
        for _ in range(n_boot):
            try:
                q = problem.resample(_block_rows(rng, A.n, block))
            except ValueError:
                continue
            for cid in select(q):
                counts[cid] += 1
            used += 1
        if not used:
            raise ValueError("every resample had a constant column; use longer blocks")
        return {cid: c / used for cid, c in counts.items()}

    # --- baseline, repair and local search ---------------------------------------

    def baseline(self, problem: SelectionProblem) -> Decision:
        """Forward stepwise: from the required columns, add the candidate that
        most improves the criterion (keeping every rule) until none does."""
        A = problem._arrays
        return self._to_decision(A, self._stepwise(A))

    def repair(self, problem: SelectionProblem, decision: Decision) -> Decision:
        """Add required columns, then drop the column whose removal costs least
        among those breaking a rule (crowded group, size cap, negative media
        coefficient) until none is broken; then polish."""
        A = problem._arrays
        x = self._to_x(A, decision) | A.required
        while not self._feasible(A, x):
            S = np.flatnonzero(x)
            b, _, _ = self._fit(A, S)
            culprits = np.zeros(len(A.ids), dtype=bool)
            counts = np.bincount(A.group[S][A.group[S] >= 0], minlength=A.n_groups)
            crowded = A.group >= 0
            crowded[crowded] = counts[A.group[crowded]] > 1
            culprits |= x & crowded
            if A.max_size is not None and len(S) > A.max_size:
                culprits |= x
            neg = np.zeros(len(A.ids), dtype=bool)
            neg[S] = b < -self._tol(A)
            culprits |= neg & A.signed
            culprits &= ~A.required
            cand = np.flatnonzero(culprits)
            vals = [self._f(A, len(S) - 1, self._fit(A, S[S != i])[1]) for i in cand]
            x[cand[int(np.argmax(vals))]] = False
        if self.polish:
            x = self._local_search(A, x)
        return self._to_decision(A, x)

    def local_search(self, problem: SelectionProblem, decision: Decision) -> Decision:
        """Best-improvement search on the exact objective from a feasible model.

        Moves: add one, drop one, swap one for one (which includes trading a
        channel's transform for another), each kept only if every rule holds.
        """
        A = problem._arrays
        return self._to_decision(A, self._local_search(A, self._to_x(A, decision)))

    # --- internals --------------------------------------------------------------

    @staticmethod
    def _to_x(A: _Arrays, decision) -> np.ndarray:
        x = np.zeros(len(A.ids), dtype=bool)
        for c in decision:
            if c in A.index:
                x[A.index[c]] = True
        return x

    @staticmethod
    def _to_decision(A: _Arrays, x: np.ndarray) -> Decision:
        return frozenset(A.ids[i] for i in np.flatnonzero(x))

    @staticmethod
    def _flip(x: np.ndarray, i: int) -> np.ndarray:
        y = x.copy()
        y[i] = not y[i]
        return y

    @staticmethod
    def _tol(A: _Arrays) -> float:
        return 1e-9 * max(1.0, float(np.sqrt(A.yy)))

    @staticmethod
    def _f(A: _Arrays, size: int, rss) -> np.ndarray | float:
        """Negative criterion; ``size`` columns plus the intercept."""
        rss = np.maximum(rss, 1e-12 * A.yy)
        return -(A.n * np.log(rss / A.n) + A.penalty * (np.asarray(size) + 1))

    @staticmethod
    def _fit(A: _Arrays, S: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        """Standardized coefficients, RSS and ``inv(G_SS)`` of the model ``S``."""
        if len(S) == 0:
            return np.zeros(0), A.yy, np.zeros((0, 0))
        M = np.linalg.inv(A.G[np.ix_(S, S)] + _RIDGE * np.eye(len(S)))
        b = M @ A.c[S]
        return b, float(A.yy - A.c[S] @ b), M

    @staticmethod
    def _adds(A, S, b, rss, M, J):
        """Add each of ``J`` to ``S`` (one at a time): new RSS and the
        coefficients after the add (rows: S then the new column)."""
        U = A.G[np.ix_(S, J)]  # k x |J|
        MU = M @ U
        d = 1.0 - np.sum(U * MU, axis=0)
        num = A.c[J] - U.T @ b
        ok = d > _SINGULAR
        bj = np.where(ok, num / np.where(ok, d, 1.0), 0.0)
        rss_new = np.where(ok, rss - num * bj, rss)
        B = b[:, None] - MU * bj[None, :]
        return rss_new, B, bj

    @staticmethod
    def _drops(A, b, rss, M):
        """Drop each column of the model: new RSS and remaining coefficients
        (column p of B is the model without its p-th column; row p is junk)."""
        diag = np.diag(M)
        rss_new = rss + b**2 / diag
        B = b[:, None] - M * (b / diag)[None, :]
        return rss_new, B

    def _toggle_all(self, A: _Arrays, S: np.ndarray, J: np.ndarray) -> np.ndarray:
        """Unconstrained objective of ``S ^ {j}`` for each ``j`` in ``J``."""
        b, rss, M = self._fit(A, S)
        out = np.empty(len(J))
        inside = np.isin(J, S)
        if (~inside).any():
            rss_add, _, _ = self._adds(A, S, b, rss, M, J[~inside])
            out[~inside] = self._f(A, len(S) + 1, rss_add)
        if inside.any():
            rss_drop, _ = self._drops(A, b, rss, M)
            pos = np.searchsorted(S, J[inside])
            out[inside] = self._f(A, len(S) - 1, rss_drop[pos])
        return out

    def _feasible(self, A: _Arrays, x: np.ndarray) -> bool:
        if not np.all(x[A.required]):
            return False
        S = np.flatnonzero(x)
        if A.max_size is not None and len(S) > A.max_size:
            return False
        g = A.group[S]
        if len(np.unique(g[g >= 0])) != int(np.sum(g >= 0)):
            return False
        if not A.signed[S].any():
            return True
        b, _, _ = self._fit(A, S)
        return bool(np.all(b[A.signed[S]] >= -self._tol(A)))

    def _addable(self, A: _Arrays, x: np.ndarray, size: int) -> np.ndarray:
        """Candidates whose group is free and that fit the size cap."""
        if A.max_size is not None and size + 1 > A.max_size:
            return np.zeros(0, dtype=int)
        taken = np.zeros(A.n_groups + 1, dtype=bool)
        taken[A.group[x]] = True  # index -1 (no group) lands on the spare slot
        ok = ~x & ((A.group < 0) | ~taken[A.group])
        return np.flatnonzero(ok)

    def _best_adds(self, A, x, S, b, rss, M):
        """``(objective, j)`` of the best rule-keeping add, or ``(-inf, -1)``."""
        J = self._addable(A, x, len(S))
        if not len(J):
            return -np.inf, -1
        rss_new, B, bj = self._adds(A, S, b, rss, M, J)
        tol = self._tol(A)
        ok = np.all(B[A.signed[S]] >= -tol, axis=0) & (~A.signed[J] | (bj >= -tol))
        f = np.where(ok, self._f(A, len(S) + 1, rss_new), -np.inf)
        k = int(np.argmax(f))
        return float(f[k]), int(J[k])

    def _stepwise(self, A: _Arrays) -> np.ndarray:
        x = A.required.copy()
        while True:
            S = np.flatnonzero(x)
            b, rss, M = self._fit(A, S)
            cur = self._f(A, len(S), rss)
            f, j = self._best_adds(A, x, S, b, rss, M)
            if not f > cur + self._gain_tol(cur):
                return x
            x[j] = True

    @staticmethod
    def _gain_tol(cur: float) -> float:
        return 1e-9 * max(1.0, abs(cur))

    def _best_move(self, A: _Arrays, x: np.ndarray):
        """Best ``(objective, adds, drops)`` over add / drop / swap moves."""
        S = np.flatnonzero(x)
        b, rss, M = self._fit(A, S)
        tol = self._tol(A)
        f, j = self._best_adds(A, x, S, b, rss, M)
        best = (f, (j,) if j >= 0 else (), ())
        drop_pos = np.flatnonzero(~A.required[S])
        if not len(drop_pos):
            return best
        rss_drop, B = self._drops(A, b, rss, M)
        signed = A.signed[S]
        for p in drop_pos:
            keep = np.arange(len(S)) != p
            Sp = S[keep]
            bp = B[keep, p]
            if np.all(bp[signed[keep]] >= -tol):  # drop p
                fd = float(self._f(A, len(Sp), rss_drop[p]))
                if fd > best[0]:
                    best = (fd, (), (S[p],))
            # swap: drop p, then the best add (p's group is free again)
            mp = M[np.ix_(keep, keep)] - np.outer(M[keep, p], M[p, keep]) / M[p, p]
            xp = x.copy()
            xp[S[p]] = False
            fs, j = self._best_adds(A, xp, Sp, bp, rss_drop[p], mp)
            if j >= 0 and j != S[p] and fs > best[0]:
                best = (fs, (j,), (S[p],))
        return best

    def _local_search(self, A: _Arrays, x: np.ndarray) -> np.ndarray:
        x = x.copy()
        S = np.flatnonzero(x)
        cur = float(self._f(A, len(S), self._fit(A, S)[1]))
        for _ in range(self.max_rounds):
            f, adds, drops = self._best_move(A, x)
            if not f > cur + self._gain_tol(cur):
                return x
            y = x.copy()
            y[list(drops)] = False
            y[list(adds)] = True
            S = np.flatnonzero(y)
            exact = float(self._f(A, len(S), self._fit(A, S)[1]))
            # rank-one updates can drift on near-collinear columns: confirm
            if not (exact > cur + self._gain_tol(cur) and self._feasible(A, y)):
                return x
            x, cur = y, exact
        return x


def _block_rows(rng: np.random.Generator, n: int, block: int) -> np.ndarray:
    """Row indices of a circular moving-block bootstrap resample of length n."""
    block = max(1, min(int(block), n))
    starts = rng.integers(0, n, size=-(-n // block))
    return ((starts[:, None] + np.arange(block)[None, :]) % n).ravel()[:n]

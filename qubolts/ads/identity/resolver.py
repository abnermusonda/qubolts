"""The identity qubolt."""

from __future__ import annotations

import dimod
import numpy as np

from qubolts.core.contract import Resolver

from .model import Decision, IdentityProblem, _Arrays, canonical

_EPS = 1e-9


class Identity(Resolver[IdentityProblem, Decision]):
    """Resolve a hard identity cluster by correlation clustering.

    Encoding: ``x_{i,k}`` = node ``i`` takes cluster label ``k``, with integer
    labels only (no node ids reach the QUBO). Node ``i`` may use labels
    ``0..i``, which removes the label-permutation symmetry and cuts the
    variable count from ``n^2`` to ``n(n+1)/2``. The objective rewards
    ``w_ij`` for every label the two nodes share; one-hot, cannot-link and
    cluster-size rules are penalties.

    Classical references: connected components of positive edges (what a
    deterministic pipeline does; prone to chaining), and greedy additive edge
    contraction (GAEC: repeatedly merge the two clusters with the largest
    positive total weight between them), which is the fallback baseline.

    Args:
        penalty_factor: multiplier on the one-hot / constraint penalty, which
            is already set above any node's total absolute edge weight.
        max_clusters: cap on cluster labels in the QUBO (default: one per node).
            Lower it to shrink the QUBO when few entities are expected.
        polish: run local search on every repaired sample.
        max_rounds: local search iteration limit.
    """

    name = "ads.identity"

    def __init__(
        self,
        penalty_factor: float = 1.5,
        max_clusters: int | None = None,
        polish: bool = True,
        max_rounds: int = 1000,
    ):
        if max_clusters is not None and max_clusters < 1:
            raise ValueError("max_clusters must be positive")
        self.penalty_factor = penalty_factor
        self.max_clusters = max_clusters
        self.polish = polish
        self.max_rounds = max_rounds

    # --- encoding ---------------------------------------------------------------

    def _labels_for(self, n: int) -> list[range]:
        K = min(n, self.max_clusters or n)
        return [range(min(i, K - 1) + 1) for i in range(n)]

    def build_bqm(self, problem: IdentityProblem) -> dimod.BinaryQuadraticModel:
        A = problem._arrays
        n = len(problem.nodes)
        labels = self._labels_for(n)
        scale = float(np.abs(A.W).max(initial=0.0)) or 1.0
        W = A.W / scale
        lam = self.penalty_factor * (1.0 + float(np.abs(W).sum(axis=1).max(initial=0.0)))

        bqm = dimod.BinaryQuadraticModel(vartype="BINARY")
        for i in range(n):
            bqm.add_linear_equality_constraint(
                [((i, k), 1) for k in labels[i]], lagrange_multiplier=lam, constant=-1
            )
        rows, cols = np.nonzero(np.triu(W, k=1))
        for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
            for k in range(min(len(labels[i]), len(labels[j]))):
                bqm.add_quadratic((i, k), (j, k), -W[i, j])
        rows, cols = np.nonzero(np.triu(A.CL, k=1))
        for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
            for k in range(min(len(labels[i]), len(labels[j]))):
                bqm.add_quadratic((i, k), (j, k), lam)
        if A.cap < n:
            for k in range(len(labels[-1])):
                members = [i for i in range(n) if k in labels[i]]
                if len(members) > A.cap:
                    bqm.add_linear_inequality_constraint(
                        [((i, k), 1) for i in members],
                        lagrange_multiplier=lam,
                        label=f"size_{k}",
                        lb=0,
                        ub=A.cap,
                    )
        return bqm

    def decode(self, problem: IdentityProblem, sample: dict) -> Decision:
        """One label per node. Nodes with several labels keep the one most
        strongly tied to already-labelled nodes; nodes with none become singletons."""
        A = problem._arrays
        n = len(problem.nodes)
        chosen: list[list[int]] = [[] for _ in range(n)]
        for v, x in sample.items():
            if x and isinstance(v, tuple) and len(v) == 2:
                i, k = v
                if isinstance(i, int) and 0 <= i < n and isinstance(k, int):
                    chosen[i].append(k)
        L = np.full(n, -1)
        for i, ks in enumerate(chosen):
            if len(ks) == 1:
                L[i] = ks[0]
        for i, ks in enumerate(chosen):
            if len(ks) > 1:
                pull = [A.W[i, L == k].sum() for k in ks]
                L[i] = ks[int(np.argmax(pull))]
        for i in range(n):
            if L[i] < 0:
                L[i] = n + i  # a fresh singleton label
        return canonical(L.tolist())

    # --- business logic ---------------------------------------------------------

    def objective(self, problem: IdentityProblem, decision: Decision) -> float:
        L = np.asarray(decision)
        same = L[:, None] == L[None, :]
        return float(0.5 * (problem._arrays.W * same).sum())

    def is_feasible(self, problem: IdentityProblem, decision: Decision) -> bool:
        if len(decision) != len(problem.nodes):
            return False
        if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in decision):
            return False
        return self._violations(problem._arrays, np.asarray(decision)) == 0

    # --- baselines --------------------------------------------------------------

    def baseline(self, problem: IdentityProblem) -> Decision:
        """GAEC: merge the two clusters with the largest positive total weight
        between them, while the merge is allowed, until no merge helps."""
        A = problem._arrays
        n = len(problem.nodes)
        L = np.arange(n)
        B = A.W.copy()  # weight between clusters
        CL = A.CL.copy()  # cannot-link between clusters
        size = np.ones(n, dtype=np.intp)
        active = np.ones(n, dtype=bool)
        while True:
            ok = (
                active[:, None]
                & active[None, :]
                & ~CL
                & (size[:, None] + size[None, :] <= A.cap)
                & (B > _EPS)
            )
            np.fill_diagonal(ok, False)
            if not ok.any():
                return canonical(L.tolist())
            a, b = np.unravel_index(np.argmax(np.where(ok, B, -np.inf)), B.shape)
            B[a, :] += B[b, :]
            B[:, a] += B[:, b]
            B[a, a] = 0.0
            CL[a, :] |= CL[b, :]
            CL[:, a] |= CL[:, b]
            CL[a, a] = False
            size[a] += size[b]
            active[b] = False
            B[b, :] = B[:, b] = 0.0
            L[L == b] = a

    def components(self, problem: IdentityProblem) -> Decision:
        """Connected components of positive edges (transitive closure, as
        deterministic matching does), then split as needed to respect
        cannot-link and size rules."""
        A = problem._arrays
        n = len(problem.nodes)
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i, j in zip(*np.nonzero(np.triu(A.W > 0, k=1)), strict=True):
            parent[find(int(i))] = find(int(j))
        L = np.array([find(i) for i in range(n)])
        return canonical(self._make_feasible(A, L).tolist())

    # --- repair and local search -----------------------------------------------

    def repair(self, problem: IdentityProblem, decision: Decision) -> Decision:
        A = problem._arrays
        L = self._make_feasible(A, np.asarray(decision))
        if self.polish:
            L = self._local_search(A, L)
        return canonical(L.tolist())

    def local_search(self, problem: IdentityProblem, decision: Decision) -> Decision:
        """Best-improvement search from a feasible clustering.

        Moves: move a node to another cluster; split a node off as a
        singleton; merge two clusters; swap two nodes between clusters (keeps
        sizes, so it still works when size caps bind).
        """
        A = problem._arrays
        return canonical(self._local_search(A, np.asarray(decision)).tolist())

    # --- vectorized internals (L: label per node, labels in 0..n-1) -------------

    @staticmethod
    def _relabel(L: np.ndarray) -> np.ndarray:
        return np.unique(np.asarray(L), return_inverse=True)[1].astype(np.intp)

    @staticmethod
    def _onehot(L: np.ndarray, n: int) -> np.ndarray:
        Z = np.zeros((len(L), n))
        Z[np.arange(len(L)), L] = 1.0
        return Z

    def _violations(self, A: _Arrays, L: np.ndarray) -> int:
        n = len(L)
        if n == 0:
            return 0
        L = self._relabel(L)
        size = np.bincount(L, minlength=n)
        same = L[:, None] == L[None, :]
        return int(np.maximum(size - A.cap, 0).sum() + (A.CL & same).sum() // 2)

    def _make_feasible(self, A: _Arrays, L: np.ndarray) -> np.ndarray:
        """Evict the least attached node from each violating cluster into its
        best allowed cluster (or a new singleton) until every rule holds."""
        n = len(L)
        L = self._relabel(L)
        while self._violations(A, L):
            Z = self._onehot(L, n)
            M = A.W @ Z
            size = Z.sum(axis=0)
            same = L[:, None] == L[None, :]
            in_cl = (A.CL & same).any(axis=1)
            oversize = size[L] > A.cap
            cand = np.flatnonzero(in_cl | oversize)
            # evict the node with the least pull to its own cluster
            u = cand[int(np.argmin(M[cand, L[cand]]))]
            CLZ = A.CL[u] @ Z
            ok = (size > 0) & (size + 1 <= A.cap) & (CLZ == 0)
            ok[L[u]] = False
            gains = np.where(ok, M[u], -np.inf)
            empty = np.flatnonzero(size == 0)
            best = int(np.argmax(gains))
            if gains[best] > 0 or not len(empty):
                L[u] = best if np.isfinite(gains[best]) else empty[0]
            else:
                L[u] = empty[0]
        return L

    def _local_search(self, A: _Arrays, L: np.ndarray) -> np.ndarray:
        n = len(L)
        if n < 2:
            return L
        L = self._relabel(L)
        tol = _EPS * max(1.0, float(np.abs(A.W).max(initial=0.0)))
        idx = np.arange(n)
        CLi = A.CL.astype(float)
        for _ in range(self.max_rounds):
            Z = self._onehot(L, n)
            M = A.W @ Z  # pull of node u to cluster k
            CLZ = CLi @ Z  # cannot-link partners of u in cluster k
            size = Z.sum(axis=0)
            own = M[idx, L]
            best = (tol, None)

            # move u to an existing cluster k
            g = M - own[:, None]
            ok = (size[None, :] > 0) & (size[None, :] + 1 <= A.cap) & (CLZ == 0)
            ok[idx, L] = False
            g = np.where(ok, g, -np.inf)
            k = int(np.argmax(g))
            if g.flat[k] > best[0]:
                u, c = np.unravel_index(k, g.shape)
                best = (g.flat[k], ("move", u, c))
            # split u off as a singleton
            empty = np.flatnonzero(size == 0)
            if len(empty):
                g = np.where(size[L] > 1, -own, -np.inf)
                u = int(np.argmax(g))
                if g[u] > best[0]:
                    best = (g[u], ("move", u, empty[0]))
            # merge clusters a and b
            Bc = Z.T @ A.W @ Z
            CLc = Z.T @ CLi @ Z
            ok = (
                np.triu(np.ones((n, n), dtype=bool), k=1)
                & (size[:, None] > 0)
                & (size[None, :] > 0)
                & (size[:, None] + size[None, :] <= A.cap)
                & (CLc == 0)
            )
            g = np.where(ok, Bc, -np.inf)
            k = int(np.argmax(g))
            if g.flat[k] > best[0]:
                a, b = np.unravel_index(k, g.shape)
                best = (g.flat[k], ("merge", a, b))
            # swap u and v between their clusters
            G = M[:, L] - own[:, None]  # [u, v]: u joins v's cluster (v still there)
            swap = G + G.T - 2.0 * A.W
            ok = (L[:, None] != L[None, :]) & np.triu(np.ones((n, n), dtype=bool), k=1)
            ok &= (CLZ[:, L] - CLi == 0) & (CLZ[:, L] - CLi == 0).T
            g = np.where(ok, swap, -np.inf)
            k = int(np.argmax(g))
            if g.flat[k] > best[0]:
                u, v = np.unravel_index(k, g.shape)
                best = (g.flat[k], ("swap", u, v))

            if best[1] is None:
                return L
            kind, a, b = best[1]
            if kind == "move":
                L[a] = b
            elif kind == "merge":
                L[L == b] = a
            else:
                L[a], L[b] = L[b], L[a]
        return L

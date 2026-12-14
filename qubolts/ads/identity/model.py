"""Problem definition for resolving a hard identity cluster.

The decision: which nodes (devices, cookies, hashed emails, MAIDs) belong to
the same person or household.

Scope: only the small, ambiguous components left after blocking and
deterministic matching. Never the full graph.

Objective (maximize)::

    sum over candidate edges (u, v) placed in the same cluster of w_uv

with ``w_uv`` the log-odds that ``u`` and ``v`` are the same entity (use
:func:`log_odds` on calibrated match probabilities). Positive weights pull
nodes together, negative weights push them apart. The objective is the
log-likelihood ratio of the clustering against "every node is its own
entity" (which scores 0), so it is the correlation clustering objective.

Pairs without a candidate edge weigh ``missing_weight`` (slightly negative by
default): blocking not proposing a pair is weak evidence the nodes differ, and
it stops the model from merging nodes that nothing connects.

Constraints: optional maximum cluster size (a household rarely has 40
devices) and hard cannot-link pairs (e.g. two distinct verified logins).

Privacy: node ids never leave this object. QUBO variables are
``(node_index, cluster_index)`` integers, so remote backends see only numbers,
and a decision is a tuple of integer labels in node order, so run logs hold
no identifiers. Map a decision back with :meth:`IdentityProblem.clusters`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from qubolts.core.validate import as_int, as_real

#: cluster label per node, in ``IdentityProblem.nodes`` order
Decision = tuple[int, ...]


def log_odds(p: float, prior: float = 0.5, clip: float = 1e-6) -> float:
    """Edge weight from a calibrated match probability ``p``.

    ``prior`` is the base rate the scorer was calibrated against; with the
    default 0.5 the weight is ``log(p / (1 - p))``: positive above 0.5,
    negative below.
    """
    p = min(max(as_real(p, "probability", lo=0.0, hi=1.0), clip), 1.0 - clip)
    prior = min(max(as_real(prior, "prior", lo=0.0, hi=1.0), clip), 1.0 - clip)
    return math.log(p / (1.0 - p)) - math.log(prior / (1.0 - prior))


@dataclass
class IdentityProblem:
    #: opaque node ids (hashed identifiers); kept local, never put in the QUBO
    nodes: list[str]
    #: ``(u, v) -> log-odds weight``; order does not matter
    edges: dict[tuple[str, str], float]
    max_cluster_size: int | None = None
    #: pairs that may never share a cluster
    cannot_link: set[tuple[str, str]] = field(default_factory=set)
    #: weight of every pair with no candidate edge (<= 0)
    missing_weight: float = -0.1

    def __post_init__(self) -> None:
        for v in self.nodes:
            if not isinstance(v, str) or not v:
                raise ValueError(f"node ids must be non-empty strings, got {v!r}")
        if len(self.nodes) != len(set(self.nodes)):
            raise ValueError("node ids must be unique")
        self._index = {v: i for i, v in enumerate(self.nodes)}

        edges: dict[tuple[str, str], float] = {}
        for (u, v), w in self.edges.items():
            self._check_pair(u, v, "edge")
            weight = as_real(w, f"edge weight ({u!r}, {v!r})")
            key = _key(u, v)
            if key in edges and edges[key] != weight:
                raise ValueError(f"edge ({u!r}, {v!r}) given twice with different weights")
            edges[key] = weight  # an explicit 0 differs from a missing edge
        self.edges = edges

        cl = set()
        for u, v in self.cannot_link:
            self._check_pair(u, v, "cannot-link")
            cl.add(_key(u, v))
        self.cannot_link = cl
        if self.max_cluster_size is not None:
            self.max_cluster_size = as_int(self.max_cluster_size, "max_cluster_size", lo=1)
        self.missing_weight = as_real(self.missing_weight, "missing_weight", hi=0.0)
        self._arrays = _Arrays(self)

    def _check_pair(self, u: str, v: str, what: str) -> None:
        missing = {u, v} - self._index.keys()
        if missing:
            raise ValueError(f"{what} ({u!r}, {v!r}) names unknown node(s)")
        if u == v:
            raise ValueError(f"{what} ({u!r}, {v!r}) joins a node to itself")

    def clusters(self, decision: Sequence[int]) -> list[list[str]]:
        """Node ids grouped by cluster, largest first, ids in input order."""
        if len(decision) != len(self.nodes):
            raise ValueError("decision length does not match the number of nodes")
        groups: dict[int, list[str]] = {}
        for node, label in zip(self.nodes, decision, strict=True):
            groups.setdefault(int(label), []).append(node)
        return sorted(groups.values(), key=lambda g: (-len(g), self._index[g[0]]))

    def decision_from_clusters(self, clusters: Sequence[Sequence[str]]) -> Decision:
        """Inverse of :meth:`clusters`; every node must appear exactly once."""
        labels = [-1] * len(self.nodes)
        for k, group in enumerate(clusters):
            for node in group:
                i = self._index[node]
                if labels[i] != -1:
                    raise ValueError(f"node {node!r} appears in two clusters")
                labels[i] = k
        if -1 in labels:
            raise ValueError("every node must be in a cluster")
        return canonical(labels)

    # --- serialization: the contract between Spark jobs and the resolver ---

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": list(self.nodes),
            "edges": [{"u": u, "v": v, "weight": w} for (u, v), w in sorted(self.edges.items())],
            "max_cluster_size": self.max_cluster_size,
            "cannot_link": [{"u": u, "v": v} for u, v in sorted(self.cannot_link)],
            "missing_weight": self.missing_weight,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> IdentityProblem:
        return cls(
            nodes=list(d["nodes"]),
            edges={(e["u"], e["v"]): e["weight"] for e in d.get("edges", [])},
            max_cluster_size=d.get("max_cluster_size"),
            cannot_link={(c["u"], c["v"]) for c in d.get("cannot_link", [])},
            missing_weight=d.get("missing_weight", -0.1),
        )


def canonical(labels: Sequence[int]) -> Decision:
    """Relabel clusters 0, 1, 2, ... in order of first appearance."""
    seen: dict[int, int] = {}
    return tuple(seen.setdefault(int(x), len(seen)) for x in labels)


def pairwise_scores(decision: Sequence[int], truth: Sequence[int]) -> dict[str, float]:
    """Pairwise precision, recall and F1 of a clustering against ground truth."""
    d = np.asarray(decision)
    t = np.asarray(truth)
    if d.shape != t.shape:
        raise ValueError("decision and truth must have the same length")
    iu = np.triu_indices(len(d), k=1)
    same_d = (d[:, None] == d[None, :])[iu]
    same_t = (t[:, None] == t[None, :])[iu]
    tp = float((same_d & same_t).sum())
    precision = tp / same_d.sum() if same_d.any() else 1.0
    recall = tp / same_t.sum() if same_t.any() else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


class _Arrays:
    def __init__(self, p: IdentityProblem):
        n = len(p.nodes)
        idx = p._index
        self.W = np.full((n, n), p.missing_weight)
        np.fill_diagonal(self.W, 0.0)
        for (u, v), w in p.edges.items():
            self.W[idx[u], idx[v]] = self.W[idx[v], idx[u]] = w
        self.CL = np.zeros((n, n), dtype=bool)
        for u, v in p.cannot_link:
            self.CL[idx[u], idx[v]] = self.CL[idx[v], idx[u]] = True
        self.cap = p.max_cluster_size if p.max_cluster_size is not None else n


def _key(u: str, v: str) -> tuple[str, str]:
    return (u, v) if u < v else (v, u)

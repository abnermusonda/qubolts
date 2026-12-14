"""Synthetic identity clusters with known ground truth, for tests and benchmarks."""

from __future__ import annotations

import numpy as np

from .model import Decision, IdentityProblem, canonical, log_odds


def synthetic_problem(
    n: int = 20,
    seed: int = 0,
    *,
    persons_per_household: tuple[int, int] = (1, 3),
    devices_per_person: tuple[int, int] = (1, 4),
    same_person_edge_rate: float = 0.7,
    household_edge_rate: float = 0.5,
    stray_edge_rate: float = 0.05,
    login_rate: float = 0.5,
    max_cluster_size: int | None = None,
    missing_weight: float = -0.1,
    with_truth: bool = False,
) -> IdentityProblem | tuple[IdentityProblem, Decision]:
    """Generate a reproducible hard cluster of ``n`` nodes and its true persons.

    People live in households and own several devices. Candidate edges carry
    calibrated match probabilities: high within a person (Beta(6, 2)),
    ambiguous between people of one household, who share IPs and Wi-Fi
    (Beta(2, 3)), and low across households (Beta(1.5, 6)). Some people have a
    verified login node; two different logins can never link. Node ids are
    opaque and shuffled.

    Returns the problem, or ``(problem, truth)`` with ``with_truth=True``,
    where ``truth`` is the person label per node in node order.
    """
    rng = np.random.default_rng(seed)
    person, household, is_login = [], [], []
    p_id = h_id = 0
    while len(person) < n:
        for _ in range(rng.integers(persons_per_household[0], persons_per_household[1] + 1)):
            k = int(rng.integers(devices_per_person[0], devices_per_person[1] + 1))
            login = rng.random() < login_rate
            for d in range(k):
                person.append(p_id)
                household.append(h_id)
                is_login.append(login and d == 0)
            p_id += 1
        h_id += 1
    order = rng.permutation(len(person))[:n]
    person = np.array(person)[order]
    household = np.array(household)[order]
    is_login = np.array(is_login)[order]
    nodes = [f"n{i:03d}" for i in range(n)]

    edges: dict[tuple[str, str], float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            if person[i] == person[j]:
                rate, (a, b) = same_person_edge_rate, (6.0, 2.0)
            elif household[i] == household[j]:
                rate, (a, b) = household_edge_rate, (2.0, 3.0)
            else:
                rate, (a, b) = stray_edge_rate, (1.5, 6.0)
            if rng.random() < rate:
                edges[(nodes[i], nodes[j])] = round(log_odds(float(rng.beta(a, b))), 4)

    logins = np.flatnonzero(is_login)
    cannot_link = {
        (nodes[i], nodes[j])
        for x, i in enumerate(logins)
        for j in logins[x + 1 :]
        if person[i] != person[j]
    }
    problem = IdentityProblem(nodes, edges, max_cluster_size, cannot_link, missing_weight)
    if with_truth:
        return problem, canonical(person.tolist())
    return problem

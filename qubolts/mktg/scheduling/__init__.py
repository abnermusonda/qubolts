"""Scheduling qubolt: time-slot jobs under rate limits, dependencies and contact caps.

Two uses with the same formulation
    * audience refreshes and syncs to ad platforms under API rate limits
    * journey / send-time scheduling for email, push and SMS under contact caps

Decision
    The start slot of each job, or skipping an optional job. QUBO variables
    ``(job_id, slot)`` plus ``(job_id, -1)`` for skip, one-hot per job.

Objective (maximize the negative cost)
    Lateness against each job's due slot, a per-slot start preference
    (off-peak API windows, best send time per segment) and the cost of
    skipping optional jobs.

Constraints
    * capacity per platform and slot: ``sum load_j over running jobs <= cap``
    * dependencies: ``after`` starts once ``before`` has ended (+ lag); a skipped
      predecessor forces skipping its successor (pairwise penalties)
    * contact spacing: jobs reaching a common segment start at least the
      segment's ``gap`` slots apart (pairwise penalties)

Honest benchmarking
    ``qubolts-bench scheduling`` compares against earliest-due-date list
    scheduling (the fallback) and EDD + local search. The strongest classical
    tools here are constraint programming and MILP (e.g. OR-Tools CP-SAT),
    which qubolts does not depend on: compare against them before claiming
    an advantage.

Inputs from Spark
    Job catalogue with durations and loads, platform rate limits, SLAs, history.

Usage::

    from qubolts import solve
    from qubolts.mktg.scheduling import Scheduling, SchedulingProblem

    problem = SchedulingProblem.from_dict(json.load(open("jobs.json")))
    solution = solve(Scheduling(), problem)
    print(solution.decision, Scheduling().timetable(problem, solution.decision))
"""

from .model import Decision, Dependency, Job, Platform, SchedulingProblem
from .resolver import Scheduling
from .synthetic import synthetic_problem

__all__ = [
    "Decision",
    "Dependency",
    "Job",
    "Platform",
    "Scheduling",
    "SchedulingProblem",
    "synthetic_problem",
]

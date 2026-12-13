"""Input validation shared by problem models.

Problem objects are the contract between Spark jobs (or JSON files) and the
resolvers, so they are validated on construction: a NaN budget or a string
where a number belongs must fail loudly, not produce a silently wrong plan.
"""

from __future__ import annotations

import math
import numbers
from decimal import Decimal
from typing import Any

#: prefix of slack variables added to QUBOs; ids may not use it
RESERVED_ID_PREFIX = "slack_"


def is_number(v: Any) -> bool:
    """Real numbers, including ``Decimal`` (what Spark returns for DECIMAL columns)."""
    return not isinstance(v, bool) and isinstance(v, (numbers.Real, Decimal))


def as_int(v: Any, what: str, *, lo: int | None = None) -> int:
    """Accept integers (and integral floats such as 10.0); reject bools, strings, NaN."""
    if not is_number(v):
        raise TypeError(f"{what} must be an integer, got {type(v).__name__} {v!r}")
    if not isinstance(v, numbers.Integral):
        if not math.isfinite(float(v)) or v != int(v):
            raise ValueError(f"{what} must be an integer, got {v!r}")
    out = int(v)
    if lo is not None and out < lo:
        raise ValueError(f"{what} must be >= {lo}, got {out}")
    return out


def as_real(
    v: Any,
    what: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict: bool = False,
) -> float:
    """Accept finite real numbers in ``[lo, hi]`` (``(lo, hi]`` if ``strict``)."""
    if not is_number(v):
        raise TypeError(f"{what} must be a number, got {type(v).__name__} {v!r}")
    out = float(v)
    if not math.isfinite(out):
        raise ValueError(f"{what} must be finite, got {out}")
    if lo is not None and (out <= lo if strict else out < lo):
        raise ValueError(f"{what} must be {'>' if strict else '>='} {lo}, got {out}")
    if hi is not None and out > hi:
        raise ValueError(f"{what} must be <= {hi}, got {out}")
    return out


def check_id(v: Any, what: str) -> str:
    """A non-empty string id that cannot be mistaken for a QUBO slack variable."""
    if not isinstance(v, str) or not v:
        raise ValueError(f"{what} must be a non-empty string, got {v!r}")
    if v.startswith(RESERVED_ID_PREFIX):
        raise ValueError(
            f"{what} {v!r} uses the reserved prefix {RESERVED_ID_PREFIX!r} "
            "(it would be mistaken for a QUBO slack variable)"
        )
    return v

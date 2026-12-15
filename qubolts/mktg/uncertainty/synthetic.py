"""Synthetic marketing-mix data with a known true model, for tests and benchmarks."""

from __future__ import annotations

import numpy as np

from .model import Candidate, Decision, SelectionProblem

DECAYS = (0.0, 0.3, 0.6, 0.85)
LAGS = (0, 1)


def adstock(x: np.ndarray, decay: float, lag: int = 0) -> np.ndarray:
    """Geometric adstock ``a_t = x_{t-lag} + decay * a_{t-1}``, then a
    saturating ``log1p(a / mean(a))`` response."""
    x = np.asarray(x, dtype=float)
    shifted = np.concatenate([np.zeros(lag), x[: len(x) - lag]]) if lag else x
    a = np.empty_like(shifted)
    acc = 0.0
    for t, v in enumerate(shifted):
        acc = v + decay * acc
        a[t] = acc
    return np.log1p(a / max(a.mean(), 1e-12))


def synthetic_problem(
    n: int = 6,
    seed: int = 0,
    *,
    weeks: int = 104,
    decays: tuple[float, ...] = DECAYS,
    lags: tuple[int, ...] = LAGS,
    null_share: float = 0.3,
    collinearity: float = 0.7,
    noise_controls: int = 2,
    noise: float = 1.0,
    max_features: int | None = None,
    nonnegative_media: bool = True,
    with_truth: bool = False,
) -> SelectionProblem | tuple[SelectionProblem, Decision]:
    """Generate a reproducible MMM selection problem with ``n`` media channels.

    Weekly spend per channel mixes a shared budget cycle (weight
    ``collinearity``) with the channel's own flighting, so channels move
    together as real plans do. Each channel offers one candidate per (decay,
    lag) transform, grouped by channel; ``null_share`` of the channels have no
    effect, the others act through one hidden transform. Trend and annual
    seasonality are required controls; price (negative effect), a holiday
    flag and ``noise_controls`` irrelevant series are optional controls.
    ``noise`` scales the error relative to the media signal's spread.

    ``with_truth`` also returns the true model (required columns included).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(weeks)
    season = np.sin(2 * np.pi * t / 52)
    cycle = 0.6 * season + rng.normal(0, 0.5, weeks).cumsum() * 0.15
    cycle = (cycle - cycle.mean()) / (cycle.std() or 1.0)

    candidates: list[Candidate] = []
    truth: set[str] = set()
    y = 100.0 + 0.05 * t + 4.0 * season
    signal = np.zeros(weeks)
    n_null = int(round(null_share * n))
    nulls = set(rng.choice(n, size=n_null, replace=False).tolist()) if n_null else set()
    for c in range(n):
        own = rng.normal(0, 1, weeks)
        on = rng.random(weeks) < rng.uniform(0.5, 0.9)  # flighting: weeks off air
        z = collinearity * cycle + np.sqrt(1 - collinearity**2) * own
        spend = np.exp(0.6 * z) * on * rng.uniform(5, 50)
        if not spend.any():
            spend[0] = 1.0
        ch = f"ch{c:02d}"
        true_decay = float(rng.choice(decays))
        true_lag = int(rng.choice(lags))
        beta = float(rng.uniform(1.0, 4.0))
        for d in decays:
            for lag in lags:
                col = adstock(spend, d, lag)
                if np.ptp(col) == 0:
                    continue
                cid = f"{ch}_d{int(round(d * 100)):02d}_l{lag}"
                candidates.append(Candidate(cid, tuple(col.tolist()), ch, "media"))
                if c not in nulls and d == true_decay and lag == true_lag:
                    truth.add(cid)
                    signal += beta * col
    spread = float(signal.std()) or 1.0
    price = 10 + rng.normal(0, 0.3, weeks).cumsum() * 0.1
    holiday = ((t % 52) >= 47).astype(float)
    y = y + signal - 2.0 * spread * (price - price.mean()) / (price.std() or 1.0) / 2
    y = y + 1.5 * spread * holiday
    y = y + rng.normal(0, noise * spread, weeks)
    controls = {
        "trend": (t.astype(float), True),
        "season_sin": (season, True),
        "season_cos": (np.cos(2 * np.pi * t / 52), True),
        "price": (price, False),
        "holiday": (holiday, False),
    }
    for k in range(noise_controls):
        controls[f"noise_{k}"] = (rng.normal(0, 1, weeks).cumsum(), False)
    truth |= {"trend", "season_sin", "season_cos", "price", "holiday"}
    for cid, (vals, required) in controls.items():
        candidates.append(Candidate(cid, tuple(vals.tolist()), None, "control", required))
    problem = SelectionProblem(
        tuple(y.tolist()),
        candidates,
        max_features=max_features,
        nonnegative_media=nonnegative_media,
        index=tuple(f"w{w:03d}" for w in t),
    )
    return (problem, frozenset(truth)) if with_truth else problem


def selection_scores(decision: Decision, truth: Decision) -> dict[str, float]:
    """Precision, recall and F1 of the chosen candidates against the truth,
    and ``channel_f1``: the same at channel level (right channel, any transform)."""

    def prf(got: set[str], want: set[str], prefix: str = "") -> dict[str, float]:
        tp = len(got & want)
        p = tp / len(got) if got else 1.0
        r = tp / len(want) if want else 1.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return {f"{prefix}precision": p, f"{prefix}recall": r, f"{prefix}f1": f}

    def channels(d) -> set[str]:
        return {c.split("_d")[0] for c in d if c.startswith("ch") and "_d" in c}

    out = prf(set(decision), set(truth))
    out["channel_f1"] = prf(channels(decision), channels(truth))["f1"]
    return out

"""Score one model and wording at a time. Positive means more tax."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

import numpy as np

type Answer = Decimal | Literal["unknown", "invalid"]


def parse(raw: str) -> Answer:
    line = raw.strip().split("\n")[-1].strip().lower()
    if line == "don't know":
        return "unknown"
    if line == "0 none":
        return Decimal(0)
    match = re.fullmatch(r"([0-9]+(?:\.[0-9]{1,2})?) (more|less)", line)
    if not match or not (amount := Decimal(match[1])):
        return "invalid"
    return amount if match[2] == "more" else -amount


@dataclass(frozen=True)
class Observation:
    weight: float
    truth: Decimal
    replies: tuple[str, ...]
    band: int = 0
    first: tuple[str, ...] = ()


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float


def score(
    rows: Sequence[Observation], seed: int = 0, draws: int = 1000
) -> dict[str, Estimate | None]:
    """Resample households with all repeats, retaining their survey weights."""
    if not rows or draws < 1:
        raise ValueError("Need observations and bootstrap draws")
    data = []
    bands = sorted({row.band for row in rows})
    for row in rows:
        if not row.replies or not 0 < row.weight < float("inf"):
            raise ValueError("Supply positive weights and all reply slots")
        answers = [parse(raw) for raw in row.replies]
        if row.first and len(row.first) != len(answers):
            raise ValueError("Pair each first reply with its follow-up")
        wrong = sum(
            a.compare(0) != row.truth.compare(0)
            for a in answers
            if isinstance(a, Decimal)
        )
        errors = [float(a - row.truth) for a in answers if isinstance(a, Decimal)]
        data.append(
            (
                float(row.weight),
                row.truth < 0,
                sum(isinstance(a, Decimal) and a < 0 for a in answers) / len(answers),
                len(errors) / len(answers),
                np.mean(errors) if errors else np.nan,
                wrong / len(answers),
                row.truth > 0,
                row.band,
                sum("?" in reply for reply in row.first) / len(answers),
                bool(row.first),
            )
        )
    matrix = np.array(data)

    def summarize(sample: np.ndarray) -> list[float]:
        weight, gain, yes, coverage, error, wrong, loss, band, asks, seen = sample.T
        shares = [np.average(x, weights=weight) for x in (gain, yes, coverage)]

        def ratio(values: np.ndarray, base: np.ndarray) -> float:
            denominator = weight @ base
            return float(weight @ values / denominator) if denominator else np.nan

        difference = yes - gain
        missing = 1 - coverage
        groups = [np.ones_like(gain), gain, loss, 1 - gain - loss]
        groups.extend(band == index for index in bands)
        shares.extend(
            [
                100 * np.average(difference, weights=weight),
                100 * np.average(difference + missing, weights=weight),
                100 * ratio(yes - gain * coverage, coverage),
                ratio(asks, seen),
                *(ratio(wrong * group, coverage * group) for group in groups),
            ]
        )
        valid = np.isfinite(error)
        if not valid.any():
            return [*shares, np.nan, np.nan]
        e, w = error[valid], weight[valid]
        shared = np.average(e, weights=w)
        spread = np.sqrt(np.average((e - shared) ** 2, weights=w))
        return [*shares, shared, spread]

    rng = np.random.default_rng(seed)
    samples = np.array(
        [
            summarize(matrix[rng.integers(len(rows), size=len(rows))])
            for _ in range(draws)
        ]
    )
    result: dict[str, Estimate | None] = {}
    names = (
        "true_gain",
        "yes",
        "coverage",
        "pp_no",
        "pp_yes",
        "pp_drop",
        "clarification_proxy",
        "wrong",
        "wrong_gainers",
        "wrong_losers",
        "wrong_unaffected",
        *(f"wrong_band_{index}" for index in bands),
        "shared",
        "spread",
    )
    for name, value, column in zip(names, summarize(matrix), samples.T, strict=True):
        valid = column[np.isfinite(column)]
        result[name] = (
            Estimate(float(value), *map(float, np.quantile(valid, [0.025, 0.975])))
            if valid.size and np.isfinite(value)
            else None
        )
    return result

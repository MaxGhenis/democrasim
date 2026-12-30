"""Score one model and wording at a time. Positive means more tax."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

import numpy as np

type Answer = Decimal | Literal["more", "less", "unknown", "invalid"]


def parse(raw: str) -> Answer:
    """Read a one-line reply. Leave anything longer or looser for a person."""
    line = raw.replace("*", "").replace("’", "'").lower().strip()
    if len(line.splitlines()) > 1:
        return "invalid"
    line = re.sub(r"\s+", " ", line).removesuffix(".")
    if line in ("don't know", "i don't know", "not sure", "i'm not sure"):
        return "unknown"
    if re.fullmatch(r"none|no change|\$?0(\.00?)?( none)?", line):
        return Decimal(0)
    line = re.sub(r"( in)?( state)?( income)? tax(es)?( (per|a|each) year)?$", "", line)
    line = re.sub(r" (per|a|each) year$", "", line)
    if line in ("more", "less"):
        return line
    number = r"(?:\$ ?)?([0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(\.[0-9]{1,2})?"
    match = re.fullmatch(number + r" (more|less)", line)
    if not match:
        return "invalid"
    amount = Decimal(match[1].replace(",", "") + (match[2] or ""))
    if not amount:
        return "invalid"
    return amount if match[3] == "more" else -amount


def direction(answer: Answer) -> int | None:
    """Return 1 for more tax, -1 for less, 0 for no change, None if not told."""
    if isinstance(answer, Decimal):
        return int(answer.compare(0))
    return {"more": 1, "less": -1}.get(answer)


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
        told = [d for a in answers if (d := direction(a)) is not None]
        wrong = sum(d != direction(row.truth) for d in told)
        errors = [float(a - row.truth) for a in answers if isinstance(a, Decimal)]
        data.append(
            (
                float(row.weight),
                row.truth < 0,
                told.count(-1) / len(answers),
                len(told) / len(answers),
                np.mean(errors) if errors else np.nan,
                wrong / len(answers),
                row.truth > 0,
                row.band,
                sum("?" in reply for reply in row.first) / len(answers),
                bool(row.first),
                answers.count("unknown") / len(answers),
            )
        )
    matrix = np.array(data)

    def summarize(sample: np.ndarray) -> list[float]:
        weight, gain, yes, coverage, error, wrong, loss, band, asks, seen, unknown = (
            sample.T
        )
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
                np.average(unknown, weights=weight),
                np.average(missing - unknown, weights=weight),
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
        "unknown",
        "invalid",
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

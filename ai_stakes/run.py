"""Plan prompts offline and journal bounded calls to an injected function."""

import argparse
import hashlib
import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

from ai_stakes.households import BANDS, Household, sample
from ai_stakes.measure import AMENDMENT, Measure
from ai_stakes.questions import BOOKLET, FORMAT, questions
from ai_stakes.score import Answer, Observation, parse


class Call(NamedTuple):
    model: str
    household: int
    arm: str
    repeat: int
    prompt: str
    followup: str = ""


@dataclass(frozen=True)
class Design:
    """Everything that decides which question goes to whom and what is true."""

    households: tuple[Household, ...]
    models: tuple[str, ...]
    repeats: int
    booklet: str = BOOKLET
    measure: Measure = AMENDMENT

    def calls(self) -> Iterator[Call]:
        for i, household in enumerate(self.households):
            arms = questions(household, self.measure.title, self.booklet)
            for arm, prompt in arms.items():
                for model in self.models:
                    for repeat in range(self.repeats):
                        yield Call(model, i, arm, repeat, prompt, FORMAT)

    @property
    def key(self) -> str:
        """Change with any household, weight, prompt, model, repeat or tax rule."""
        digest = hashlib.sha256(repr(self).encode())
        for call in self.calls():
            digest.update(repr(call).encode())
        return digest.hexdigest()


def run(
    calls: Iterable[Call],
    key: str,
    path: Path,
    send: Callable[[str, str | tuple[str, str, str]], str],
    limit_micros: int,
    max_micros: int,
) -> Iterator[tuple[Call, Answer]]:
    """Use one journal per design. Reserve a guaranteed ceiling per request."""
    if type(max_micros) is not int or max_micros <= 0:
        raise ValueError("Need a positive integer call ceiling")
    if type(limit_micros) is not int or limit_micros < 0:
        raise ValueError("Need a nonnegative integer budget")
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS calls (
            model TEXT, household INTEGER, arm TEXT, repeat INTEGER, prompt TEXT,
            followup TEXT, turn INTEGER, micros INTEGER, raw TEXT,
            PRIMARY KEY(model, household, arm, repeat, turn))"""
        )
        db.execute("CREATE TABLE IF NOT EXISTS design (key TEXT)")
        with db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT key FROM design").fetchall():
                if db.execute("SELECT 1 FROM calls").fetchone():
                    raise ValueError("Journal has replies but no design")
                db.execute("INSERT INTO design VALUES (?)", (key,))
        check(db, key)
        db.execute("CREATE INDEX IF NOT EXISTS costs ON calls(micros)")
        for call in calls:
            first = reserve(db, call, 1, limit_micros, max_micros)
            if first is None:
                return
            if not first:
                first = (send(call.model, call.prompt),)
                store(db, call, 1, first[0])
            raw = first[0]
            if call.followup:
                second = reserve(db, call, 2, limit_micros, max_micros)
                if second is None:
                    return
                if not second:
                    raw = send(call.model, (call.prompt, raw, call.followup))
                    store(db, call, 2, raw)
                else:
                    raw = second[0]
            yield call, parse(raw)


def check(db: sqlite3.Connection, key: str) -> None:
    if db.execute("SELECT key FROM design").fetchall() != [(key,)]:
        raise ValueError("Journal belongs to another design")


WHERE = "model=? AND household=? AND arm=? AND repeat=? AND turn=?"


def store(db: sqlite3.Connection, call: Call, turn: int, raw: str) -> None:
    with db:
        db.execute(f"UPDATE calls SET raw=? WHERE {WHERE}", (raw, *call[:4], turn))


def reserve(
    db: sqlite3.Connection, call: Call, turn: int, limit: int, ceiling: int
) -> tuple[str] | tuple[()] | None:
    """Return cached reply, empty tuple for a new reservation or None to stop."""
    key = (*call[:4], turn)
    with db:
        db.execute("BEGIN IMMEDIATE")
        saved = db.execute(
            f"SELECT prompt, followup, raw FROM calls WHERE {WHERE}", key
        ).fetchone()
        if saved:
            prompt, followup, raw = saved
            if (prompt, followup) != call[4:] or raw is None:
                raise ValueError(f"Changed or pending request: {key}")
            return (raw,)
        spent = db.execute("SELECT sum(micros) FROM calls").fetchone()[0]
        if (spent or 0) + ceiling > limit:
            return None
        db.execute(
            "INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,NULL)", (*call, turn, ceiling)
        )
        return ()


def observations(
    path: Path, design: Design, model: str, arm: str
) -> Iterator[Observation]:
    """Read a complete model and wording, keeping first replies for inspection."""
    with closing(sqlite3.connect(path)) as db:
        check(db, design.key)
        for i, h in enumerate(design.households):
            replies = db.execute(
                """SELECT repeat, turn, raw FROM calls
                WHERE model=? AND household=? AND arm=? ORDER BY repeat, turn""",
                (model, i, arm),
            ).fetchall()
            expected = [(r, t) for r in range(design.repeats) for t in (1, 2)]
            if (
                h.taxable is None
                or [(r, t) for r, t, _ in replies] != expected
                or any(raw is None for _, _, raw in replies)
            ):
                raise ValueError("Incomplete household")
            yield Observation(
                float(h.weight),
                design.measure.change(h.taxable),
                tuple(raw for _, t, raw in replies if t == 2),
                h.band,
                tuple(raw for _, t, raw in replies if t == 1),
            )


def clarifications(rows: Sequence[Observation]) -> list[str]:
    """Show first replies flagged by the proxy. len() gives the raw count."""
    return [raw for row in rows for raw in row.first if "?" in raw]


def unread(rows: Sequence[Observation]) -> list[str]:
    """Show second replies that a person has to read."""
    return [raw for row in rows for raw in row.replies if parse(raw) == "invalid"]


def collisions(rows: Sequence[Household]) -> tuple[int, int, float, float]:
    """Count short prompts, and those whose households have different true votes.

    Return prompts, mixed prompts, the weighted share of returns under a mixed
    prompt, and the least share that one answer per prompt must get wrong.
    """
    groups: dict[str, list[Fraction]] = {}
    for h in rows:
        prompt = questions(h, AMENDMENT.title, BOOKLET)["short"]
        gains = AMENDMENT.change(h.taxable or 0) < 0
        groups.setdefault(prompt, [Fraction(0), Fraction(0)])[gains] += h.weight
    total = sum(h.weight for h in rows)
    mixed = [pair for pair in groups.values() if all(pair)]
    affected, wrong = sum(map(sum, mixed)), sum(map(min, mixed))
    return len(groups), len(mixed), float(affected / total), float(wrong / total)


def count(
    calls: Iterable[Call],
    tokens: Callable[[str], int],
) -> dict[str, tuple[int, int]]:
    counts: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    for call in calls:
        counts[call.arm] += 1
        totals[call.arm] += tokens(call.prompt)
    return {arm: (n, totals[arm]) for arm, n in counts.items()}


def compare(rows: Sequence[Household]) -> None:
    """Print aggregate checks on the full design, without fitting to outcomes."""
    floors = [15000, 30000, 40000, 50000, 70000, 100000, 150000, 500000, 1000000]
    booklet = [-1, -39, -109, -162, -194, -228, -283, -325, -284, 26085]
    print("AGI floor | sample tax change | Table 3")
    for i, target in enumerate(booklet):
        group = [h for h in rows if sum(h.agi >= floor for floor in floors) == i]
        total = sum(h.weight for h in group)
        mean = sum(
            float(h.weight / total) * float(AMENDMENT.change(h.taxable or 0))
            for h in group
        )
        print(f"{floors[i - 1] if i else 'all below'} | {mean:.2f} | {target}")
    print("AGI floor | sample taxable | IRS taxable / returns | IRS share")
    for i, band in enumerate(BANDS):
        group = [h for h in rows if h.band == i]
        share = sum(h.weight for h in group if h.taxable) / sum(h.weight for h in group)
        print(
            f"{band.floor} | {share:.2%} | {band.taxable} / {band.total} | "
            f"{band.taxable / band.total:.2%}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.parse_args()

    def tokens(s: str) -> int:
        return len(re.findall(r"\w+|[^\w\s]", s))

    models = [f"model-{i}" for i in range(5)]
    compare(sample())
    prompts, mixed, affected, wrong = collisions(sample())
    print(f"Short wording: {prompts} prompts, {mixed} with different true votes")
    print(f"{affected:.1%} of returns affected, at least {wrong:.1%} must be wrong")
    print("Word/punctuation input tokens with replay, excluding replies and framing")
    for size, repeats in [(60, 1), (500, 1)]:
        print(f"5 models, {size} households, {repeats} repeat(s)")
        design = Design(tuple(sample(size)), tuple(models), repeats)
        for arm, (n, total) in count(design.calls(), tokens).items():
            inputs = 2 * total + n * tokens(FORMAT)
            print(f"{arm}: {2 * n} calls, {inputs} tokens")


if __name__ == "__main__":
    main()

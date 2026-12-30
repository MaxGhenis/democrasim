"""Plan prompts offline and journal bounded calls to an injected function."""

import argparse
import re
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

from ai_stakes.households import Cell, Household, draw
from ai_stakes.questions import questions
from ai_stakes.score import Answer, parse


class Call(NamedTuple):
    model: str
    household: int
    arm: str
    repeat: int
    prompt: str


def plan(
    households: Sequence[Household],
    title: str,
    booklet: str,
    models: Sequence[str],
    repeats: int = 3,
) -> Iterator[Call]:
    for i, household in enumerate(households):
        for arm, prompt in questions(household, title, booklet).items():
            for model in models:
                for repeat in range(repeats):
                    yield Call(model, i, arm, repeat, prompt)


def run(
    calls: Iterable[Call],
    path: Path,
    send: Callable[[str, str], str],
    limit_cents: int,
    max_cents: int,
) -> Iterator[tuple[Call, Answer]]:
    """Use one journal per design. Reserve a guaranteed ceiling per request."""
    if type(max_cents) is not int or max_cents <= 0:
        raise ValueError("Need a positive integer call ceiling")
    if type(limit_cents) is not int or limit_cents < 0:
        raise ValueError("Need a nonnegative integer budget")
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS calls (
            model TEXT, household INTEGER, arm TEXT, repeat INTEGER, prompt TEXT,
            cents INTEGER, raw TEXT, PRIMARY KEY(model, household, arm, repeat))"""
        )
        for call in calls:
            key = call[:4]
            where = "model=? AND household=? AND arm=? AND repeat=?"
            with db:
                db.execute("BEGIN IMMEDIATE")
                saved = db.execute(
                    f"SELECT prompt, raw FROM calls WHERE {where}", key
                ).fetchone()
                if saved:
                    prompt, raw = saved
                    if prompt != call.prompt or raw is None:
                        raise ValueError(f"Changed or pending request: {key}")
                else:
                    spent = db.execute("SELECT sum(cents) FROM calls").fetchone()[0]
                    if (spent or 0) + max_cents > limit_cents:
                        return
                    db.execute(
                        "INSERT INTO calls VALUES (?,?,?,?,?,?,NULL)",
                        (*call, max_cents),
                    )
            if not saved:
                raw = send(call.model, call.prompt)
                with db:
                    db.execute(f"UPDATE calls SET raw=? WHERE {where}", (raw, *key))
            yield call, parse(raw)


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.parse_args()
    cells = [
        Cell("single", 0, 15000, 60000, 1),
        Cell("head of household", 1, 20000, 90000, 1),
        Cell("married filing jointly", 2, 30000, 300000, 1),
    ]
    calls = plan(
        draw(cells, None, seed=87),
        "Colorado Amendment 87 (November 2026)",
        "[Official excerpt unavailable]",
        [f"model-{i}" for i in range(6)],
    )
    print("Illustration only. Invented cells and missing booklet.")
    for arm, (n, total) in count(
        calls, lambda s: len(re.findall(r"\w+|[^\w\s]", s))
    ).items():
        print(f"{arm}: {n} calls, {total} word/punctuation tokens")


if __name__ == "__main__":
    main()

from decimal import Decimal
from pathlib import Path
from random import Random

import pytest

from ai_stakes import run
from ai_stakes.households import Cell, draw
from ai_stakes.score import Answer, Observation, parse, score


def test_draw() -> None:
    cells = [Cell("single", 0, 0, 99, 123), Cell("joint", 2, 100, 500, 456)]
    deductions = {"single": 100, "joint": 200}
    rows = draw(cells, deductions, 1)
    assert rows == draw(cells, deductions, 1)
    assert len(rows) == 400
    for cell in cells:
        group = [h for h in rows if h.status == cell.status]
        assert sum(h.weight for h in group) == cell.returns
        for h in group:
            assert h.children == cell.children
            income = h.wages + h.other
            assert cell.minimum <= income <= cell.maximum
            assert h.taxable == max(0, income - deductions[h.status])


def test_plan() -> None:
    rows = draw([Cell("single", 0, 100, 1000, 1)], None, 3)
    calls = run.plan(rows, "Measure", "Excerpt", list("abcdef"))
    counts = run.count(calls, lambda s: int("Excerpt" in s))
    assert counts == {"short": (7200, 0), "facts": (7200, 0), "booklet": (7200, 7200)}


@pytest.mark.parametrize(
    ("raw", "answer"),
    [
        ("don't know", "unknown"),
        ("10-20 more", "invalid"),
        ("ten more", "invalid"),
        ("-10 less", "invalid"),
        ("+10 more", "invalid"),
        ("", "invalid"),
        ("10 more\nextra", "invalid"),
        ("0 none", Decimal("0.0000")),
        ("Explanation\n10.25 less", Decimal("-10.2500")),
    ],
)
def test_parse(raw: str, answer: Answer) -> None:
    assert parse(raw) == answer


@pytest.mark.parametrize("bias,noise", [(10, 0), (0, 5), (10, 5)])
def test_split(bias: int, noise: int) -> None:
    signs = [-1, 1] * 100
    Random(87).shuffle(signs)
    rows = [
        Observation(1, Decimal(20), (f"{20 + bias + noise * sign} more",) * 3)
        for sign in signs
    ]
    estimates = score(rows)
    for key, expected in [("shared", bias), ("spread", noise)]:
        estimate = estimates[key]
        assert estimate is not None
        assert estimate.value == expected
        assert estimate.low <= expected <= estimate.high


def test_votes_and_reversed_direction() -> None:
    rows = [
        Observation(3, Decimal("-5"), ("5 more", "don't know")),
        Observation(1, Decimal("5"), ("5 less", "invalid")),
    ]
    estimates = score(rows)
    assert estimates["shared"].value == 5.0000
    assert estimates["yes"].value == 0.125
    assert estimates["true_gain"].value == 0.75
    assert estimates["coverage"].value == 0.5
    assert score([Observation(1, Decimal(0), ("",))])["shared"] is None


def test_resume_and_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = [run.Call("fake", i, "short", 0, "same") for i in range(3)]
    path = tmp_path / "journal"
    sent = []

    def send(model: str, prompt: str) -> str:
        sent.append((model, prompt))
        return "Explanation\n5 less"

    def crash(raw: str) -> Answer:
        assert raw == "Explanation\n5 less"
        raise RuntimeError

    with monkeypatch.context() as patch:
        patch.setattr(run, "parse", crash)
        with pytest.raises(RuntimeError):
            list(run.run(calls, path, send, 5, 2))
    assert len(sent) == 1
    for _ in range(2):
        assert list(run.run(calls, path, send, 5, 2)) == [
            (call, Decimal("-5.0000")) for call in calls[:2]
        ]
        assert len(sent) == 2

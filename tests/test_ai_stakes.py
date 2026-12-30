from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from random import Random

import pytest

from ai_stakes import run
from ai_stakes.households import BANDS, DEDUCTIONS, Cell, draw, sample
from ai_stakes.measure import AMENDMENT
from ai_stakes.questions import BOOKLET, FORMAT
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
    design = run.Design(tuple(rows), tuple("abcdef"), 3, "Excerpt")
    counts = run.count(design.calls(), lambda s: int("Excerpt" in s))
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
        ("10.25 less", Decimal("-10.2500")),
        ("Explanation\n10.25 less", "invalid"),
        ("You would pay less, not\n$325 more.", "invalid"),
        ("Not\nless", "invalid"),
        ("$325 more\n$325 less", "invalid"),
        ("$100–\n$200 less", "invalid"),
        ("$325\nless", "invalid"),
        ("not less", "invalid"),
        ("$100 to $200 less", "invalid"),
        ("$325 less than $1,000 more", "invalid"),
        ("325 less taxable income", "invalid"),
        ("\n$325 less\n", Decimal(-325)),
        ("**$250** less", Decimal(-250)),
        ("$ 325  less", Decimal(-325)),
        ("$325 less per year.", Decimal(-325)),
        ("$325 less in state income tax a year", Decimal(-325)),
        ("less tax", "less"),
        ("$0.00", Decimal(0)),
        ("No change.", Decimal(0)),
        ("I’m not sure", "unknown"),
        ("$325 less", Decimal(-325)),
        ("**$1,175 more.**", Decimal(1175)),
        ("1,17 more", "invalid"),
        ("about 250 less", "invalid"),
        ("0 less", "invalid"),
        ("None.", Decimal(0)),
        ("I don’t know.", "unknown"),
        ("Less.", "less"),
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
        return "5 less"

    def crash(raw: str) -> Answer:
        assert raw == "5 less"
        raise RuntimeError

    with monkeypatch.context() as patch:
        patch.setattr(run, "parse", crash)
        with pytest.raises(RuntimeError):
            list(run.run(calls, "key", path, send, 5, 2))
    assert len(sent) == 1
    for _ in range(2):
        assert list(run.run(calls, "key", path, send, 5, 2)) == [
            (call, Decimal("-5.0000")) for call in calls[:2]
        ]
        assert len(sent) == 2


@pytest.mark.parametrize(
    "income,change",
    [
        (25000, "-175.0000"),
        (62500, "-250.0000"),
        (125000, "-325.0000"),
        (300000, "-325.0000"),
        (550000, "1175.0000"),
        (625000, "3425.0000"),
        (875000, "11550.0000"),
        (2000000, "55925.0000"),
    ],
)
def test_table_two(income: int, change: str) -> None:
    assert AMENDMENT.change(income) == Decimal(change)


@pytest.mark.parametrize(
    "edge,change,left,right",
    [
        (25000, "-175.0000", "-0.0070", "-0.0020"),
        (100000, "-325.0000", "-0.0020", "0.0000"),
        (500000, "-325.0000", "0.0000", "0.0300"),
        (750000, "7175.0000", "0.0300", "0.0350"),
        (1000000, "15925.0000", "0.0350", "0.0400"),
    ],
)
def test_edge(edge: int, change: str, left: str, right: str) -> None:
    cent = Decimal("0.01")
    assert AMENDMENT.change(edge - cent) == Decimal(change) - cent * Decimal(left)
    assert AMENDMENT.change(edge) == Decimal(change)
    assert AMENDMENT.change(edge + cent) == Decimal(change) + cent * Decimal(right)


def test_crossover_and_home() -> None:
    assert AMENDMENT.change(510833) == Decimal("-0.0100")
    assert AMENDMENT.change(510834) == Decimal("0.0200")
    assert AMENDMENT.change(550000, main_home=50000) == Decimal("-325.0000")


def test_weighted_cells() -> None:
    rows = sample()
    assert len(rows) == 500
    assert sum(h.weight for h in rows) == 3011540
    for i, band in enumerate(BANDS):
        group = [h for h in rows if h.band == i]
        for status, n in zip(DEDUCTIONS, band[2:5], strict=True):
            assert sum(h.weight for h in group if h.status == status) == n
        mean = sum(h.weight * h.agi for h in group) / sum(h.weight for h in group)
        assert abs(mean / band.mean - 1) <= 0.01
        for h in group:
            assert band.floor is None or h.agi >= band.floor
            assert i == 9 or h.agi < BANDS[i + 1].floor
            assert h.taxable == max(0, h.agi - DEDUCTIONS[h.status])


def test_vote_vs_dollars() -> None:
    gain = Observation(1, Decimal(-5), ("5 more",))
    loss = Observation(1, Decimal(20), ("10 more",))
    result = score([gain, loss], draws=100)
    assert result["shared"].value == 0.0000
    assert result["pp_no"].value == -50
    assert result["wrong_gainers"].value == 1
    assert result["wrong_losers"].value == 0
    large = score([Observation(1, Decimal(20), ("10020 more",))], draws=10)
    assert large["shared"].value == 10000.0000
    assert large["pp_no"].value == 0
    correct = score(
        [
            Observation(1, Decimal(-5), ("5 less",)),
            Observation(1, Decimal(20), ("20 more",)),
            Observation(1, Decimal(0), ("0 none",)),
        ],
        draws=100,
    )
    for name, estimate in correct.items():
        if name.startswith(("pp_", "wrong")) or name in ("shared", "spread"):
            assert estimate.value == estimate.low == estimate.high == 0


def test_direction_without_amount() -> None:
    rows = [
        Observation(1, Decimal(-5), ("more",)),
        Observation(1, Decimal(0), ("none",)),
    ]
    result = score(rows, draws=20)
    assert result["pp_no"].value == result["pp_drop"].value == -50
    assert result["coverage"].value == 1
    assert result["wrong"].value == 0.5
    assert result["shared"].value == 0


def test_reach_of_the_measure() -> None:
    """A fifth of returns have no stake, so mistakes can also raise the yes vote."""

    def move(reply: str) -> float:
        rows = [
            Observation(float(h.weight), AMENDMENT.change(h.taxable or 0), (reply,))
            for h in sample()
        ]
        return score(rows, draws=2)["pp_no"].value

    assert round(move("less"), 1) == 21.6
    assert round(move("more"), 1) == -78.4


@pytest.mark.parametrize("missing", ["don't know", "unreadable"])
def test_missing(missing: str) -> None:
    rows = [
        Observation(3, Decimal(-5), ("5 more", missing)),
        Observation(1, Decimal(0), ("5 less", missing), band=1),
    ]
    result = score(rows, draws=100)
    assert result["pp_no"].value == -62.5
    assert result["pp_yes"].value == -12.5
    assert result["pp_drop"].value == -50
    assert result["wrong_band_1"].value == 1
    assert result["wrong_unaffected"].value == 1
    assert score([Observation(1, Decimal(0), (missing,))], draws=5)["pp_drop"] is None


def test_two_turn_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    design = run.Design(tuple(sample()[:1]), ("fake",), 1)
    calls = list(design.calls())
    assert all(FORMAT not in c.prompt and c.followup == FORMAT for c in calls)
    assert calls[2].prompt.startswith(calls[1].prompt)
    assert calls[2].prompt.endswith(BOOKLET)
    path = tmp_path / "journal"
    sent = []

    def send(model: str, prompt: str | tuple[str, str, str]) -> str:
        sent.append(prompt)
        return "What status?" if isinstance(prompt, str) else "0 none"

    original = run.store

    def interrupt(
        db: run.sqlite3.Connection, call: run.Call, turn: int, raw: str
    ) -> None:
        original(db, call, turn, raw)
        raise RuntimeError

    with monkeypatch.context() as patch:
        patch.setattr(run, "store", interrupt)
        with pytest.raises(RuntimeError):
            list(run.run(calls, design.key, path, send, 14, 7))
    assert list(run.run(calls, design.key, path, send, 13, 7)) == []
    assert list(run.run(calls, design.key, path, send, 14, 7)) == [
        (calls[0], Decimal("0.0000"))
    ]
    assert sent == [calls[0].prompt, (calls[0].prompt, "What status?", FORMAT)]
    rows = list(run.observations(path, design, "fake", "short"))
    assert rows[0].first == ("What status?",)
    assert score(rows, draws=5)["clarification_proxy"].value == 1


def test_pending(tmp_path: Path) -> None:
    calls = [run.Call("fake", 1, "facts", 0, "question", FORMAT)]

    def fail(model: str, prompt: str | tuple[str, str, str]) -> str:
        raise RuntimeError

    with pytest.raises(RuntimeError):
        list(run.run(calls, "key", tmp_path / "journal", fail, 20, 1))
    with pytest.raises(ValueError, match="pending"):
        list(run.run(calls, "key", tmp_path / "journal", fail, 20, 1))


def test_bootstrap_keeps_pairs() -> None:
    rows = [
        Observation(1, Decimal(-1), ("1 more", "1 less"), first=("Which year?", "")),
        Observation(1, Decimal(1), ("don't know", "invalid"), first=("", "")),
    ]
    assert run.clarifications(rows) == ["Which year?"]
    estimate = score(rows, draws=100)["pp_drop"]
    assert estimate.low == estimate.value == estimate.high == -50


def test_journal_keeps_its_design(tmp_path: Path) -> None:
    rows = tuple(sample())
    design = run.Design((rows[60], rows[400]), ("fake",), 1)
    calls = list(design.calls())
    path = tmp_path / "journal"

    def send(model: str, prompt: str | tuple[str, str, str]) -> str:
        return "5 less"

    assert len(list(run.run(calls, design.key, path, send, 12, 1))) == 6
    assert len(list(run.observations(path, design, "fake", "facts"))) == 2
    for other in (
        replace(design, households=design.households[::-1]),
        replace(design, repeats=2),
        replace(design, booklet="Other"),
        replace(design, measure=replace(design.measure, first_year=2028)),
        replace(design, households=(replace(rows[60], weight=Fraction(1)), rows[400])),
    ):
        with pytest.raises(ValueError, match="another design"):
            list(run.observations(path, other, "fake", "facts"))
        with pytest.raises(ValueError, match="another design"):
            list(run.run(calls, other.key, path, send, 12, 1))


def test_unknown_and_invalid_apart() -> None:
    rows = [
        Observation(1, Decimal(-5), ("don't know", "5 less")),
        Observation(1, Decimal(-5), ("5 less, I think", "5 less")),
    ]
    result = score(rows, draws=20)
    assert result["unknown"].value == result["invalid"].value == 0.25
    assert result["coverage"].value == 0.5
    assert run.unread(rows) == ["5 less, I think"]


def test_short_wording_hides_the_answer() -> None:
    prompts, mixed, affected, wrong = run.collisions(sample())
    assert (prompts, mixed) == (108, 11)
    assert round(100 * affected, 1) == 13.7
    assert round(100 * wrong, 1) == 3.0

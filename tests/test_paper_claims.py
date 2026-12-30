"""The sentences in docs/paper that new data could make false.

The paper reads its numbers from the results files, so they can't drift.
Its words can: each test names the claim it protects. If a rebuild of the
data breaks one, rewrite that passage.
"""

import json
import sys
from pathlib import Path

import pytest

from democrasim.swing import finite_electorate_shared_sd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SWING = json.loads((ROOT / "docs/results/swing/swing.json").read_text())["results"]
RACES = json.loads((ROOT / "docs/results/swing/competition.json").read_text())[
    "results"
]
MODES = ("per_capita", "proportional")


def test_the_paper_prints_the_committed_results():
    from paper_numbers import build

    assert (ROOT / "docs/paper/numbers.tex").read_text() == build()
    figure = (ROOT / "docs/paper/figures/swing_error.png").read_bytes()
    assert figure == (ROOT / "docs/results/swing/swing_error.png").read_bytes()


def test_the_abstract_fits_arxiv():
    from paper_abstract import abstract

    assert abstract().startswith("Voters misjudge")
    assert abstract().endswith("on these curves.")


@pytest.mark.parametrize("mode", MODES)
def test_private_errors_never_change_the_result(mode):
    for reform in SWING[mode].values():
        signs = {value > 0 for value in reform["swing_error"].values()}
        assert len(signs) == 1


def test_the_credit_raises_welfare_only_when_shared_by_income():
    assert SWING["per_capita"]["credit"]["ede_change"]["1.0"] < 0
    shared_by_income = SWING["proportional"]["credit"]["ede_change"]
    assert all(shared_by_income[eta] > 0 for eta in ("0.5", "1.0", "1.5"))
    assert shared_by_income["2.0"] < 0
    for mode in MODES:
        assert SWING[mode]["credit"]["share_losing"] > 0.75


def test_small_errors_raise_the_rate_cut_and_large_ones_lower_it():
    swing = SWING["per_capita"]["rate_cap"]["swing_error"]
    assert swing["0"] < swing["300"] > swing["10000"]
    credit = SWING["proportional"]["credit"]["swing_error"]
    assert credit["0"] > credit["1000"] > credit["3000"] > credit["10000"]


@pytest.mark.parametrize("mode", MODES)
def test_a_predictable_race_enacts_current_law(mode):
    for cell in RACES[mode]:
        if cell["shared_sd"] == 0:
            assert cell["equilibria"]
            assert cell["n_equilibria"] == len(cell["equilibria"])
            for e in cell["equilibria"]:
                winner = "platform_1" if e["p_win_1"] > 0.5 else "platform_2"
                assert e[winner] == [0.0, 0.0]


@pytest.mark.parametrize("mode", MODES)
def test_an_uncertain_race_offers_at_least_half_of_each_reform(mode):
    for cell in RACES[mode]:
        if cell["shared_sd"] == 200 and cell["private_sd"] in (0, 3_000):
            (e,) = cell["equilibria"]
            assert e["platform_1"][0] >= 0.5 and e["platform_1"][1] == 0
            assert e["platform_2"][1] >= 0.5 and e["platform_2"][0] == 0


def test_some_smaller_shared_errors_leave_no_stable_pair():
    assert any(cell["n_equilibria"] == 0 for mode in MODES for cell in RACES[mode])


def test_chance_in_a_national_electorate_is_worth_31_cents():
    assert finite_electorate_shared_sd(3_000, 150_000_000) == pytest.approx(
        0.31, abs=0.005
    )

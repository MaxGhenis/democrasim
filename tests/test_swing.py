"""Properties of the swing error that hold for every electorate."""

import numpy as np
import pytest

from democrasim.swing import (
    finite_electorate_shared_sd,
    passing_probability,
    swing_error,
    vote_share,
)


def _electorate(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Skewed stakes: many small losses, a few large gains."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(50, 400))
    margins = np.where(
        rng.random(n) < rng.uniform(0.05, 0.9),
        rng.lognormal(6, 1.5, n),
        -rng.lognormal(4, 1, n),
    )
    return margins, rng.uniform(0.1, 10, n)


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("private_sd", [1.0, 100.0, 5_000.0])
def test_swing_error_brings_the_vote_to_half(seed, private_sd):
    margins, weights = _electorate(seed)
    swing = swing_error(margins, weights, private_sd)
    assert vote_share(margins, weights, private_sd, swing - 0.05) < 0.5
    assert vote_share(margins, weights, private_sd, swing + 0.05) > 0.5


@pytest.mark.parametrize("seed", range(20))
def test_limits_are_the_median_and_the_mean(seed):
    margins, weights = _electorate(seed)
    order = np.argsort(margins)
    below = np.cumsum(weights[order]) < weights.sum() / 2
    median = margins[order][below.sum()]
    mean = np.average(margins, weights=weights)
    scale = np.abs(margins).max()
    assert swing_error(margins, weights, 0.0) == -median
    assert swing_error(margins, weights, 3_000 * scale) == pytest.approx(
        -mean, abs=1e-3 * scale**0.5 + 0.02
    )


@pytest.mark.parametrize("seed", range(10))
def test_shifts_scales_and_mirrors(seed):
    margins, weights = _electorate(seed)
    base = swing_error(margins, weights, 300.0)
    assert swing_error(margins + 40, weights, 300.0) == pytest.approx(
        base - 40, abs=0.02
    )
    assert swing_error(margins * 2, weights, 600.0) == pytest.approx(2 * base, abs=0.03)
    assert swing_error(-margins, weights, 300.0) == pytest.approx(-base, abs=0.02)
    assert swing_error(margins, weights * 7, 300.0) == pytest.approx(base, abs=1e-5)


def test_equal_stakes_leave_no_role_for_private_errors():
    margins, weights = np.full(9, -25.0), np.ones(9)
    for private_sd in (0.0, 10.0, 1e6):
        assert swing_error(margins, weights, private_sd) == 25.0


def test_error_in_proportion_to_the_stake_never_changes_the_winner():
    """If each voter's error scales with their own stake, every gainer votes
    yes with one probability and every loser with its complement, so the
    count of gainers and losers decides at any error size."""
    margins, weights = _electorate(3)
    gainers = weights[margins > 0].sum() / weights.sum()
    for multiple in (0.1, 1.0, 50.0):
        from democrasim.perception import _phi

        share = weights @ _phi(margins / (multiple * np.abs(margins))) / weights.sum()
        assert (share > 0.5) == (gainers > 0.5)


@pytest.mark.parametrize("shared_sd", [5.0, 50.0])
def test_passing_probability_matches_simulated_elections(shared_sd):
    margins, weights = _electorate(5)
    margins = margins - np.average(margins, weights=weights)
    swing = swing_error(margins, weights, 400.0)
    draws = np.random.default_rng(1).normal(0, shared_sd, 4_000)
    wins = np.mean([vote_share(margins, weights, 400.0, s) > 0.5 for s in draws])
    assert passing_probability(swing, shared_sd) == pytest.approx(wins, abs=0.03)


def test_passing_probability_edges():
    assert passing_probability(-1.0, 0.0) == 1.0
    assert passing_probability(1.0, 0.0) == 0.0
    assert passing_probability(0.0, 0.0) == 0.5
    assert passing_probability(0.0, 10.0) == 0.5


def test_sampling_noise_in_dollars_matches_simulation():
    """Sampling n voters spreads the swing error by the stated dollars."""
    private_sd, n = 2_000.0, 2_500
    rng = np.random.default_rng(2)
    shares = rng.binomial(n, 0.5, 20_000) / n
    dollars = (shares - 0.5).std() * private_sd * np.sqrt(2 * np.pi)
    assert finite_electorate_shared_sd(private_sd, n) == pytest.approx(
        dollars, rel=0.02
    )


@pytest.mark.parametrize("bad", [-1.0])
def test_negative_spreads_are_refused(bad):
    margins, weights = _electorate(0)
    with pytest.raises(ValueError, match="private_sd"):
        swing_error(margins, weights, bad)
    with pytest.raises(ValueError, match="shared_sd"):
        passing_probability(1.0, bad)


def test_huge_stakes_still_finish():
    swing = swing_error(np.array([-3e12, 1e12, 2e12]), np.ones(3), 1e9)
    assert swing == pytest.approx(-1e12, rel=1e-6)

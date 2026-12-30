"""Races between two platforms under shared and private errors."""

import numpy as np
import pytest

from democrasim.competition import (
    direction_swings,
    equilibria,
    platform_grid,
    win_matrix,
)
from democrasim.swing import swing_error

POINTS = 5


def _voters(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = 300
    stakes = np.column_stack(
        [
            np.where(rng.random(n) < 0.25, 900.0, -200.0) + rng.normal(0, 60, n),
            np.where(rng.random(n) < 0.05, 6_000.0, -250.0) + rng.normal(0, 60, n),
        ]
    )
    return np.round(stakes), rng.uniform(0.5, 2, n)


@pytest.mark.parametrize("private_sd", [0.0, 200.0, 3_000.0])
def test_direction_swings_equal_the_single_reform_calculation(private_sd):
    stakes, weights = _voters()
    swings = direction_swings(stakes, weights, POINTS, private_sd)
    for (x, y), swing in swings.items():
        unit = np.array([x, y]) / np.hypot(x, y)
        direct = swing_error(stakes @ unit, weights, private_sd)
        assert swing == pytest.approx(direct, abs=0.01)


def test_win_probabilities_match_simulated_shared_errors():
    """Simulate the two shared errors reform by reform and count votes."""
    stakes, weights = _voters(1)
    private_sd, shared_sd = 400.0, 150.0
    swings = direction_swings(stakes, weights, POINTS, private_sd)
    p_win = win_matrix(swings, POINTS, shared_sd)
    assert np.allclose(p_win + p_win.T, 1.0)
    grid = platform_grid(POINTS)
    rng = np.random.default_rng(3)
    from democrasim.perception import _phi

    shocks = rng.normal(0, shared_sd, (2_000, 2))
    for i, j in [(20, 0), (3, 12), (24, 5), (4, 20)]:
        gap = grid[i] - grid[j]
        margins = stakes @ gap
        sd = private_sd * np.hypot(*gap)
        half = weights.sum() / 2
        wins = np.mean(
            [weights @ _phi((margins + s @ gap) / sd) > half for s in shocks]
        )
        assert p_win[i, j] == pytest.approx(wins, abs=0.04)


def _values(row: np.ndarray) -> np.ndarray:
    return platform_grid(POINTS) @ row


def test_no_candidate_gains_by_moving():
    stakes, weights = _voters(2)
    swings = direction_swings(stakes, weights, POINTS, 500.0)
    p_win = win_matrix(swings, POINTS, 200.0)
    v1, v2 = _values(np.array([900.0, -250.0])), _values(np.array([-200.0, 6_000.0]))
    found = equilibria(p_win, v1, v2, POINTS)
    assert found
    grid = [tuple(p) for p in platform_grid(POINTS)]
    for e in found:
        i, j = grid.index(e.platform_1), grid.index(e.platform_2)

        def worth(a, b, v):
            return p_win[a, b] * v[a] + (1 - p_win[a, b]) * v[b]

        for k in range(POINTS**2):
            assert worth(k, j, v1) <= worth(i, j, v1) + 1e-6
            assert worth(i, k, v2) <= worth(i, j, v2) + 1e-6


def test_a_predictable_race_keeps_current_law_when_most_voters_lose():
    stakes, weights = _voters(4)
    swings = direction_swings(stakes, weights, POINTS, 0.0)
    p_win = win_matrix(swings, POINTS, 0.0)
    v1, v2 = _values(np.array([900.0, -250.0])), _values(np.array([-200.0, 6_000.0]))
    found = equilibria(p_win, v1, v2, POINTS)
    enacted = {e.platform_1 if e.p_win_1 == 1 else e.platform_2 for e in found}
    assert enacted == {(0.0, 0.0)}

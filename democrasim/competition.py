"""Two candidates choose reforms when a shared error clouds the result.

A platform is a pair of intensities on two reforms, each paid for. A voter
misjudges each reform by a private error and the whole electorate by a
shared one, and both scale with the reform's intensity: whoever overrates a
reform by $100 overrates half of it by $50. Two platforms therefore differ
along a direction, and only that direction decides the race. A race between
platforms ``x`` and ``y`` has the swing error of the unit reform ``(x - y) /
|x - y|``, so one swing error per direction prices every pair of platforms.

The electorate is large: private errors average out, and the shared error
alone makes the result uncertain.
"""

from collections.abc import Callable
from dataclasses import dataclass
from math import gcd

import numpy as np

from democrasim.electorate import FloatArray
from democrasim.perception import _phi
from democrasim.swing import median_stake


@dataclass(frozen=True)
class PlatformEquilibrium:
    platform_1: tuple[float, float]
    platform_2: tuple[float, float]
    p_win_1: float


def platform_grid(points: int) -> FloatArray:
    """All platforms, one row each: intensities on the two reforms."""
    grid = np.linspace(0.0, 1.0, points)
    return np.array([(a, b) for a in grid for b in grid])


def direction_swings(
    stakes: FloatArray, weights: FloatArray, points: int, private_sd: float
) -> dict[tuple[int, int], float]:
    """Swing error of the unit reform along every direction on the grid.

    ``stakes`` is ``(voters, 2)``, rounded to dollars and merged here, which
    moves a swing error by at most $0.71. Opposite directions mirror.
    """
    cloud, inverse = np.unique(np.round(stakes), axis=0, return_inverse=True)
    mass = np.bincount(inverse.ravel(), weights=weights)
    mass = mass / mass.sum()
    steps = range(1 - points, points)
    halves = {
        (x // gcd(x, y), y // gcd(x, y))
        for x in steps
        for y in steps
        if (x, y) > (0, 0)
    }
    swings = {}
    for x, y in halves:
        margins = cloud @ (np.array([x, y]) / np.hypot(x, y))
        if private_sd == 0:
            swing = -median_stake(margins, mass)
        else:
            low, high = -float(margins.max()), -float(margins.min())
            # Secant steps inside a shrinking bracket: the share is smooth.
            swing = float(np.clip(-(mass @ margins), low, high))
            for _ in range(60):
                z = (margins + swing) / private_sd
                gap = float(mass @ _phi(z)) - 0.5
                low, high = (swing, high) if gap < 0 else (low, swing)
                slope = float(mass @ np.exp(-z * z / 2)) / (
                    private_sd * np.sqrt(2 * np.pi)
                )
                step = gap / slope if slope > 0 else np.inf
                if abs(step) < 1e-4:
                    break
                newton = swing - step
                swing = newton if low < newton < high else (low + high) / 2
        swings[x, y], swings[-x, -y] = swing, -swing
    return swings


def win_matrix(
    swings: dict[tuple[int, int], float], points: int, shared_sd: float
) -> FloatArray:
    """P(the row platform beats the column platform). Same platform: 1/2."""
    offset = points - 1
    table = np.full((2 * points - 1, 2 * points - 1), 0.5)
    for x in range(-offset, points):
        for y in range(-offset, points):
            if x or y:
                k = gcd(x, y)
                swing = swings[x // k, y // k]
                if shared_sd > 0:
                    table[x + offset, y + offset] = _phi(np.array(-swing / shared_sd))
                else:
                    table[x + offset, y + offset] = 0.5 - 0.5 * np.sign(swing)
    a, b = np.divmod(np.arange(points**2), points)
    return table[a[:, None] - a + offset, b[:, None] - b + offset]


def equilibria(
    p_win: FloatArray, value_1: FloatArray, value_2: FloatArray, points: int
) -> list[PlatformEquilibrium]:
    """Every pair of platforms from which neither candidate gains by moving.

    ``value_1`` and ``value_2`` are what each enacted platform is worth to
    each candidate. Nobody values office itself.
    """
    payoff_1 = p_win * value_1[:, None] + (1 - p_win) * value_1[None, :]
    payoff_2 = p_win * value_2[:, None] + (1 - p_win) * value_2[None, :]
    best = (payoff_1 >= payoff_1.max(axis=0) - 1e-9) & (
        payoff_2 >= payoff_2.max(axis=1)[:, None] - 1e-9
    )
    grid = platform_grid(points)
    return [
        PlatformEquilibrium(
            (float(grid[i, 0]), float(grid[i, 1])),
            (float(grid[j, 0]), float(grid[j, 1])),
            float(p_win[i, j]),
        )
        for i, j in np.argwhere(best)
    ]


def platform_values(points: int, value: Callable[[float, float], float]) -> FloatArray:
    return np.array([value(a, b) for a, b in platform_grid(points)])

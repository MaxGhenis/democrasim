"""How large a shared error swings a vote, and how private errors change it.

A voter whose household gains ``m`` dollars from a reform, against current
law, votes for it when ``m + e + S > 0``. The private error ``e`` differs
from voter to voter with standard deviation ``private_sd``; the shared
error ``S`` is the same for everybody.

The *swing error* is the value of ``S`` at which exactly half the
electorate votes for the reform. It solves ``E[F((m + S) / private_sd)] =
1/2`` over the electorate, with ``F`` the distribution of the private
error, and it has two limits:

- without private errors it is **minus the median stake**: the electorate
  counts how many households gain;
- as private errors grow it approaches **minus the mean stake**: the
  electorate adds up dollars.

The second limit follows from ``F(x) = 1/2 + F'(0) x + O(x**3)`` for any
symmetric, smooth ``F``: the linear term is all that survives, and it
vanishes where ``E[m] + S = 0``. Neither limit involves the number of
voters, so the swing error describes an electorate of any size.

In a large electorate private errors average out and only ``S`` is
uncertain, so a reform passes with probability
``P(S > swing error)``.
"""

from math import sqrt

import numpy as np

from democrasim.electorate import FloatArray
from democrasim.perception import _phi


def median_stake(margins: FloatArray, weights: FloatArray) -> float:
    """The stake of the voter at the middle of the electorate."""
    order = np.argsort(margins)
    reached = np.cumsum(weights[order])
    middle = np.searchsorted(reached, reached[-1] / 2.0)
    return float(margins[order][middle])


def _compress(margins: FloatArray, weights: FloatArray) -> tuple[FloatArray, ...]:
    """Merge equal cent-rounded stakes. Moves the swing error by <= $0.005."""
    values, inverse = np.unique(np.round(margins, 2), return_inverse=True)
    mass = np.bincount(inverse.ravel(), weights=weights)
    return values, mass / mass.sum()


def vote_share(
    margins: FloatArray,
    weights: FloatArray,
    private_sd: float,
    shared_error: float = 0.0,
) -> float:
    """Expected share for the reform. Exact indifference splits evenly."""
    shifted = np.asarray(margins, dtype=np.float64) + shared_error
    if private_sd > 0:
        support = _phi(shifted / private_sd)
    else:
        support = np.where(shifted > 0, 1.0, np.where(shifted < 0, 0.0, 0.5))
    return float(weights @ support / np.sum(weights))


def swing_error(
    margins: FloatArray,
    weights: FloatArray,
    private_sd: float,
    *,
    tolerance: float = 1e-6,
) -> float:
    """Shared error, in dollars, that brings the reform to half the vote.

    Positive: voters must overrate the reform by this much for it to pass.
    Negative: it passes unless they underrate it by this much.
    """
    if private_sd < 0:
        raise ValueError("private_sd must be >= 0")
    margins = np.asarray(margins, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if private_sd == 0:
        return -median_stake(margins, weights)
    values, mass = _compress(margins, weights)
    # The share rises strictly in the shared error, and every voter stands on
    # one side of half at the two ends of this bracket.
    low, high = -float(values[-1]), -float(values[0])
    if low == high:
        return low
    # Stakes in the billions can't be split finer than their own rounding.
    tolerance = max(tolerance, 4 * float(np.spacing(max(abs(low), abs(high)))))
    while high - low > tolerance:
        middle = (low + high) / 2.0
        if float(mass @ _phi((values + middle) / private_sd)) < 0.5:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def passing_probability(swing: float, shared_sd: float) -> float:
    """P(the reform wins) in a large electorate, for shared error N(0, sd²)."""
    if shared_sd < 0:
        raise ValueError("shared_sd must be >= 0")
    if shared_sd == 0:
        return 1.0 if swing < 0 else 0.0 if swing > 0 else 0.5
    return float(_phi(np.array([-swing / shared_sd]))[0])


def finite_electorate_shared_sd(private_sd: float, n_voters: int) -> float:
    """Shared-error size with the same effect as sampling ``n_voters``.

    Near an even vote and with large private errors, sampling moves the
    share by ``1 / (2 sqrt(n))`` and a shared dollar moves it by
    ``1 / (private_sd sqrt(2 pi))``; the ratio puts both in dollars. It
    shows how little of a national result chance alone can explain.
    """
    return private_sd * sqrt(2.0 * np.pi) / (2.0 * sqrt(n_voters))

"""Marginal schedules indexed by lower bound. Keep fractional cents."""

from dataclasses import dataclass
from decimal import Decimal

type Schedule = tuple[tuple[int, Decimal], ...]


def tax(income: Decimal, schedule: Schedule) -> Decimal:
    total = Decimal(0)
    for floor, rate in reversed(schedule):
        if income > floor:
            total += (income - floor) * rate
            income = Decimal(floor)
    return total


@dataclass(frozen=True)
class Measure:
    title: str
    first_year: int
    before: Schedule
    after: Schedule

    def change(self, taxable: Decimal | int, main_home: Decimal | int = 0) -> Decimal:
        """Main-home income stays on the old schedule and cancels."""
        ordinary = Decimal(taxable) - main_home
        return tax(ordinary, self.after) - tax(ordinary, self.before)


AMENDMENT = Measure(
    "Colorado Amendment 87 on the November 2026 ballot",
    2027,
    ((0, Decimal("0.044")),),
    (
        (0, Decimal("0.037")),
        (25_000, Decimal("0.042")),
        (100_000, Decimal("0.044")),
        (500_000, Decimal("0.074")),
        (750_000, Decimal("0.079")),
        (1_000_000, Decimal("0.084")),
    ),
)

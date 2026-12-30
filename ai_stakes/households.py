"""Draw invented filers within aggregate cells, preserving each cell total."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from random import Random


@dataclass(frozen=True)
class Cell:
    status: str
    children: int
    minimum: int
    maximum: int  # inclusive, with an explicit cap for open classes
    returns: int


@dataclass(frozen=True)
class Household:
    status: str
    children: int
    age: int
    wages: int
    other: int
    weight: Fraction
    taxable: int | None


def draw(
    cells: Sequence[Cell],
    deductions: Mapping[str, int] | None,
    seed: int,
    size: int = 400,
) -> list[Household]:
    if not cells or len(cells) > size or any(c.returns <= 0 for c in cells):
        raise ValueError("Need one or more draws per positive cell")
    rng = Random(seed)
    counts = [1] * len(cells)
    for _ in range(size - len(cells)):
        counts[max(range(len(cells)), key=lambda i: cells[i].returns / counts[i])] += 1
    rows = []
    for cell, count in zip(cells, counts, strict=True):
        for _ in range(count):
            income = rng.randint(cell.minimum, cell.maximum)
            other = rng.randint(0, income // 5)
            rows.append(
                Household(
                    cell.status,
                    cell.children,
                    rng.randint(25, 64),
                    income - other,
                    other,
                    Fraction(cell.returns, count),
                    None
                    if deductions is None
                    else max(0, income - deductions[cell.status]),
                )
            )
    return rows

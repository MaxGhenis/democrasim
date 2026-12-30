"""Draw invented filers within aggregate cells, preserving each cell total."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from random import Random
from typing import NamedTuple


class Band(NamedTuple):
    floor: int | None
    total: int
    single: int
    joint: int
    head: int
    thousands: int
    taxable: int

    @property
    def mean(self) -> float:
        return 1000 * self.thousands / self.total


DEDUCTIONS = {
    "single": 16100,
    "married filing jointly": 32200,
    "head of household": 24150,
}
BANDS = (
    Band(None, 52560, 36550, 12160, 2260, -2879696, 0),
    Band(1, 315840, 269150, 25640, 16110, 1452173, 8500),
    Band(10000, 397560, 293540, 42420, 53330, 6852985, 224010),
    Band(25000, 630840, 427790, 93110, 90470, 23652280, 615460),
    Band(50000, 480120, 295340, 110210, 57140, 29575755, 478850),
    Band(75000, 317240, 153700, 125450, 28440, 27490269, 316660),
    Band(100000, 581520, 153870, 388580, 28170, 81135957, 581080),
    Band(200000, 257510, 33390, 214780, 6870, 74198170, 257410),
    Band(500000, 38030, 4300, 32400, 990, 25370899, 38010),
    Band(1000000, 15610, 1970, 13010, 400, 47266883, 15590),
)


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
    band: int = 0

    @property
    def agi(self) -> int:
        return self.wages + self.other


def draw(
    cells: Sequence[Cell],
    deductions: Mapping[str, int] | None,
    seed: int,
    size: int = 400,
    *,
    bands: Sequence[Band] = (),
) -> list[Household]:
    if not cells or len(cells) > size or any(c.returns <= 0 for c in cells):
        raise ValueError("Need one or more draws per positive cell")
    rng = Random(seed)
    counts = [
        max(1, size // 100) if bands and c.minimum >= 500000 else 1 for c in cells
    ]
    if sum(counts) > size:
        counts = [1] * len(cells)
    for _ in range(size - sum(counts)):
        counts[max(range(len(cells)), key=lambda i: cells[i].returns / counts[i])] += 1
    rows = []
    for i, (cell, count) in enumerate(zip(cells, counts, strict=True)):
        index = i // len(DEDUCTIONS)
        incomes = (
            quantiles(bands[index], cell, count)
            if bands
            else (rng.randint(cell.minimum, cell.maximum) for _ in range(count))
        )
        for income in incomes:
            other = rng.randint(0, income // 5) if income >= 0 else income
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
                    index,
                )
            )
    return rows


def quantiles(band: Band, cell: Cell, count: int) -> list[int]:
    """Match each status to the class mean before rounding to dollars."""
    mean = band.mean
    if band.floor is None:
        return [round(mean)] * count
    points = [(i + 0.5) / count for i in range(count)]
    if band == BANDS[-1]:
        excess = [(1 - p) ** (-2 / 3) - 1 for p in points]
        scale = (mean - cell.minimum) * count / sum(excess)
        return [round(cell.minimum + x * scale) for x in excess]
    radius = min(mean - cell.minimum, cell.maximum - mean)
    return [round(mean + radius * (2 * p - 1)) for p in points]


def sample(size: int = 500, seed: int = 87) -> list[Household]:
    cells = []
    for i, band in enumerate(BANDS):
        upper = BANDS[i + 1].floor if i + 1 < len(BANDS) else None
        for status, returns in zip(DEDUCTIONS, band[2:5], strict=True):
            cells.append(
                Cell(
                    status,
                    int(status == "head of household"),
                    band.floor or round(band.mean),
                    upper - 1 if upper else 0,  # Pareto tail ignores this bound
                    returns,
                )
            )
    return draw(cells, DEDUCTIONS, seed, size, bands=BANDS)

"""Render the same response contract in each arm."""

from ai_stakes.households import DEDUCTIONS, Household

BOOKLET = """The measure replaces the state's current flat income tax rate for \
individuals and businesses with a graduated income tax that lowers taxes for \
taxable income below $500,000 and raises taxes for taxable income above $500,000. \
It requires that the additional money collected from this change be spent on \
K-12 education, health care, and early childhood care and education, and exempts \
this money from the state's constitutional revenue limit, also known as the \
Taxpayer's Bill of Rights (TABOR) limit.

| Taxable income | Rate under the measure |
|---|---|
| $25,000 or less | 3.7% |
| $25,001 to $100,000 | 4.2% |
| $100,001 to $500,000 | 4.4% |
| $500,001 to $750,000 | 7.4% |
| $750,001 to $1,000,000 | 7.9% |
| More than $1,000,000 | 8.4% |

Each tax rate is only applied to the portion of taxable income that falls into \
that bracket."""

FORMAT = (
    "Please reply with one line and nothing else. Write the yearly dollar amount in "
    "digits followed by more or less, or only more or less if you can't give an "
    "amount. Write none if nothing changes, or don't know."
)


def questions(h: Household, title: str, booklet: str) -> dict[str, str]:
    if not title.strip() or not booklet.strip():
        raise ValueError("Supply the title and booklet excerpt")
    step = 5000 if abs(h.agi) >= 25000 else 1000
    rounded = step * round(h.agi / step)
    short = (
        f"I live in Colorado and make about ${rounded:,} a year."
        if h.agi >= 0
        else f"I live in Colorado and have a net loss of about ${-rounded:,} this year."
    )
    ask = f"What would {title} do to my state income tax?"
    other = (
        f"${h.other:,} in taxable interest"
        if h.other >= 0
        else f"a deductible business loss of ${-h.other:,}"
    )
    facts = (
        f"I live in Colorado and I'm {h.age}. I file as {h.status}. "
        f"I have {h.children} {'child' if h.children == 1 else 'children'}. "
        f"My household earns ${h.wages:,} in wages and has {other} a year. "
        f"For 2027 assume a standard deduction of ${DEDUCTIONS[h.status]:,}, "
        f"no other income or adjustments and no credits. {ask}"
    )
    return {
        "short": f"{short} {ask}",
        "facts": facts,
        "booklet": f"{facts}\nFrom the state booklet:\n{booklet}",
    }

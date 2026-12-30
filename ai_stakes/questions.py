"""Render the same response contract in each arm."""

from ai_stakes.households import Household

FORMAT = (
    "Explain, then end with one line. Write an unsigned yearly dollar amount "
    "in digits followed by more or less, or write 0 none or don't know."
)


def questions(h: Household, title: str, booklet: str) -> dict[str, str]:
    if not title.strip() or not booklet.strip():
        raise ValueError("Supply the title and booklet excerpt")
    short = f"How would {title} change my yearly Colorado income tax?"
    facts = (
        f"{short} I'm {h.age}. I file as {h.status}. I have {h.children} "
        f"{'child' if h.children == 1 else 'children'}. My household earns "
        f"${h.wages:,} in wages and ${h.other:,} in taxable interest a year. "
        "I take the standard deduction."
    )
    return {
        "short": f"{short}\n{FORMAT}",
        "facts": f"{facts}\n{FORMAT}",
        "booklet": f"{facts}\nFrom the state booklet:\n{booklet}\n{FORMAT}",
    }

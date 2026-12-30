"""Print the paper's abstract as plain text, for the submission form.

Reads the tex rather than the PDF, so a page break can't cut it short, and
refuses an abstract longer than arXiv takes.
"""

import re
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "docs" / "paper"
ARXIV_LIMIT = 1_920


def abstract() -> str:
    numbers = dict(
        re.findall(
            r"\\csname N@(.+?)\\endcsname\{(.*)\}",
            (PAPER / "numbers.tex").read_text(),
        )
    )
    tex = (PAPER / "democrasim.tex").read_text()
    text = tex.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
    text = re.sub(r"\\N\{(.+?)\}", lambda m: numbers[m[1]], text)
    text = text.replace(r"\noindent", "").replace("{,}", ",").replace("$-$", "-")
    text = re.sub(r"\\([$%&])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    if "\\" in text or "{" in text:
        raise ValueError(f"untranslated TeX in the abstract: {text}")
    if len(text) > ARXIV_LIMIT:
        raise ValueError(f"{len(text)} characters; arXiv takes {ARXIV_LIMIT}")
    return text


if __name__ == "__main__":
    print(abstract())

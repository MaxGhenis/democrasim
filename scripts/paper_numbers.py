"""Turn docs/results/swing/ into the numbers and tables that the paper prints.

Writes docs/paper/numbers.tex and copies the figure. The paper takes every
result through ``\\N{key}``, and an unknown key stops the build. Run after
scripts/swing_experiments.py: uv run python scripts/paper_numbers.py
"""

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results" / "swing"
PAPER = ROOT / "docs" / "paper"
NAMES = {
    "credit": "Larger child credit",
    "rate_cap": "Lower top tax rates",
    "dividend": "Higher rates, money returned",
}
MODES = {"per_capita": "equally per adult", "proportional": "in proportion to income"}


def dollars(value: float) -> str:
    """Whole dollars; a true minus sign in front."""
    rounded = round(value)
    text = f"\\${abs(rounded):,}".replace(",", "{,}")
    return f"$-${text}" if rounded < 0 else text


def percent(value: float) -> str:
    return f"{100 * value:.0f}\\%"


def platform(pair: list[float]) -> str:
    credit, cut = pair
    if credit == cut == 0:
        return "current law"
    parts = [
        f"{100 * size:.0f}\\% {name}"
        for size, name in ((credit, "credit"), (cut, "rate cut"))
        if size > 0
    ]
    return " + ".join(parts)


def build() -> str:
    swing = json.loads((RESULTS / "swing.json").read_text())
    races = json.loads((RESULTS / "competition.json").read_text())
    numbers: dict[str, str] = {}
    for mode, reforms in swing["results"].items():
        for reform, r in reforms.items():
            key = f"{reform}.{mode}"
            numbers[f"{key}.gain"] = percent(r["share_gaining"])
            numbers[f"{key}.lose"] = percent(r["share_losing"])
            numbers[f"{key}.gains"] = dollars(r["median_gain_of_gainers"])
            for stat in ("median", "mean"):
                value = r[f"{stat}_stake"]
                numbers[f"{key}.{stat}"] = dollars(value)
                numbers[f"{key}.{stat}.abs"] = dollars(abs(value))
            for eta, value in r["ede_change"].items():
                numbers[f"{key}.ede.{eta}"] = dollars(value)
                numbers[f"{key}.ede.{eta}.abs"] = dollars(abs(value))
            for sd, value in r["swing_error"].items():
                numbers[f"{key}.swing.{sd}"] = dollars(value)
                numbers[f"{key}.swing.{sd}.abs"] = dollars(abs(value))
            for sd, value in r["own_share_only"]["swing_error"].items():
                numbers[f"{key}.own.{sd}"] = dollars(value)
                numbers[f"{key}.own.{sd}.abs"] = dollars(abs(value))
            for sd, value in r["vote_share"].items():
                numbers[f"{key}.share.{sd}"] = f"{100 * value:.1f}\\%"
            for shared, column in r["passing_probability"].items():
                for sd, value in column.items():
                    numbers[f"{key}.pass.{shared}.{sd}"] = percent(value)
    for reform, r in swing["results"]["per_capita"].items():
        numbers[f"{reform}.total"] = f"\\${abs(r['gross_total_bn']):,.0f}"
        numbers[f"{reform}.total1"] = f"\\${abs(r['gross_total_bn']):,.1f}"
    stamp = swing["provenance"]
    for package, version in stamp["engine_versions"].items():
        numbers[f"version.{package}"] = version
    numbers["dataset"] = stamp["dataset_build"].replace("_", "\\_")
    numbers["built"] = stamp["data_built_at"][:10]

    lines = [
        "% Written by scripts/paper_numbers.py. Do not edit.",
        "\\newcommand{\\N}[1]{\\ifcsname N@#1\\endcsname\\csname N@#1\\endcsname"
        "\\else\\errmessage{No number called #1}\\fi}",
    ]
    lines += [
        f"\\expandafter\\def\\csname N@{key}\\endcsname{{{value}}}"
        for key, value in numbers.items()
    ]

    rows = []
    for mode, reforms in swing["results"].items():
        rows.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{Shared {MODES[mode]}}}}} \\\\")
        for reform, r in reforms.items():
            rows.append(
                f"\\quad {NAMES[reform]} & {percent(r['share_gaining'])} & "
                f"{dollars(r['median_stake'])} & {dollars(r['mean_stake'])} & "
                f"{dollars(r['ede_change']['1.0'])} \\\\"
            )
    lines.append("\\newcommand{\\StakesTable}{%\n" + "\n".join(rows) + "}")

    shown = ("0", "300", "1000", "3000", "10000", "30000")
    rows = []
    for mode, reforms in swing["results"].items():
        rows.append(f"\\multicolumn{{7}}{{l}}{{\\emph{{Shared {MODES[mode]}}}}} \\\\")
        for reform, r in reforms.items():
            cells = " & ".join(dollars(r["swing_error"][sd]) for sd in shown)
            rows.append(f"\\quad {NAMES[reform]} & {cells} \\\\")
    lines.append("\\newcommand{\\SwingTable}{%\n" + "\n".join(rows) + "}")

    rows = []
    for mode, cells in races["results"].items():
        rows.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{Shared {MODES[mode]}}}}} \\\\")
        for cell in cells:
            if cell["private_sd"] not in (0.0, 3000.0) or cell["shared_sd"] not in (
                0.0,
                200.0,
            ):
                continue
            head = (
                f"\\quad {dollars(cell['shared_sd'])} & {dollars(cell['private_sd'])}"
            )
            if cell["shared_sd"] == 0:
                # Several pairs can be stable; all of them must enact current law.
                enacted = {
                    tuple(e["platform_1"] if e["p_win_1"] > 0.5 else e["platform_2"])
                    for e in cell["equilibria"]
                }
                if enacted != {(0.0, 0.0)}:
                    raise ValueError(f"predictable race enacts {enacted}")
                rows.append(
                    f"{head} & \\multicolumn{{3}}{{c}}{{current law wins}} \\\\"
                )
                continue
            if cell["n_equilibria"] != 1:
                raise ValueError(f"expected one stable pair: {cell}")
            e = cell["equilibria"][0]
            rows.append(
                f"{head} & {platform(e['platform_1'])} & "
                f"{platform(e['platform_2'])} & {percent(e['p_win_1'])} \\\\"
            )
    lines.append("\\newcommand{\\RaceTable}{%\n" + "\n".join(rows) + "}")
    return "\n".join(lines) + "\n"


def main() -> None:
    (PAPER / "numbers.tex").write_text(build())
    (PAPER / "figures").mkdir(exist_ok=True)
    shutil.copyfile(RESULTS / "swing_error.png", PAPER / "figures" / "swing_error.png")


if __name__ == "__main__":
    main()

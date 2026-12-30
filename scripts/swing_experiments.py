"""Every number and figure in docs/paper: how knowledge moves the swing error.

Reads the committed measured data, writes docs/results/swing/ and the
paper's figures. Run: uv run python scripts/swing_experiments.py
(about a minute). ``--data DIR --out DIR`` runs it on another build.
"""

import argparse
import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from strategic_experiments import candidate_households

import democrasim as d
from democrasim.competition import (
    direction_swings,
    equilibria,
    platform_grid,
    win_matrix,
)
from democrasim.electorate import Electorate
from democrasim.perception import _phi
from democrasim.swing import (
    median_stake,
    passing_probability,
    swing_error,
    vote_share,
)

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = [0.0, 100.0, 300.0, 1_000.0, 3_000.0, 10_000.0, 30_000.0]
CURVE = [0.0, *np.geomspace(10, 1_000_000, 61)]
SHARED = [50.0, 100.0, 200.0]
ETAS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
REFORMS = {
    "credit": "Larger child credit",
    "rate_cap": "Lower top tax rates",
    "dividend": "Higher rates, equal payments",
}
FINANCING = {"per_capita": "equal per adult", "proportional": "by income"}


def load(data: Path) -> tuple[Electorate, dict]:
    """The three reforms' gross stakes as one electorate, with checksums."""
    stems = ("us_2026_measured", "us_2026_redistribution")
    measured, axis = (pd.read_parquet(data / f"{s}.parquet") for s in stems)
    if not np.array_equal(measured["weight"], axis["weight"]):
        raise ValueError("the two data files hold different adults")
    electorate = Electorate(
        deltas=np.column_stack(
            [
                measured["delta_policy_a"],
                measured["delta_policy_b"],
                axis["delta_axis_full"],
            ]
        ).astype(np.float64),
        weights=measured["weight"].to_numpy(np.float64),
        base_income=measured["base_income"].to_numpy(np.float64),
        hh_adults=measured["hh_adults"].to_numpy(np.float64),
        policy_labels=tuple(REFORMS),
        source="measured artifacts",
        demographics=measured[["n_children"]],
    )
    meta = json.loads((data / f"{stems[0]}.meta.json").read_text())
    stamp = {
        "generator": "scripts/swing_experiments.py",
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "democrasim_version": metadata.version("democrasim"),
        "engine_versions": meta["engine"]["versions"],
        "dataset_build": meta["engine"]["release_bundle"]["certified_data_build_id"],
        "data_built_at": meta["built_at"],
        "sha256": {
            s: hashlib.sha256((data / f"{s}.parquet").read_bytes()).hexdigest()
            for s in stems
        },
    }
    return electorate, stamp


def proportional_error_share(margins, weights, multiple: float) -> float:
    """Share for a reform when each voter's error scales with their stake."""
    stake = margins[margins != 0]
    w = weights[margins != 0]
    return float(w @ _phi(stake / (multiple * np.abs(stake))) / w.sum())


def describe(net: Electorate, gross: Electorate, j: int) -> dict:
    m, w = net.deltas[:, j], net.weights
    share = w / w.sum()
    return {
        "gross_total_bn": float(gross.household_dollars()[j] / 1e9),
        "share_gaining": float(share[m > 0].sum()),
        "share_losing": float(share[m < 0].sum()),
        "median_stake": median_stake(m, w),
        "mean_stake": float(share @ m),
        "median_gain_of_gainers": median_stake(m[m > 0], w[m > 0]),
        "ede_change": {
            str(eta): float(d.Isoelastic(eta=eta).dollar_equivalent(net)[j])
            for eta in ETAS
        },
        "swing_error": {str(int(s)): swing_error(m, w, s) for s in PRIVATE},
        "vote_share": {str(int(s)): vote_share(m, w, s) for s in PRIVATE},
        "share_if_error_equals_stake": proportional_error_share(m, w, 1.0),
        # Each adult counts an equal share of the household's stake, so the
        # mean stake of a reform that pays for itself is zero.
        "own_share_only": {
            "mean_stake": float(share @ (m / net.hh_adults)),
            "swing_error": {
                str(int(s)): swing_error(m / net.hh_adults, w, s) for s in PRIVATE
            },
        },
        "passing_probability": {
            str(int(t)): {
                str(int(s)): passing_probability(swing_error(m, w, s), t)
                for s in PRIVATE
            }
            for t in SHARED
        },
    }


def compete(net: Electorate, gross: Electorate, points: int = 21) -> list[dict]:
    """What two candidates offer, who each stand to gain from one reform.

    One lives in a couple with two or more children at the median income of
    such couples; the other in the household at the median income of those
    who gain from the rate cut.
    """
    stakes, w = net.deltas[:, :2], net.weights
    rows = candidate_households(
        replace(gross, deltas=gross.deltas[:, :2], policy_labels=("credit", "rate_cap"))
    )
    grid = platform_grid(points)
    values = [
        grid @ stakes[rows[f"candidate_{c}"]["row"]].astype(float) for c in (1, 2)
    ]
    welfare = platform_welfare(net, points)
    best = int(np.argmax(welfare))
    out = []
    for private in (0.0, 1_000.0, 3_000.0, 10_000.0):
        swings = direction_swings(stakes, w, points, private)
        for shared in (0.0, 25.0, 50.0, 100.0, 200.0):
            p_win = win_matrix(swings, points, shared)
            found = equilibria(p_win, *values, points)
            index = {tuple(map(float, p)): i for i, p in enumerate(grid)}
            out.append(
                {
                    "private_sd": private,
                    "shared_sd": shared,
                    "n_equilibria": len(found),
                    "equilibria": [
                        {
                            "platform_1": e.platform_1,
                            "platform_2": e.platform_2,
                            "p_win_1": round(e.p_win_1, 6),
                            "expected_ede_change": round(
                                e.p_win_1 * welfare[index[e.platform_1]]
                                + (1 - e.p_win_1) * welfare[index[e.platform_2]],
                                4,
                            ),
                        }
                        for e in found[:20]
                    ],
                    "best_platform": tuple(map(float, grid[best])),
                    "best_ede_change": round(float(welfare[best]), 4),
                }
            )
    return out


def platform_welfare(net: Electorate, points: int) -> np.ndarray:
    """EDE change of every platform at an inequality aversion of 1."""
    platforms = net.deltas[:, :2] @ platform_grid(points).T
    everyone = replace(
        net,
        deltas=platforms,
        policy_labels=tuple(str(i) for i in range(platforms.shape[1])),
    )
    return d.Isoelastic(eta=1.0).dollar_equivalent(everyone)


def figure(curves: pd.DataFrame, path: Path) -> None:
    """Two panels: the swing error, by reform, for the two ways of paying."""
    colors = {"credit": "#2C6496", "rate_cap": "#B4552D"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    for ax, (mode, label) in zip(axes, FINANCING.items(), strict=True):
        for reform, color in colors.items():
            rows = curves[(curves.financing == mode) & (curves.reform == reform)]
            x = rows.private_sd.replace(0.0, 5.0)
            ax.plot(x, rows.swing_error, color=color, lw=2)
            above = reform == "rate_cap"
            at = 300.0 if above else 700.0
            ax.annotate(
                REFORMS[reform] if above else "Larger\nchild credit",
                (at, float(np.interp(at, x, rows.swing_error))),
                xytext=(0, 7) if above else (-9, -16),
                textcoords="offset points",
                color=color,
                fontsize=8.5,
                ha="center" if above else "right",
            )
        ax.set_xscale("log")
        ax.set_xlim(5, 1e6)
        ax.set_ylim(0, 380)
        ax.set_xticks([5, 100, 1e3, 1e4, 1e5, 1e6])
        ax.set_xticklabels(["$0", "$100", "$1k", "$10k", "$100k", "$1m"])
        ax.minorticks_off()
        ax.set_title(f"Households pay {label}", fontsize=9.5, loc="left")
        ax.set_xlabel("Spread of private errors", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8.5)
        ax.grid(axis="y", color="#E4E4E4", lw=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Shared error that passes the reform", fontsize=9)
    axes[0].yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "democrasim" / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "results" / "swing")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    gross, stamp = load(args.data)
    results, curves, races = {}, [], {}
    for mode in FINANCING:
        net = d.apply_financing(gross, mode)
        results[mode] = {
            reform: describe(net, gross, j) for j, reform in enumerate(REFORMS)
        }
        races[mode] = compete(net, gross)
        for j, reform in enumerate(REFORMS):
            for s in CURVE:
                swing = swing_error(net.deltas[:, j], net.weights, s)
                curves.append((mode, reform, s, round(swing, 4)))
    frame = pd.DataFrame(
        curves, columns=["financing", "reform", "private_sd", "swing_error"]
    )
    frame.to_csv(args.out / "swing_curves.csv", index=False)
    (args.out / "swing.json").write_text(
        json.dumps({"provenance": stamp, "results": results}, indent=2) + "\n"
    )
    (args.out / "competition.json").write_text(
        json.dumps({"provenance": stamp, "results": races}, indent=2) + "\n"
    )
    figure(frame, args.out / "swing_error.png")


if __name__ == "__main__":
    main()

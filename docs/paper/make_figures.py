"""Plots for docs/paper/main.tex from docs/paper/data/ac_drives.csv (every Assetto Corsa drive).

    uv run --no-project --with pandas --with matplotlib python docs/paper/make_figures.py

The CSV is the runs' ``seed_0/episodes.csv`` files from the AC PC, one row per drive, with the
run name added. Teacher-driven rows are dropped here; only the fly's own drives are plotted.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
FIGURES = HERE / "figures"

#: AC's lap distance on Silverstone GP (LapDist at the line), metres.
AC_LAP_M = 5804.0

#: The training campaign in order, each run a 3-4 h coached segment, grouped by what changed.
PHASES = [
    ("A", "AC's own look", ["ac_lap_s0", "ac_teacher_s0"]),
    (
        "B",
        "matched controls",
        [
            "ac_match_s0",
            "ac_match_s1",
            "ac_match_s2",
            "ac_day_s0",
            "ac_day_s1",
            "ac_day_s2",
            "ac_day_s3",
        ],
    ),
    ("C", "plain track", ["ac_view_s0", "ac_view_s1"]),
    (
        "D",
        "corner starts",
        [
            "ac_vale_s0",
            "ac_vale_s1",
            "ac_vale2_s0",
            "ac_vale2_s1",
            "ac_vale2_s2",
            "ac_vale2_s3",
            "ac_vale2_s4",
        ],
    ),
    ("E", "lap-length rollouts", ["ac_long_s0", "ac_long_s1"]),
    ("F", "10% scenery", ["ac_trees_s0", "ac_trees_s1", "ac_trees_s2"]),
    ("G", "20%", ["ac_trees20_s0"]),
]

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlesize": 8,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def fly_drives() -> pd.DataFrame:
    """The fly's own drives (no teacher), in campaign order, with hours of AC driving so far."""
    drives = pd.read_csv(HERE / "data" / "ac_drives.csv")
    drives = drives[drives.teacher_driven != True]  # noqa: E712 (a CSV boolean column)
    order = [run for _, _, runs in PHASES for run in runs]
    drives = drives[drives.run.isin(order)].copy()
    drives["order"] = drives.run.map({run: index for index, run in enumerate(order)})
    drives = drives.sort_values(["order", "env_steps"])
    # Each run's env_steps count from 0, at 50 Hz in real time.
    offset = drives.groupby("order").env_steps.max().cumsum().shift(fill_value=0)
    drives["hours"] = (drives.env_steps + drives.order.map(offset)) / 50.0 / 3600.0
    return drives


def campaign(drives: pd.DataFrame) -> None:
    """Distance per drive and laps per hour over the whole AC campaign."""
    uniform = drives[drives.start_focused != True]  # noqa: E712
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(6.5, 3.6), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]}
    )
    top.scatter(
        uniform.hours,
        uniform.distance_m.clip(lower=1),
        s=3,
        color="#b8b8b8",
        linewidths=0,
        rasterized=True,
    )
    rolling = uniform.distance_m.rolling(25, center=True, min_periods=10).median()
    top.plot(uniform.hours, rolling, color=BLUE, linewidth=1.5)
    top.axhline(AC_LAP_M, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)))
    top.text(0.4, AC_LAP_M * 1.12, "one lap (5.8 km)", color=INK2, fontsize=7)
    top.set_yscale("log")
    top.set_ylim(1, 20000)
    top.set_yticks([1, 10, 100, 1000, 10000], ["1 m", "10 m", "100 m", "1 km", "10 km"])
    top.set_ylabel("distance per drive")
    top.text(
        drives.hours.max() * 0.66,
        3,
        "grey: each drive from a random start\n" "blue: rolling median of 25 drives",
        color=INK2,
        fontsize=7,
    )

    for letter, _, runs in PHASES:
        phase = drives[drives.run.isin(runs)]
        start, end = phase.hours.min(), phase.hours.max()
        for axis in (top, bottom):
            axis.axvline(start, color=AXIS, linewidth=0.6)
        top.text(
            (start + end) / 2,
            30000,
            letter,
            ha="center",
            va="bottom",
            color=INK,
            fontsize=8,
            fontweight="bold",
            clip_on=False,
        )
        for run in runs:
            one = drives[drives.run == run]
            hours = one.hours.max() - one.hours.min()
            laps = int((one.lap_complete == True).sum())  # noqa: E712
            if hours > 0.25:
                bottom.bar(
                    one.hours.min(),
                    laps / hours,
                    width=hours,
                    align="edge",
                    color=ORANGE if laps else "#dddddd",
                    edgecolor="white",
                    linewidth=1,
                )
    bottom.set_ylabel("laps per hour")
    bottom.set_xlabel("hours of fly-in-the-loop driving in Assetto Corsa (real time)")
    bottom.set_xlim(0, drives.hours.max() + 0.3)
    fig.align_ylabels()
    fig.tight_layout(h_pad=0.6)
    fig.savefig(FIGURES / "campaign.pdf", dpi=300)
    plt.close(fig)


def crashes_and_laps(drives: pd.DataFrame) -> None:
    """Where drives end in a crash on the lap, and the lap times the fly set."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(6.5, 2.3), gridspec_kw={"width_ratios": [2.2, 1]}
    )
    plain = drives[drives.run.str.match(r"ac_(view|vale|long|trees_s)")]
    # Random starts only: phases D-F began half their drives just before Vale or Copse.
    crashed = plain[(plain.end_reason == "crash") & (plain.start_focused != True)]  # noqa: E712
    ends = (crashed.start_m + crashed.distance_m) % AC_LAP_M
    left.hist(
        ends / 1000.0,
        bins=np.arange(0, AC_LAP_M + 50, 50) / 1000.0,
        color=BLUE,
        edgecolor="white",
        linewidth=0.3,
    )
    left.set_xlim(0, AC_LAP_M / 1000.0)
    left.set_xlabel("place on the lap (km from the start line)")
    left.set_ylabel("crashes per 50 m")
    top = left.get_ylim()[1] * 1.22
    left.set_ylim(0, top)
    for name, km, align in (
        ("The Loop", 0.79, "center"),
        ("Copse", 2.95, "center"),
        ("Vale", 5.35, "right"),
    ):
        count = int(((ends / 1000.0 > km - 0.1) & (ends / 1000.0 < km + 0.1)).sum())
        left.text(
            km + (0.12 if align == "right" else 0),
            top * 0.9,
            f"{name}: {count}",
            ha=align,
            color=INK,
            fontsize=7,
        )
    left.set_title(f"{len(crashed)} crashes from random starts, plain-track runs (C-F)", loc="left")

    laps = drives[drives.lap_complete == True]  # noqa: E712
    groups = [
        ("E", laps[laps.run.str.startswith("ac_long")]),
        ("F", laps[laps.run.str.startswith("ac_trees_s")]),
    ]
    rng = np.random.default_rng(0)
    for index, (_, group) in enumerate(groups):
        jitter = rng.uniform(-0.15, 0.15, len(group))
        right.scatter(
            index + jitter, group.lap_time_s, s=10, color=ORANGE, linewidths=0.4, edgecolors="white"
        )
        right.hlines(group.lap_time_s.median(), index - 0.28, index + 0.28, color=INK, linewidth=1)
    right.axhline(157.5, color=INK2, linewidth=0.8, linestyle=(0, (3, 2)))
    right.text(
        1.45, 158.5, "starting brain\nin MuJoCo", color=INK2, fontsize=7, ha="right", va="bottom"
    )
    right.set_xticks(
        [0, 1],
        [f"E plain\n({len(groups[0][1])} laps)", f"F 10% scenery\n({len(groups[1][1])} laps)"],
    )
    right.set_xlim(-0.5, 1.5)
    right.set_ylabel("lap time (s)")
    right.set_title("laps completed", loc="left")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(FIGURES / "crashes_laps.pdf", dpi=300)
    plt.close(fig)


def main() -> None:
    """Write every plot into figures/."""
    FIGURES.mkdir(exist_ok=True)
    drives = fly_drives()
    campaign(drives)
    crashes_and_laps(drives)


if __name__ == "__main__":
    main()

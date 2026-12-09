# ruff: noqa: E501  (report prose and figure captions read better unwrapped)
"""Figures for the Formula Fly write-up, from paper_data.json (per-segment logs) and t3_traces.json."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)

# Reference palette (dataviz skill, light mode), categorical slots in fixed order.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "lines.linewidth": 2.0,
        "legend.frameon": False,
    }
)

data = json.loads((HERE / "paper_data.json").read_text())
PHASES = ["A", "B", "C", "D"]
PHASE_NAME = {
    "A": "PPO (+coach)",
    "B": "corner practice",
    "C": "pedal teacher",
    "D": "full driving teacher",
}
x = list(range(1, len(data) + 1))
phase = [d["phase"][0] for d in data]


def shade_phases(ax, ymax):
    """Light bands per phase, labelled at the top; recessive so the data reads first."""
    start = 0
    for i in range(1, len(phase) + 1):
        if i == len(phase) or phase[i] != phase[start]:
            p = phase[start]
            if PHASES.index(p) % 2 == 1:
                ax.axvspan(start + 0.5, i + 0.5, color="#f0efec", zorder=0, lw=0)
            ax.text((start + i + 1) / 2, ymax, p, ha="center", va="bottom", color=MUTED, fontsize=8)
            start = i


def savefig(fig, name):
    fig.savefig(FIG / name, dpi=220, bbox_inches="tight")
    plt.close(fig)


# -- Figure: best 50-drive window per segment ----------------------------------------------
fig, ax = plt.subplots(figsize=(6.6, 2.7))
best = [d["best_window_m"] or 0 for d in data]
ax.plot(x, best, color=BLUE, marker="o", markersize=4.5, zorder=3)
ax.axhline(1323, color=MUTED, lw=1, ls="--", zorder=2)
ax.text(
    1.2, 1323 + 120, "previous team record, 1,323 m (Windows lab PCs)", color=INK2, fontsize=7.5
)
ax.axhline(5886.8, color=MUTED, lw=1, ls=":", zorder=2)
ax.text(1.2, 5886.8 - 330, "one full lap, 5,887 m", color=INK2, fontsize=7.5)
first_lap = next(i for i, d in enumerate(data, 1) if d["laps"] > 0)
ax.annotate(
    "first policy lap",
    xy=(first_lap, best[first_lap - 1]),
    xytext=(first_lap - 5.5, 3300),
    fontsize=7.5,
    color=INK,
    arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8},
)
ax.plot(x[-1], best[-1], marker="o", markersize=7, mfc=SURFACE, mec=BLUE, mew=1.8, zorder=4)
ax.annotate(
    f"{best[-1]:,.0f} m (segment running)",
    xy=(x[-1], best[-1]),
    xytext=(x[-1] - 4.6, best[-1] - 700),
    fontsize=7.5,
    color=INK,
)
shade_phases(ax, 6150)
ax.set_xlim(0.5, len(x) + 0.5)
ax.set_ylim(0, 6600)
ax.set_xticks(x)
ax.set_xlabel("training segment (chronological, ~1.5 h each)")
ax.set_ylabel("best 50-drive mean (m)")
savefig(fig, "fig_best_window.png")

# -- Figure: policy laps per segment -------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.6, 2.5))
laps = [d["laps"] for d in data]
ax.bar(x, laps, color=BLUE, width=0.72, zorder=3)
for xi, n in zip(x, laps, strict=True):
    if n:
        ax.text(xi, n + 2, f"{n}", ha="center", va="bottom", fontsize=7, color=INK)
shade_phases(ax, max(laps) * 1.18)
ax.set_xlim(0.5, len(x) + 0.5)
ax.set_ylim(0, max(laps) * 1.3)
ax.set_xticks(x)
ax.set_xlabel("training segment")
ax.set_ylabel("laps by the policy")
ax.text(
    len(x) + 0.4,
    max(laps) * 1.24,
    "last segment still running",
    ha="right",
    fontsize=7,
    color=MUTED,
)
savefig(fig, "fig_laps.png")

# -- Figure: corner pass rates -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.6, 3.2))
ends = []
series = [("T1", BLUE), ("T3", ORANGE), ("T5", AQUA), ("T8", YELLOW), ("T10", MAGENTA)]
names = {"T1": "T1", "T3": "T3", "T5": "T5", "T8": "T8", "T10": "T10 (Vale)"}
for key, color in series:
    ys = [None if d["corners"][key] is None else 100 * d["corners"][key] for d in data]
    ax.plot(x, ys, color=color, marker="o", markersize=3.5, label=names[key], zorder=3)
    end = next(v for v in reversed(ys) if v is not None)
    ends.append((end, key))
shade_phases(ax, 103)
ax.set_xlim(0.5, len(x) + 0.5)
ax.set_ylim(0, 112)
ax.set_xticks(x)
ax.set_xlabel("training segment")
ax.set_ylabel("corners passed (% of arrivals)")
placed = []
for value, key in sorted(ends):
    yv = max([value] + [p + 6 for p in placed if abs(p - value) < 6])
    placed.append(yv)
    ax.text(len(x) + 0.75, yv, names[key], va="center", fontsize=7, color=INK)
ax.set_xlim(0.5, len(x) + 2.6)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=5, fontsize=7.5, handlelength=1.6)
savefig(fig, "fig_corners.png")

# -- Figure: lap-time distribution ---------------------------------------------------------
times = sorted(t for d in data for t in d["lap_times"])
fig, ax = plt.subplots(figsize=(6.6, 2.4))
bins = [150 + 2.5 * i for i in range(int((max(times) - 150) / 2.5) + 2)]
ax.hist(times, bins=bins, color=BLUE, edgecolor=SURFACE, linewidth=1.5, zorder=3)
ax.axvline(152.7, color=AQUA, lw=1.5, ls="--")
ax.text(
    152.9, ax.get_ylim()[1] * 0.92, "teacher alone, same settings: 152.7 s", fontsize=7.5, color=INK
)
med = times[len(times) // 2]
ax.axvline(med, color=MUTED, lw=1, ls=":")
ax.annotate(
    f"median {med:.1f} s",
    xy=(med, ax.get_ylim()[1] * 0.97),
    xytext=(183, ax.get_ylim()[1] * 0.8),
    fontsize=7.5,
    color=INK2,
    arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8},
)
ax.annotate(
    f"fastest: {times[0]:.1f} s and {times[1]:.1f} s\n(the first two laps)",
    xy=(times[0], 1.5),
    xytext=(153.5, ax.get_ylim()[1] * 0.45),
    fontsize=7.2,
    color=INK2,
    arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8},
)
ax.set_xlabel("lap time (s)")
ax.set_ylabel("policy laps")
savefig(fig, "fig_lap_times.png")

# -- Figure: T3 speed traces ---------------------------------------------------------------
traces_path = HERE / "t3_traces.json"
if traces_path.exists():
    tr = json.loads(traces_path.read_text())
    fig, (ax, axl) = plt.subplots(
        2, 1, figsize=(6.6, 4.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
    )
    tgt = tr["teacher_target"][0]
    ax.plot(
        tgt["s"],
        tgt["v_kmh"],
        color=MUTED,
        lw=1.2,
        ls="--",
        label="teacher target (75% of profile)",
    )
    for label, color, name in (
        ("teacher", AQUA, "teacher alone"),
        ("before", ORANGE, "policy before the teacher"),
        ("after", BLUE, "policy after training"),
    ):
        for j, run in enumerate(tr[label]):
            ax.plot(
                run["s"],
                run["v_kmh"],
                color=color,
                lw=1.6,
                alpha=0.9,
                label=name if j == 0 else None,
            )
            axl.plot(run["s"], run["lat"], color=color, lw=1.2, alpha=0.9)
            if run.get("crashed"):
                ax.plot(
                    run["s"][-1], run["v_kmh"][-1], marker="x", color=color, markersize=8, mew=2
                )
    for a in (ax, axl):
        a.axvspan(855, 1115, color="#f0efec", zorder=0, lw=0)
    ax.text(985, 268, "T3", ha="center", color=MUTED, fontsize=8)
    ax.set_ylabel("speed (km/h)")
    ax.set_ylim(0, 285)
    ax.legend(loc="upper left", fontsize=7.5)
    axl.set_ylabel("lateral (m)")
    axl.set_xlabel("distance along the lap (m)")
    axl.set_ylim(-9, 9)
    axl.axhline(0, color=MUTED, lw=0.8)
    savefig(fig, "fig_t3_traces.png")
else:
    print("no t3_traces.json yet", file=sys.stderr)

# -- Figure: architecture ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.4, 3.3))
ax.set_xlim(0, 100)
ax.set_ylim(0, 42)
ax.axis("off")
boxes = [
    (1, 22, 15, 15, "Camera", "96×96 RGB\nfirst person\n50 Hz", "#e8f3f8", "#2f6f8f"),
    (19, 22, 15, 15, "Hex resampler", "721 ommatidia\nluminance", "#e8f3f8", "#2f6f8f"),
    (
        37,
        22,
        17,
        15,
        "flyvis eye",
        "FlyWire connectome\n~45k neurons, frozen\nT4/T5 → 5,768",
        "#eaf5ea",
        "#3c8a3c",
    ),
    (
        57,
        22,
        16,
        15,
        "Brain model",
        "4,096 neurons\nsynthetic wiring\ntrained",
        "#eaf5ea",
        "#3c8a3c",
    ),
    (76, 22, 11, 15, "Policy", "MLP 64×64\nσ≈0.3", "#eaf5ea", "#3c8a3c"),
    (89.5, 22, 10, 15, "Car", "steer\nthrottle\nbrake", "#e8f3f8", "#2f6f8f"),
]
for bx, by, bw, bh, title, body, fill, edge in boxes:
    ax.add_patch(
        FancyBboxPatch(
            (bx, by), bw, bh, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fill, ec=edge, lw=1.2
        )
    )
    ax.text(
        bx + bw / 2,
        by + bh - 2.4,
        title,
        ha="center",
        va="center",
        fontsize=6.6,
        weight="bold",
        color=INK,
    )
    ax.text(
        bx + bw / 2,
        by + (bh - 4) / 2,
        body,
        ha="center",
        va="center",
        fontsize=5.6,
        color=INK2,
        linespacing=1.35,
    )
for x0, x1 in ((16.4, 18.6), (34.4, 36.6), (54.4, 56.6), (73.4, 75.6), (87.4, 89.1)):
    ax.annotate(
        "",
        xy=(x1, 29.5),
        xytext=(x0, 29.5),
        arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 1.2},
    )
ax.annotate(
    "",
    xy=(8.5, 21.5),
    xytext=(94.5, 21.5),
    arrowprops={
        "arrowstyle": "-|>",
        "color": INK2,
        "lw": 1.0,
        "connectionstyle": "bar,fraction=-0.08",
    },
)
ax.text(51, 15.2, "MuJoCo physics: Silverstone, 5,887 m", ha="center", fontsize=7, color=INK2)
ax.add_patch(
    FancyBboxPatch(
        (38, 0.5),
        54,
        10,
        boxstyle="round,pad=0.4,rounding_size=1.2",
        fc="#fbeee2",
        ec="#b5651d",
        lw=1.2,
        ls="--",
    )
)
ax.text(
    65,
    7.7,
    "Driving teacher (training only)",
    ha="center",
    fontsize=6.8,
    weight="bold",
    color="#7a3f0c",
)
ax.text(
    65,
    3.5,
    "reads privileged car state · Stanley steering + physics speed profile\nloss on the policy's mean action; drives 4% of training episodes",
    ha="center",
    fontsize=5.6,
    color="#7a3f0c",
    linespacing=1.35,
)
ax.annotate(
    "",
    xy=(81, 21.4),
    xytext=(81, 11.1),
    arrowprops={"arrowstyle": "-|>", "color": "#b5651d", "lw": 1.1, "ls": "--"},
)
ax.text(
    1,
    40.5,
    "At test time only the top row runs: the policy sees fly vision and nothing else.",
    fontsize=7,
    color=MUTED,
)
savefig(fig, "fig_architecture.png")
print("figures:", sorted(p.name for p in FIG.glob("*.png")))

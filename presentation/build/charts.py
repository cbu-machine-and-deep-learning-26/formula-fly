"""Build the deck's SVG charts from the paper's data.

    python3 build/charts.py

AC charts read every Assetto Corsa drive from the formula-fly-ac-lap repo
(docs/paper/data/ac_drives.csv), using the same phase grouping and filters as
docs/paper/make_figures.py. The MuJoCo segment chart uses Table 2 of the Nov 6
technical report (the per-segment numbers are not in a CSV).
"""

from __future__ import annotations

import base64
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "media" / "charts"
CSV = Path.home() / "Documents/GitHub/formula-fly-ac-lap/docs/paper/data/ac_drives.csv"
CENTERLINE = (
    Path.home() / "Documents/GitHub/formula-fly/fly_driver/envs/data/silverstone_centerline.csv"
)
FONT_FILE = HERE.parent / "media" / "fonts" / "outfit-latin.woff2"

AC_LAP_M = 5804.0
MUJOCO_LAP_M = 5886.8
PHASES = [
    ("A", ["ac_lap_s0", "ac_teacher_s0"]),
    (
        "B",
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
    ("C", ["ac_view_s0", "ac_view_s1"]),
    (
        "D",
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
    ("E", ["ac_long_s0", "ac_long_s1"]),
    ("F", ["ac_trees_s0", "ac_trees_s1", "ac_trees_s2"]),
    ("G", ["ac_trees20_s0"]),
]

RED, GREY, INK, INK2, GRID = "#ff3b2f", "#9aa0a8", "#f2f3f5", "#8b9099", "#23262d"
FONT = "Outfit, -apple-system, 'Helvetica Neue', Arial, sans-serif"
# SVGs shown through <img> can't load the page's fonts, so each one carries Outfit inline.
FONT_FACE = (
    "@font-face{font-family:Outfit;font-weight:100 900;src:url(data:font/woff2;base64,"
    + base64.b64encode(FONT_FILE.read_bytes()).decode()
    + ")}"
)


def svg(width: int, height: int, body: list[str]) -> str:
    """Wrap chart elements in an SVG document with the deck's text style."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" font-family="{FONT}">\n'
        f"<style>{FONT_FACE} text{{fill:{INK2};font-size:20px}} .ink{{fill:{INK}}} "
        f".big{{font-size:24px;font-weight:500}} .cap{{font-size:15px;letter-spacing:.12em}}"
        f"</style>\n" + "\n".join(body) + "\n</svg>\n"
    )


def text(
    x: float, y: float, label: str, anchor: str = "start", cls: str = "", extra: str = ""
) -> str:
    """One SVG text element."""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" class="{cls}" {extra}>{label}</text>'
    )


def bar_h(x: float, y: float, w: float, h: float, color: str) -> str:
    """Horizontal bar, square at the baseline and 4px rounded at the data end."""
    r = min(4, w / 2, h / 2)
    return (
        f'<path d="M{x:.1f},{y:.1f} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{h - 2 * r:.1f} '
        f'a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z" fill="{color}"/>'
    )


def bar_v(x: float, base: float, w: float, h: float, color: str) -> str:
    """Vertical bar anchored at the baseline, 4px rounded at the top."""
    r = min(4, w / 2, h / 2) if h > 0 else 0
    top = base - h
    return (
        f'<path d="M{x:.1f},{base:.1f} v-{h - r:.1f} a{r},{r} 0 0 1 {r},-{r} h{w - 2 * r:.1f} '
        f'a{r},{r} 0 0 1 {r},{r} v{h - r:.1f} z" fill="{color}"/>'
        if h > 0
        else f'<rect x="{x:.1f}" y="{top - 2:.1f}" width="{w:.1f}" height="2" fill="{color}"/>'
    )


def mujoco_segments() -> str:
    """Best 50-drive window per MuJoCo training segment (Nov 6 report, Table 2)."""
    best = [
        1046,
        1012,
        1272,
        1124,
        1022,
        1127,
        886,
        994,
        905,
        1321,
        1744,
        1779,
        2449,
        2467,
        4110,
        4253,
        4092,
        4502,
        4902,
        5237,
        5400,
    ]
    laps = [0] * 13 + [2, 50, 85, 83, 103, 104, 109, 15]
    width, height, left, right, top, bottom = 1500, 650, 90, 20, 100, 70
    plot_w, plot_h = width - left - right, height - top - bottom
    y_max = 6000
    scale = plot_h / y_max
    base = top + plot_h
    step = plot_w / len(best)
    body = []
    for km in range(0, 7):
        y = base - km * 1000 * scale
        body.append(
            f'<line x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        body.append(text(left - 14, y + 7, f"{km} km" if km else "0", "end"))
    y_lap = base - MUJOCO_LAP_M * scale
    body.append(
        f'<line x1="{left}" x2="{width - right}" y1="{y_lap:.1f}" y2="{y_lap:.1f}" '
        f'stroke="{INK2}" stroke-dasharray="6 5" stroke-width="1.5"/>'
    )
    body.append(text(left + 8, y_lap - 10, "one lap (5.9 km)"))
    # Phase brackets: segments 1-5 pure PPO, 6-10 partial teacher, 11-21 full teacher.
    for first, last, label in (
        (1, 5, "PPO only (baseline)"),
        (6, 10, "zones + partial teacher"),
        (11, 21, "PPO + full driving teacher"),
    ):
        x0, x1 = left + (first - 1) * step + 6, left + last * step - 6
        body.append(
            f'<line x1="{x0:.1f}" x2="{x1:.1f}" y1="{base + 34}" y2="{base + 34}" '
            f'stroke="{INK2}" stroke-width="1.5"/>'
        )
        body.append(text((x0 + x1) / 2, base + 62, label, "middle", "ink"))
    for i, (value, lapped) in enumerate(zip(best, laps, strict=True)):
        x = left + i * step + step * 0.18
        body.append(bar_v(x, base, step * 0.64, value * scale, RED if lapped else GREY))
        body.append(text(x + step * 0.32, base + 22, str(i + 1), "middle", extra='font-size="16"'))
    body.append(text(width - right, 30, "red = segment with full laps", "end", "ink"))
    body.append(
        text(left, 30, "Best 50-drive average distance, per training segment", "start", "ink big")
    )
    return svg(width, height, body)


def transfer() -> str:
    """Paper Table 1: same brain, same 12 starts, one change at a time, no training."""
    rows = [
        ("Camera + controls matched, AC's own road", 231, GREY),
        ("Behaviour-cloned teacher (10 laps)", 144, GREY),
        ("+ kerbs and grass at the real edges", 627, GREY),
        ("+ kerb colour, camera levelled", 670, GREY),
        ("+ checkered road", 1844, RED),
        ("Final view (turning wheels, no shake)", 1800, RED),
    ]
    width, height, label_w, right, top, row_h = 1500, 480, 560, 120, 20, 70
    plot_w = width - label_w - right
    scale = plot_w / 2000
    body = []
    for metres in (0, 500, 1000, 1500, 2000):
        x = label_w + metres * scale
        body.append(
            f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{top}" y2="{top + row_h * len(rows)}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        body.append(text(x, top + row_h * len(rows) + 30, f"{metres:,} m", "middle"))
    for i, (label, metres, color) in enumerate(rows):
        y = top + i * row_h + 18
        body.append(text(label_w - 24, y + 32, label, "end", "ink", 'font-size="22"'))
        body.append(bar_h(label_w, y, metres * scale, 44, color))
        body.append(
            text(label_w + metres * scale + 14, y + 32, f"{metres:,} m", "start", "ink big")
        )
    return svg(width, height, body)


def fly_drives() -> pd.DataFrame:
    """The fly's own AC drives in campaign order, with hours of real-time driving so far."""
    drives = pd.read_csv(CSV)
    drives = drives[drives.teacher_driven != True]  # noqa: E712
    order = [run for _, runs in PHASES for run in runs]
    drives = drives[drives.run.isin(order)].copy()
    drives["order"] = drives.run.map({run: i for i, run in enumerate(order)})
    drives = drives.sort_values(["order", "env_steps"])
    offset = drives.groupby("order").env_steps.max().cumsum().shift(fill_value=0)
    drives["hours"] = (drives.env_steps + drives.order.map(offset)) / 50.0 / 3600.0
    return drives


def campaign(drives: pd.DataFrame) -> str:
    """Every random-start drive (log distance) over 43 h, rolling median, and each lap."""
    uniform = drives[drives.start_focused != True]  # noqa: E712
    width, height, left, right, top, bottom = 1600, 640, 90, 30, 70, 80
    plot_w, plot_h = width - left - right, height - top - bottom
    x_max = drives.hours.max() + 0.3
    base = top + plot_h

    def x_of(hours: float) -> float:
        return left + hours / x_max * plot_w

    def y_of(metres: float) -> float:
        return base - (math.log10(max(metres, 1)) / math.log10(20000)) * plot_h

    body = []
    for metres, label in (
        (1, "1 m"),
        (10, "10 m"),
        (100, "100 m"),
        (1000, "1 km"),
        (10000, "10 km"),
    ):
        y = y_of(metres)
        body.append(
            f'<line x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID}"/>'
        )
        body.append(text(left - 14, y + 7, label, "end"))
    for hours in range(0, 45, 5):
        body.append(text(x_of(hours), base + 32, str(hours), "middle"))
    body.append(
        text(
            left + plot_w / 2,
            base + 66,
            "hours of fly-in-the-loop driving in Assetto Corsa (real time)",
            "middle",
        )
    )
    for i, (letter, runs) in enumerate(PHASES):
        phase = drives[drives.run.isin(runs)]
        start, end = phase.hours.min(), phase.hours.max()
        if i % 2:
            body.append(
                f'<rect x="{x_of(start):.1f}" y="{top}" width="{x_of(end) - x_of(start):.1f}" '
                f'height="{plot_h}" fill="#ffffff" opacity="0.025"/>'
            )
        body.append(text((x_of(start) + x_of(end)) / 2, top - 16, letter, "middle", "ink big"))
    y_lap = y_of(AC_LAP_M)
    body.append(
        f'<line x1="{left}" x2="{width - right}" y1="{y_lap:.1f}" y2="{y_lap:.1f}" '
        f'stroke="{INK2}" stroke-dasharray="6 5" stroke-width="1.5"/>'
    )
    body.append(text(left + 10, y_lap - 10, "one lap (5.8 km)"))
    dots = "".join(
        f'<circle cx="{x_of(h):.1f}" cy="{y_of(d):.1f}" r="2.6"/>'
        for h, d in zip(uniform.hours, uniform.distance_m, strict=True)
    )
    body.append(f'<g fill="{GREY}" opacity="0.45">{dots}</g>')
    rolling = uniform.distance_m.rolling(25, center=True, min_periods=10).median()
    points = " ".join(
        f"{x_of(h):.1f},{y_of(d):.1f}"
        for h, d in zip(uniform.hours, rolling, strict=True)
        if not math.isnan(d)
    )
    body.append(
        f'<polyline points="{points}" fill="none" stroke="{INK}" stroke-width="3" '
        f'stroke-linejoin="round"/>'
    )
    laps = drives[drives.lap_complete == True]  # noqa: E712
    ticks = "".join(
        f'<line x1="{x_of(h):.1f}" x2="{x_of(h):.1f}" y1="{top + 4}" y2="{top + 34}"/>'
        for h in laps.hours
    )
    body.append(f'<g stroke="{RED}" stroke-width="2.5">{ticks}</g>')
    body.append(
        text(x_of(25.2), top + 26, f"each red tick = one full lap ({len(laps)})", "end", "ink")
    )
    body.append(text(width - right, base - 14, "grey: every drive · white: median of 25", "end"))
    return svg(width, height, body)


def track_points(width: float, height: float, pad: float) -> tuple[np.ndarray, np.ndarray]:
    """Silverstone centreline scaled into a box, plus the lap fraction of every point."""
    xy = np.loadtxt(CENTERLINE, delimiter=",")[:, :2] * [1, -1]
    seg = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1)
    frac = np.r_[0, np.cumsum(seg)[:-1]] / seg.sum()
    lo, hi = xy.min(0), xy.max(0)
    scale = min((width - 2 * pad) / (hi - lo)[0], (height - 2 * pad) / (hi - lo)[1])
    offset = (np.array([width, height]) - (hi - lo) * scale) / 2
    return (xy - lo) * scale + offset, frac


def track(drives: pd.DataFrame | None = None, width: int = 900, height: int = 620) -> str:
    """Glowing Silverstone outline. With drives: where random-start drives crashed (phases C-F)."""
    points, frac = track_points(width, height, 70)
    path = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points) + " Z"
    body = [
        '<defs><filter id="glow" x="-20%" y="-20%" width="140%" height="140%">'
        '<feGaussianBlur stdDeviation="7"/></filter></defs>',
        f'<path d="{path}" fill="none" stroke="#1b1d22" stroke-width="20" '
        'stroke-linejoin="round"/>',
        f'<path d="{path}" fill="none" stroke="{RED}" stroke-width="7" opacity=".55" '
        'filter="url(#glow)"/>',
        f'<path d="{path}" fill="none" stroke="#ff7a5c" stroke-width="2.5" '
        'stroke-linejoin="round"/>',
    ]
    sx, sy = points[0]
    body.append(
        f'<rect x="{sx - 14:.1f}" y="{sy - 3:.1f}" width="28" height="6" fill="{INK}" '
        f'transform="rotate(-50 {sx:.1f} {sy:.1f})"/>'
    )

    def at(lap_fraction: float) -> tuple[float, float]:
        return tuple(points[int(np.argmin(np.abs(frac - lap_fraction % 1)))])

    if drives is None:
        return svg(width, height, body)
    plain = drives[drives.run.str.match(r"ac_(view|vale|long|trees_s)")]
    crashed = plain[(plain.end_reason == "crash") & (plain.start_focused != True)]  # noqa: E712
    ends = ((crashed.start_m + crashed.distance_m) % AC_LAP_M) / AC_LAP_M
    bins = np.bincount((ends * 100).astype(int).clip(0, 99), minlength=100)
    for i, count in enumerate(bins):
        if count:
            x, y = at((i + 0.5) / 100)
            body.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{3 + 2.2 * math.sqrt(count):.1f}" '
                f'fill="{RED}" opacity=".28"/>'
            )
    corners = {"The Loop": (0.79, (-96, -4)), "Copse": (2.95, (100, -8)), "Vale": (5.35, (-56, 56))}
    for name, (km, (dx, dy)) in corners.items():
        count = int(
            ((ends * AC_LAP_M / 1000 > km - 0.1) & (ends * AC_LAP_M / 1000 < km + 0.1)).sum()
        )
        x, y = at(km * 1000 / AC_LAP_M)
        body.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{INK}" stroke="#07080a" '
            f'stroke-width="3"/>'
        )
        body.append(text(x + dx, y + dy, name.upper(), "middle", "cap"))
        body.append(
            text(
                x + dx, y + dy + 34, str(count), "middle", "ink", 'font-size="32" font-weight="300"'
            )
        )
    assert len(crashed) == 620, len(crashed)
    return svg(width, height, body)


def retina(size: int = 900) -> str:
    """The 721-column hex lattice, each cell filled with the mean brightness of a real frame."""
    frame = np.asarray(Image.open(HERE.parent / "media" / "view_mujoco.png").convert("L"), float)
    extent, cell = 15, size / 32
    body = []
    for u in range(-extent, extent + 1):
        for v in range(max(-extent, -extent - u), min(extent, extent - u) + 1):
            x = size / 2 + v * cell * math.sqrt(3) / 2
            y = size / 2 + (u + v / 2) * cell
            row = int((0.5 + (u + v / 2) / 31) * frame.shape[0])
            col = int((0.5 + v * math.sqrt(3) / 2 / 31) * frame.shape[1])
            grey = int(frame[max(row - 4, 0) : row + 5, max(col - 4, 0) : col + 5].mean())
            r = cell / math.sqrt(3) * 0.92
            hexagon = " ".join(
                f"{x + r * math.cos(a):.1f},{y + r * math.sin(a):.1f}"
                for a in np.arange(6) * math.pi / 3
            )
            body.append(f'<polygon points="{hexagon}" fill="rgb({grey},{grey},{grey})"/>')
    assert len(body) == 721
    return svg(size, size, body)


def brain(width: int = 900, height: int = 700, labels: bool = True) -> str:
    """Schematic of the trained brain: compass ring, steering cells, 32 descending outputs."""
    rng = np.random.default_rng(0)
    cx, cy, radius = 300, height / 2, 230
    ring = [
        (cx + radius * math.cos(a), cy + radius * math.sin(a))
        for a in np.linspace(0, 2 * math.pi, 812, endpoint=False)
    ]
    steering = [
        (cx + r * math.cos(a), cy + r * math.sin(a))
        for r, a in zip(170 * np.sqrt(rng.random(600)), rng.random(600) * 2 * math.pi, strict=True)
    ]
    outputs = [(760, cy - 248 + i * 16) for i in range(32)]
    body = []
    lines = [(steering[i], outputs[i % 32]) for i in rng.choice(600, 90, replace=False)]
    lines += [
        (ring[i], steering[j])
        for i, j in zip(rng.choice(812, 70), rng.choice(600, 70), strict=True)
    ]
    body.append(
        '<g stroke="#ffffff" stroke-opacity=".07" stroke-width="1">'
        + "".join(
            f'<line x1="{a[0]:.0f}" y1="{a[1]:.0f}" x2="{b[0]:.0f}" y2="{b[1]:.0f}"/>'
            for a, b in lines
        )
        + "</g>"
    )
    body.append(
        f'<g fill="{GREY}" opacity=".55">'
        + "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.2"/>' for x, y in steering)
        + "</g>"
    )
    body.append(
        f'<g fill="{RED}">'
        + "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.4"/>' for x, y in ring)
        + "</g>"
    )
    body.append(
        f'<g fill="{INK}">'
        + "".join(
            f'<rect x="{x - 9}" y="{y - 5}" width="18" height="10" rx="3"/>' for x, y in outputs
        )
        + "</g>"
    )
    for x, y, label in (
        (
            (cx, cy - radius - 26, "COMPASS RING · 812"),
            (cx, cy + 8, "STEERING · 3,252"),
            (760, cy + 290, "OUTPUTS · 32"),
        )
        if labels
        else ()
    ):
        body.append(text(x, y, label, "middle", "cap ink"))
    return svg(width, height, body)


def main() -> None:
    """Write every chart and print the numbers the slides quote, as a cross-check."""
    OUT.mkdir(parents=True, exist_ok=True)
    drives = fly_drives()
    (OUT / "mujoco_segments.svg").write_text(mujoco_segments())
    (OUT / "transfer.svg").write_text(transfer())
    (OUT / "campaign.svg").write_text(campaign(drives))
    (OUT / "crashes.svg").write_text(track(drives))
    (OUT / "track.svg").write_text(track())
    (OUT / "retina.svg").write_text(retina())
    (OUT / "brain.svg").write_text(brain())
    (OUT / "brain_bare.svg").write_text(brain(labels=False))
    laps = drives[drives.lap_complete == True]  # noqa: E712
    print(
        "fly drives",
        len(drives),
        "hours",
        round(drives.hours.max(), 1),
        "laps",
        len(laps),
        "best",
        round(laps.lap_time_s.min(), 1),
        "median",
        round(laps.lap_time_s.median(), 1),
    )
    # Must match the paper: 4,774 drives, 43.2 h, 67 laps, best 2:54.3 (174.3 s).
    assert len(laps) == 67 and abs(laps.lap_time_s.min() - 174.3) < 0.5


if __name__ == "__main__":
    main()

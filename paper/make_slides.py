# ruff: noqa: E501  (report prose and figure captions read better unwrapped)
"""Three presentation diagrams (16:9): what the fly sees and does, how it learned, the journey."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "slides"
OUT.mkdir(exist_ok=True)
INK, INK2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#fcfcfb"
BLUE, GREEN, ORANGE, PURPLE = "#2a78d6", "#1f8a4c", "#c86414", "#6b4fbb"
FILL = {
    "sim": "#e8f1fb",
    "fly": "#e6f4ea",
    "model": "#eef3e6",
    "learn": "#fdf0e4",
    "teach": "#fbeee2",
    "coach": "#f1edfb",
}
plt.rcParams.update(
    {"font.family": "DejaVu Sans", "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE}
)

frame_cam = Image.open("/tmp/ff_diag/frame_b.jpg")  # 44.2 s into the 5,002 m drive: camera inset
frame_eye = Image.open("/tmp/ff_diag/fe_mid.jpg")  # the same moment: 721-lens eye + motion cells
camera = frame_cam.crop((27, 27, 309, 309))
retina = frame_eye.crop((24, 24, 324, 324))
motion = frame_eye.crop((332, 24, 632, 324))
chase = frame_cam.crop((330, 60, 1280, 630))


def slide():
    fig = plt.figure(figsize=(13.333, 7.5))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 90)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, fill, edge, lw=2.0, ls="-"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.6", fc=fill, ec=edge, lw=lw, ls=ls
        )
    )


def arrow(ax, a, b, color=INK2, lw=2.6, style="-|>", ls="-", rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle=style,
            mutation_scale=22,
            color=color,
            lw=lw,
            ls=ls,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
        )
    )


def image(ax, img, x, y, w, h):
    ax.imshow(img, extent=(x, x + w, y, y + h), aspect="auto", zorder=3)
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc="none", ec=INK2, lw=1.0, zorder=4)
    )


def title(ax, text, sub):
    ax.text(5, 84, text, fontsize=30, weight="bold", color=INK, va="center")
    ax.text(5, 78.2, sub, fontsize=14.5, color=INK2, va="center")


# ---------------------------------------------------------------------------- slide 1
fig, ax = slide()
title(
    ax,
    "What the fly sees, and how it drives",
    "Every 1/50 s, one camera frame flows left to right. The policy never sees anything else.",
)
stages = [  # x, label, sub, image, fill, edge, tag
    (4, "1  Camera", "96×96 view from\nthe fly's head", camera, FILL["sim"], BLUE, "simulator"),
    (
        35,
        "2  Fly eye",
        "721 lenses\n(the fly's real resolution)",
        retina,
        FILL["fly"],
        GREEN,
        "REAL FLY WIRING",
    ),
    (
        66,
        "3  Motion cells",
        "T4/T5 detectors\n5,768 signals",
        motion,
        FILL["fly"],
        GREEN,
        "REAL FLY WIRING",
    ),
]
for x, label, sub, img, fill, edge, tag in stages:
    box(ax, x, 22, 27, 48, fill, edge)
    ax.text(x + 13.5, 66, label, ha="center", fontsize=16, weight="bold", color=INK)
    image(ax, img, x + 3, 32, 21, 30)
    ax.text(
        x + 13.5, 27.2, sub, ha="center", va="center", fontsize=11.5, color=INK2, linespacing=1.3
    )
    ax.text(x + 13.5, 18.5, tag, ha="center", fontsize=10.5, weight="bold", color=edge)
# brain + policy
box(ax, 97, 47, 25, 23, FILL["model"], GREEN)
ax.text(109.5, 65.5, "4  Brain model", ha="center", fontsize=16, weight="bold", color=INK)
ax.text(
    109.5,
    57.6,
    "4,096 neurons\ncompass + steering\n+ descending",
    ha="center",
    va="center",
    fontsize=11.5,
    color=INK2,
    linespacing=1.3,
)
ax.text(109.5, 49.2, "model brain, not FlyWire · learned", ha="center", fontsize=9.2, color=GREEN)
box(ax, 97, 22, 25, 17, FILL["learn"], ORANGE)
ax.text(109.5, 34.6, "5  Policy", ha="center", fontsize=16, weight="bold", color=INK)
ax.text(
    109.5,
    27.6,
    "small network → steer,\nthrottle, brake",
    ha="center",
    va="center",
    fontsize=11.5,
    color=INK2,
    linespacing=1.3,
)
ax.text(109.5, 18.5, "LEARNED", ha="center", fontsize=10.5, weight="bold", color=ORANGE)
arrow(ax, (109.5, 46.4), (109.5, 39.8))
# car
box(ax, 127, 22, 30, 48, FILL["sim"], BLUE)
ax.text(142, 66, "6  The car", ha="center", fontsize=16, weight="bold", color=INK)
image(ax, chase, 129.5, 34, 25, 27)
ax.text(
    142,
    27.2,
    "MuJoCo Silverstone\n5,887 m lap",
    ha="center",
    va="center",
    fontsize=11.5,
    color=INK2,
    linespacing=1.3,
)
ax.text(142, 18.5, "simulator", ha="center", fontsize=10.5, weight="bold", color=BLUE)
for a, b in (
    ((31.6, 46), (34.4, 46)),
    ((62.6, 46), (65.4, 46)),
    ((93.6, 58), (96.4, 58)),
    ((122.6, 30), (126.4, 30)),
):
    arrow(ax, a, b)
ax.annotate(
    "",
    xy=(7.5, 21.4),
    xytext=(153.5, 21.4),
    arrowprops={
        "arrowstyle": "-|>",
        "color": MUTED,
        "lw": 2.0,
        "connectionstyle": "bar,fraction=-0.06",
        "mutation_scale": 20,
    },
)
ax.text(
    80,
    9.0,
    "the car moves → the camera sees a new frame → repeat 50 times a second",
    ha="center",
    fontsize=12.5,
    color=INK2,
)
ax.text(
    5,
    3,
    "Frames from a real drive (198 km/h, braking into a bend). Eye: flyvis model of the FlyWire optic lobe (Lappalainen et al. 2024), pretrained and frozen.",
    fontsize=9.5,
    color=MUTED,
)
fig.savefig(OUT / "slide1_what_the_fly_sees.png", dpi=150)
slides = [fig]

# ---------------------------------------------------------------------------- slide 2
fig, ax = slide()
title(
    ax,
    "How it learned to drive",
    "Trial and error (reinforcement learning), with two helpers that exist only during training",
)
cx, cy, r = 52, 40, 22
loop = [
    ("Drive", "8 copies of the track\nat once, ~1,500 steps/s", 90),
    ("Score", "reward: metres gained,\n−crash, +corner, +lap", -30),
    ("Learn", "PPO nudges the brain\nand policy toward\nwhat scored well", 210),
]
import math  # noqa: E402

pts = []
for name, sub, ang in loop:
    x, y = cx + r * math.cos(math.radians(ang)), cy + r * math.sin(math.radians(ang))
    pts.append((x, y))
    box(
        ax,
        x - 13,
        y - 7.5,
        26,
        15,
        FILL["learn"] if name == "Learn" else FILL["sim"],
        ORANGE if name == "Learn" else BLUE,
    )
    ax.text(x, y + 3.7, name, ha="center", va="center", fontsize=18, weight="bold", color=INK)
    ax.text(x, y - 2.4, sub, ha="center", va="center", fontsize=10.5, color=INK2, linespacing=1.25)
arrow(ax, (pts[0][0] + 13.4, pts[0][1] - 2), (pts[1][0] - 2, pts[1][1] + 7.9), rad=-0.25)
arrow(ax, (pts[1][0] - 6, pts[1][1] - 7.9), (pts[2][0] + 6, pts[2][1] - 7.9), rad=-0.35)
arrow(ax, (pts[2][0] + 2, pts[2][1] + 7.9), (pts[0][0] - 13.4, pts[0][1] - 2), rad=-0.25)
ax.text(
    16,
    58,
    "repeat\nmillions\nof times",
    ha="center",
    va="center",
    fontsize=13,
    color=MUTED,
    linespacing=1.2,
)
# teacher
box(ax, 92, 46, 63, 25, FILL["teach"], ORANGE, ls="--")
ax.text(95, 66.3, "Helper 1: the driving teacher", fontsize=16, weight="bold", color="#7a3f0c")
ax.text(
    95,
    61.8,
    "TRAINING ONLY · never seen by the fly at test time",
    fontsize=10,
    weight="bold",
    color=ORANGE,
)
ax.text(
    95,
    53.2,
    "• knows the car's exact position and speed (the fly doesn't)\n• shows how to steer and when to brake\n• the fly is nudged to copy it, then drives on vision alone\n• drives 4% of practice laps itself, to show unseen corners",
    fontsize=11.2,
    color=INK2,
    va="center",
    linespacing=1.45,
)
arrow(ax, (92, 54), (pts[2][0] + 13.4, pts[2][1] + 2), color=ORANGE, ls="--", rad=0.15)
# coach
box(ax, 92, 14, 63, 25, FILL["coach"], PURPLE)
ax.text(95, 34.3, "Helper 2: Claude reviews the training", fontsize=16, weight="bold", color=PURPLE)
ax.text(
    95,
    29.8,
    "AI COACH · between 1.5-hour training rounds",
    fontsize=10,
    weight="bold",
    color=PURPLE,
)
ax.text(
    95,
    20.4,
    "• reads a report: where the car crashes, which corners pass\n• proposes up to 2 setting changes, with a reason and a test\n• guardrails reject unsafe changes; I can override\n• the next 1.5 h of training uses the new settings",
    fontsize=11.2,
    color=INK2,
    va="center",
    linespacing=1.45,
)
arrow(ax, (92, 24), (pts[1][0] + 13.4, pts[1][1] - 1), color=PURPLE, rad=-0.15)
ax.text(
    5,
    3,
    "One RTX 5090 on the CBU lab · Proximal Policy Optimization (Schulman et al. 2017) · Stanley steering controller + physics speed profile as the teacher",
    fontsize=9.5,
    color=MUTED,
)
fig.savefig(OUT / "slide2_how_it_learned.png", dpi=150)
slides.append(fig)

# ---------------------------------------------------------------------------- slide 3
data = json.loads((HERE / "paper_data.json").read_text())
fig, ax = slide()
title(
    ax,
    "From zero laps to lapping Silverstone",
    "21 training segments over ~32 hours. Each jump came from diagnosing one specific failure.",
)
plot = fig.add_axes([0.07, 0.36, 0.86, 0.43])
best = [d["best_window_m"] or 0 for d in data]
xs = list(range(1, len(best) + 1))
plot.fill_between(xs, best, color="#d7e6f8", zorder=1)
plot.plot(xs, best, color=BLUE, lw=3, marker="o", ms=6, zorder=3)
plot.axhline(5886.8, color=MUTED, ls=":", lw=1.4)
plot.text(1, 5886.8 + 150, "one full lap", fontsize=11, color=INK2)
plot.axhline(1323, color=MUTED, ls="--", lw=1.4)
plot.text(1, 1323 + 150, "team record before", fontsize=11, color=INK2)
for spine in ("top", "right"):
    plot.spines[spine].set_visible(False)
plot.set_ylim(0, 6800)
plot.set_xlim(0.5, len(xs) + 0.5)
plot.set_xticks([])
plot.set_ylabel("average distance per drive (m)", fontsize=12, color=INK2)
plot.set_xlabel("training rounds (1.5 h each) →", fontsize=12, color=INK2)
plot.tick_params(labelsize=11, colors=INK2)
milestones = [  # segment index (1-based), label
    (5, "PPO alone:\nstuck at ~1 km"),
    (9, "teacher added\n(steering + braking)"),
    (13, "stable updates\n(lower learning rate)"),
    (14, "teacher drives some laps\n→ FIRST LAP"),
    (15, "braking counts 5×\n→ T3 falls, laps routine"),
]
for i, (seg, _label) in enumerate(milestones):
    yv = best[seg - 1]
    plot.plot(seg, yv, marker="o", ms=11, mfc=SURFACE, mec=ORANGE, mew=2.5, zorder=4)
    plot.annotate(
        str(i + 1),
        (seg, yv),
        xytext=(0, 14),
        textcoords="offset points",
        ha="center",
        fontsize=12,
        weight="bold",
        color=ORANGE,
    )
y0 = 21
for i, (_seg, label) in enumerate(milestones):
    x = 6 + i * 30.5
    box(ax, x, y0 - 12, 27, 14, "#ffffff", ORANGE, lw=1.6)
    ax.text(x + 2, y0 - 1.2, str(i + 1), fontsize=16, weight="bold", color=ORANGE, va="center")
    ax.text(
        x + 13.5,
        y0 - 5.6,
        label,
        ha="center",
        va="center",
        fontsize=11.5,
        color=INK,
        linespacing=1.3,
    )
total_laps = 650  # job 103 (551) + the first segment of job 123 (105), Nov 6 09:20
ax.text(
    5,
    3,
    f"Now: ~1 lap in every 8 drives · {total_laps}+ laps · best 50-drive average {max(best):,.0f} m · fastest lap 155.7 s (the all-seeing teacher: 152.7 s)",
    fontsize=11,
    color=INK2,
)
fig.savefig(OUT / "slide3_the_journey.png", dpi=150)
slides.append(fig)

with PdfPages(OUT / "formula_fly_diagrams.pdf") as pdf:
    for f in slides:
        pdf.savefig(f)
print("wrote", sorted(p.name for p in OUT.iterdir()))

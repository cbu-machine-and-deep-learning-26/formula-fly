# ruff: noqa: E501  (report prose and figure captions read better unwrapped)
"""Build the Formula Fly technical report (PDF) from the figures and paper_data.json."""

import json
from pathlib import Path

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    CondPageBreak,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
data = json.loads((HERE / "paper_data.json").read_text())

fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for name, file in [
    ("Serif", "DejaVuSerif.ttf"),
    ("Serif-Bold", "DejaVuSerif-Bold.ttf"),
    ("Serif-Italic", "DejaVuSerif-Italic.ttf"),
    ("Sans", "DejaVuSans.ttf"),
    ("Sans-Bold", "DejaVuSans-Bold.ttf"),
]:
    pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-Bold", italic="Serif-Italic")

INK, INK2 = colors.HexColor("#0b0b0b"), colors.HexColor("#52514e")
body = ParagraphStyle(
    "body",
    fontName="Serif",
    fontSize=9.4,
    leading=13.2,
    alignment=TA_JUSTIFY,
    textColor=INK,
    spaceAfter=6,
)
small = ParagraphStyle("small", parent=body, fontSize=8, leading=10.5, alignment=0)
caption = ParagraphStyle(
    "caption",
    parent=body,
    fontName="Serif",
    fontSize=8.1,
    leading=10.6,
    textColor=INK2,
    spaceBefore=3,
    spaceAfter=12,
)
h1 = ParagraphStyle(
    "h1",
    fontName="Sans-Bold",
    fontSize=12.5,
    leading=16,
    spaceBefore=12,
    spaceAfter=6,
    textColor=INK,
    keepWithNext=1,
)
h2 = ParagraphStyle(
    "h2",
    fontName="Sans-Bold",
    fontSize=10.2,
    leading=13,
    spaceBefore=8,
    spaceAfter=4,
    textColor=INK,
    keepWithNext=1,
)
title = ParagraphStyle(
    "title", fontName="Sans-Bold", fontSize=17, leading=22, alignment=TA_CENTER, spaceAfter=8
)
meta = ParagraphStyle(
    "meta", fontName="Sans", fontSize=9.5, leading=13, alignment=TA_CENTER, textColor=INK2
)
abstract = ParagraphStyle(
    "abstract", parent=body, fontSize=9, leading=12.6, leftIndent=28, rightIndent=28
)
cell = ParagraphStyle("cell", fontName="Serif", fontSize=7.4, leading=9.2, textColor=INK)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Sans-Bold", fontSize=7.4)

W = letter[0] - 1.8 * inch


def P(text, style=body):
    return Paragraph(text, style)


def figure(name, width, text, number):
    img = Image(str(FIG / name))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width, width * ratio
    return KeepTogether([img, P(f"<b>Figure {number}.</b> {text}", caption)])


def table(rows, widths, header=True, number=None, text=None):
    cells = [
        [Paragraph(str(c), cellb if (header and i == 0) else cell) for c in row]
        for i, row in enumerate(rows)
    ]
    t = Table(cells, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, INK),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]
    for r in range(1, len(rows)):
        if r % 2 == 0:
            style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f4f3f0")))
    t.setStyle(TableStyle(style))
    parts = [t]
    if number is not None:
        parts = [P(f"<b>Table {number}.</b> {text}", caption), t, Spacer(1, 10)]
    return KeepTogether(parts)


# -- numbers used in the text ---------------------------------------------------------------
total_steps = sum(d["env_steps"] for d in data)
total_drives = sum(d["drives"] for d in data)
total_laps = sum(d["laps"] for d in data)
times = sorted(t for d in data for t in d["lap_times"])
median_lap = times[len(times) // 2]
complete = data[:-1]  # the last segment was still running when the data was taken
best_complete = max(d["best_window_m"] or 0 for d in complete)
last_complete = complete[-1]
first_lap_seg = next(i for i, d in enumerate(data, 1) if d["laps"])
rate_last = last_complete["laps"] / last_complete["drives"]

story = []
story += [
    P("Teaching a Fly with a Connectome Eye to Drive Silverstone", title),
    P(
        "Teacher-guided reinforcement learning from fly vision in a closed sensorimotor loop",
        ParagraphStyle("st", parent=meta, fontSize=10.5, textColor=INK),
    ),
    Spacer(1, 6),
    P("Joseph Russell, with the Formula Fly team · CSCI 4220 Machine and Deep Learning", meta),
    P("Technical report (draft) · November 6, 2026", meta),
    Spacer(1, 14),
]

story.append(
    P(
        f"<b>Abstract.</b> We build a software version of a tethered-fly rig: a simulated fruit fly sees a race track "
        f"through a visual system whose wiring is copied from the FlyWire connectome, and drives a Formula car with what "
        f"it sees. A first-person 96×96 camera on a MuJoCo replica of Silverstone feeds a hexagonal resampler (721 "
        f"ommatidia) and the pretrained, frozen flyvis optic-lobe model; its T4/T5 motion-detector activity (5,768 "
        f"features) passes through a trainable 4,096-neuron recurrent brain model and a small policy head that outputs "
        f"steering, throttle and brake. The policy sees nothing but this fly vision. Proximal policy optimisation alone "
        f"plateaued below a third of a lap, stopped by braking zones it never learned. We describe the diagnosis-driven "
        f"route that took it to its first lap and then to routine lapping: a training-only driving teacher (a Stanley "
        f"steering controller and a physics speed profile, read from privileged car state and imposed only as a loss on "
        f"the policy's mean action), an exploration-noise ceiling, continuity of weights across training segments, a "
        f"trust-region repair, teacher-executed episodes that expose states the policy never reached, and a per-step "
        f"braking weight. Over {len(data)} segments ({total_steps / 1e6:.0f}M environment steps, ~32 h on one RTX 5090) the "
        f"policy went from zero laps to {total_laps} laps, about one lap per {1 / rate_last:.0f} drives by the end; its "
        f"best 50-drive mean distance rose from 1,046 m to {best_complete:,.0f} m (the team's previous record was 1,323 m), "
        f"and its fastest lap was {times[0]:.1f} s against 152.7 s for the privileged teacher at the same settings. An LLM "
        f"(Claude Opus 5.5) reviewed each segment and proposed bounded recipe changes. We are explicit about what this does "
        f"not yet show: one track, one seed, stochastic actions, a synthetic (not connectome) brain, and no control eyes.",
        abstract,
    )
)

story.append(P("1  Introduction", h1))
story.append(
    P(
        "A connectome is wiring, not a trained model. The FlyWire reconstruction of the adult female fruit-fly brain "
        "(139,255 neurons, more than 50 million synapses) [1] and the flyvis model of its optic lobe [2] make it possible "
        "to ask a question no animal experiment can: does a biologically copied wiring diagram help, hurt or not matter "
        "when a network must learn a closed-loop task? flyvis trained only synapse strengths and time constants on that "
        "fixed wiring and reproduced real neural recordings, but it never closed a loop through behaviour; whole-brain "
        "simulations [3] had no learning; the flybody model [4] used a conventional visual encoder. Our project connects "
        "these pieces and tests fly wiring as a prior for driving."
    )
)
story.append(
    P(
        "This report covers the first milestone: getting a policy that reads <i>only</i> the flyvis eye's output to drive "
        "full laps of a simulated Silverstone. That is a prerequisite for the comparisons the project exists for (control "
        "eyes of matched size, a connectome brain, lesion maps), not a substitute for them. Our contributions are: "
        "(i) a working closed loop from a connectome-constrained eye to a race car; (ii) a training recipe that takes it from "
        "zero laps to routine lapping on one GPU in about 32 hours; (iii) a log of the failures we diagnosed and how each "
        "was fixed, with the evidence; and (iv) an LLM-in-the-loop recipe coach whose proposals are bounded by guardrails."
    )
)

story.append(P("2  System", h1))
story.append(
    figure(
        "fig_architecture.png",
        W,
        "The driver. Every frame flows left to right at 50 Hz: camera → hexagonal resampler → flyvis eye (connectome wiring, "
        "frozen) → brain model (synthetic wiring, trained) → policy (trained) → car. The dashed teacher exists only during "
        "training and only shapes the loss; at test time the policy sees nothing but fly vision.",
        1,
    )
)
story.append(P("2.1  Simulator", h2))
story.append(
    P(
        "The practice track is a MuJoCo [5] scene built from Silverstone's centreline and track widths in the TUMFTM "
        "racetrack database [6]: a 5,887 m closed loop, simulated at 50 Hz, with a car model carrying aerodynamic downforce "
        "and a 758 kW powertrain. A drive ends when the car's outer edge passes the kerb by more than 15% of its width, or "
        "when it stays under 30 km/h for 3 s. Training drives start at random points round the lap; 30% start inside "
        "practice zones before hard corners (Section 3.5); evaluation always starts on the grid."
    )
)
story.append(P("2.2  Perception: the flyvis eye", h2))
story.append(
    P(
        "A 96×96 RGB camera at the fly's head position renders the road ahead. A hexagonal resampler turns each frame "
        "into luminance at the 721 columns of flyvis's lattice (the fly's actual resolution, about 2.4° per facet over a 75° "
        "field). The pretrained flyvis network [2] (task-optimised ensemble member flow/0000/000; about 45,000 neurons in "
        "64 cell types, wired from FlyWire) integrates these inputs over time. It stays frozen. We read out the eight "
        "elementary-motion-detector types T4a–d and T5a–d at all 721 columns, giving 5,768 features per frame. Figure 2 "
        "shows a frame of this pipeline during a drive."
    )
)
story.append(
    figure(
        "fig_fly_view.jpg",
        W * 0.9,
        "What the policy works from, at 44 s into a 5,002 m drive (198 km/h, braking into a bend). Inset left: the luminance "
        "the eye's 721 lenses receive. Inset right: the T4/T5 motion cells' response relative to the eye at rest (hue is "
        "the direction of motion, brightness its strength). The chase camera behind the car is for the viewer only.",
        2,
    )
)
story.append(P("2.3  Brain model and policy", h2))
story.append(
    P(
        "Between the eye and the policy sits a 4,096-neuron leaky rate network with three populations: a compass ring "
        "(a ring attractor in which each cell excites its near neighbours and inhibits the cell opposite), a steering "
        "population and a descending population, connected by sparse edges of fixed in-degree. Its 32 descending outputs are "
        "the policy's input. Trainable are the strengths of the existing edges, a bias and a time constant per neuron. "
        "<b>This wiring is synthetic: it is shaped like a central complex but not copied from FlyWire.</b> The only "
        "connectome-derived component in this report is the eye. The policy is a two-layer 64×64 tanh MLP with a Gaussian "
        "over raw actions and a separate value head; features are normalised with running statistics."
    )
)

story.append(P("3  Learning method", h1))
story.append(
    figure(
        "fig_training_system.png",
        W,
        "The training system. Each 1.5 h segment runs PPO on eight copies of the track (one worker process each; the eye, "
        "brain and policy run batched on the GPU). Between segments, a digest of the segment's drives is reviewed by "
        "Claude Opus 5.5, guardrails check its proposals, and the next segment continues from the latest weights.",
        3,
    )
)
story.append(P("3.1  Reward", h2))
story.append(
    P(
        "The environment computes a lap-time reward per step, in metres, then scales it by 0.01: forward progress weighted by "
        "speed relative to the pace of a 105 s lap (weight capped at 2); minus 18 m for any crash or stall; plus 100 m each "
        "time a corner is completed (once per corner per lap); plus a lap bonus. Two properties are designed in and checked "
        "in tests: no step that moves forward is worth less than zero, and slowing down to delay a crash never pays. The "
        "second bounds the crash penalty to about 18.4 m at the discount used."
    )
)
story.append(P("3.2  Optimisation", h2))
story.append(
    P(
        "We use PPO [7] with generalised advantage estimation [8]: 4,096 environment steps per update (512 per track), 32 "
        "minibatches, up to 10 epochs stopped early when the approximate KL divergence exceeds 0.0075, discount 0.997 (a "
        "6.7 s horizon at 50 Hz), λ 0.98, clip 0.2, entropy bonus 0.001 and, from segment 12 on, learning rate 2×10⁻⁵. "
        "Eight tracks gave about 1,500 environment steps per second; with eight CPU cores per job, rendering is the "
        "bottleneck (the GPU ran at about 36% utilisation)."
    )
)
story.append(P("3.3  Coached segments", h2))
story.append(
    P(
        "Training runs as a sequence of 1.5 h segments. After each, a digest (corner pass rates, where drives end and why, "
        "reward-term shares, PPO health) is sent to Claude Opus 5.5 at maximum reasoning effort, which returns a diagnosis "
        "and up to four proposals of at most two knob changes each, with a hypothesis and a success test. Guardrails reject "
        "any change outside fixed bounds or that breaks the crash-penalty bound, and the first accepted proposal becomes the "
        "next segment's recipe, in the spirit of Eureka [9] but with a person able to override it through a file. Each "
        "segment warm-starts from the previous segment's latest weights; the best-scoring 50-drive window is kept "
        "separately as the record."
    )
)
story.append(P("3.4  The driving teacher (training only)", h2))
story.append(
    P(
        "The teacher reads privileged state the policy never sees: the car's position along the track, speed, lateral offset "
        "and heading error. Its steering is a Stanley controller [10], wheel angle = −k<sub>h</sub>·heading − "
        "atan(k<sub>l</sub>·lateral / (v + 1)), as a share of the steering lock. Its pedals follow a point-mass speed profile "
        "along the centreline (lateral grip 4.4 g at 250 km/h with downforce, braking at 3.7 g), at 75% of the profile read "
        "0.6 s ahead: brake in proportion to the excess speed, throttle in proportion to the shortfall. On its own the "
        "teacher laps in 135.6 s at 85% of the profile and 152.7 s at the final 75% / 0.6 s setting."
    )
)
story.append(
    P(
        "The teacher acts on learning in three ways, all in training only. (a) A squared-error loss between the policy's "
        "<i>mean</i> action and the teacher's targets is added to the PPO loss (pedals ×2.0, steering ×0.5), so exploration "
        "noise stays PPO's. The loss is one-sided at ±1: a released pedal only penalises a mean above it, a full pedal "
        "only a mean short of it. (b) Pedal error counts five times on steps where the teacher brakes. (c) In 4% of episodes "
        "the trainer executes the teacher's controls instead of the policy's; those steps are masked out of the PPO loss, kept "
        "in the teacher loss, and the drives are excluded from every score. As in DAgger [11], the loss is applied on the "
        "states the policy itself visits; (c) adds states it had never reached."
    )
)
story.append(P("3.5  Curriculum and exploration", h2))
story.append(
    P(
        "30% of training starts are placed in four practice zones (two before T3, one each before T5 and T10), from which a "
        "standing start still reaches the speed that makes the corner hard (for example 129–188 km/h at T3's second apex, "
        "which needs about 45–56 km/h). On warm start the policy's action noise is capped at σ ≈ 0.30 (log σ ≤ −1.2); "
        "it had drifted to about 0.95 on every control."
    )
)

story.append(P("4  Development: what failed, and why", h1))
story.append(
    P(
        "The recipe above was not designed up front. It was assembled one diagnosis at a time over 21 segments, each "
        "change motivated by evidence from replays (driving a checkpoint step by step and recording speed, line and pedals) "
        "or from the drive logs. Table 1 lists the sequence. Because changes were made one after another on a single run, "
        "the contribution of each is suggested by the timing, not isolated by ablation (Section 6)."
    )
)
dev = [
    ["#", "What we saw", "Evidence", "Change", "Effect"],
    [
        "1",
        "PPO alone plateaus below a third of a lap",
        "Best windows 1,000–1,270 m; T3 and T10 (Vale) passed in ~0.1% of arrivals",
        "Practice zones before T3, T5, T10",
        "No change: 0 passes of T3 or T10 in 1,660 tries",
    ],
    [
        "2",
        "It arrives far too fast",
        "Crashes at the same metre of T3 and Vale at 190–200 km/h; target ~120 / ~106 km/h",
        "Pedal teacher (MSE on mean throttle/brake)",
        "Entry speeds fell, but 382 of 600 drives stalled",
    ],
    [
        "3",
        "Released-pedal target too close to pressing",
        "Target −0.5 with σ≈0.7 noise pressed the brake ~25% of steps",
        "One-sided loss at ±1",
        "Stalls fell to ~1 in 500",
    ],
    [
        "4",
        "Steering was noise",
        "Steer flipped between full lock; mean action crashed within 2 s; deterministic eval ended at ~550 m",
        "Stanley steering teacher",
        "Car holds within ~1.5 m of the centreline",
    ],
    [
        "5",
        "Racing-line profile wrong for a centreline follower",
        "Teacher alone crashed at T7 at 231 km/h",
        "Speed profile along the centreline",
        "Teacher alone laps in 135.6 s",
    ],
    [
        "6",
        "Noise swamped a good mean",
        "Policy σ ≈ 0.95 per control",
        "Noise ceiling, σ ≈ 0.30",
        "Mean behaviour visible in drives",
    ],
    [
        "7",
        "Each segment threw away the teacher's progress",
        "Warm start from best-scoring window = pre-teacher policy",
        "Warm start from latest weights",
        "Progress compounds across segments",
    ],
    [
        "8",
        "Brakes ~1–1.5 s late",
        "Replays at T3/T10: braking starts after the target speed is already passed",
        "Teacher at 75% of profile, 0.6 s lookahead",
        "T8 23%→57%, Vale 2%→7% within a segment",
    ],
    [
        "9",
        "Unstable updates",
        "approx_kl up to 0.52 against a 0.0075 target",
        "Learning rate 2×10⁻⁵ (coach proposal)",
        "Best window 1,779→2,449 m; T8 96%, Vale 42%",
    ],
    [
        "10",
        "T3's second apex never reached",
        "In ~70,000 drives the policy never got past T3; its inside and exit were absent from the data",
        "Teacher-driven episodes (2–4%), zone at 920–970 m",
        f"First lap, {times[0]:.1f} s (segment {first_lap_seg}); T3 still <1%",
    ],
    [
        "11",
        "Braking states are rare in the loss",
        "Drives from the new zone all crashed at 1,043 m at ~140 km/h",
        "Pedal error ×5 where the teacher brakes",
        "T3 0.7%→11% in 15 min; 50 laps that segment",
    ],
]
story.append(
    table(
        dev,
        [0.28 * inch, 1.17 * inch, 1.92 * inch, 1.33 * inch, 1.95 * inch],
        number=1,
        text="Development log. Each row is a failure we diagnosed, the evidence for it, the change made, and what followed.",
    )
)
story.append(
    P(
        "Two further bugs are worth recording because they produced numbers that looked plausible. The coach's digest counted "
        "teacher-driven episodes, so its view of laps and corner rates mixed the teacher's driving with the policy's; and "
        'the loop\'s own segment summary reported teacher laps as laps (for example "79 laps" in a segment with zero policy '
        "laps). Both now filter by an explicit flag. All figures and tables in this report use policy drives only."
    )
)

story.append(CondPageBreak(3.6 * inch))
story.append(P("5  Results", h1))
story.append(
    figure(
        "fig_best_window.png",
        W,
        "Best 50-drive mean distance per segment (uniform starts, policy drives only; the lab's standard score). Phases: "
        "A, PPO with the coach; B, corner practice; C, pedal teacher; D, full driving teacher with the later changes in "
        "Table 1. The hollow last point is a segment still running when the data was taken.",
        4,
    )
)
story.append(
    figure(
        "fig_corners.png",
        W,
        "Share of arrivals that got through five key corners, per segment. T3 is two corners in one (a 56 km/h right, then a "
        "40 km/h full-lock left near 1,040 m) and was the last to fall.",
        5,
    )
)
story.append(
    figure(
        "fig_laps.png",
        W,
        "Complete laps by the policy per segment. None in the first 13 segments (about 21.5 h of wall clock, 00:19 to 21:50 on Nov 5); then 2, 50, 85, 83, 103, 104, "
        "109 per segment.",
        6,
    )
)
if (FIG / "fig_t3_traces.png").exists():
    story.append(
        figure(
            "fig_t3_traces.png",
            W,
            "Speed and lateral offset through T3 (shaded) from a standing start at 500 m, sampled actions, four seeds each. "
            "Before the teacher (orange; the 1,272 m checkpoint) the policy rides about 5 m off the centreline at 125–150 km/h "
            "and goes off at 890–900 m (×) in all four seeds. After training (blue; segment 20) it holds the centreline, brakes "
            "to the corner's speed and completes T3 in three of four seeds (one crash at the second apex, 1,044 m). It is also "
            "far slower than the teacher (aqua) on the approach, about 100 km/h where the teacher reaches 190, which is where "
            "most of its lap time is lost.",
            7,
        )
    )
story.append(
    figure(
        "fig_lap_times.png",
        W * 0.95,
        f"Lap times of all {len(times)} policy laps. Median {median_lap:.1f} s. The two fastest ({times[0]:.1f} s and "
        f"{times[1]:.1f} s) came before the braking weight made the policy more cautious; the privileged teacher laps in "
        "152.7 s at the same settings.",
        8,
    )
)

seg_rows = [
    [
        "Seg.",
        "Phase",
        "Drives",
        "Teacher drives",
        "Policy laps",
        "Best window (m)",
        "T3",
        "T10 (Vale)",
        "Notable change",
    ]
]
notes = {
    1: "PPO from scratch",
    2: "entropy 0.001",
    3: "λ 0.98",
    4: "corner bonus 100",
    5: "pace 121 s",
    6: "practice zones",
    7: "pedal teacher",
    8: "one-sided loss",
    9: "full teacher, ×0.5",
    10: "σ cap, pedals ×2",
    11: "75%, 0.6 s",
    12: "teacher drives 2%",
    13: "lr 2e-5",
    14: "4%, zone 920–970",
    15: "brake ×5",
}
for i, d in enumerate(data, 1):
    pct = lambda v: "–" if v is None else f"{100 * v:.0f}%"  # noqa: E731
    seg_rows.append(
        [
            i,
            d["phase"][0],
            f"{d['drives']:,}",
            d["teacher_drives"],
            d["laps"],
            f"{d['best_window_m']:,.0f}" if d["best_window_m"] else "–",
            pct(d["corners"]["T3"]),
            pct(d["corners"]["T10"]),
            notes.get(i, ""),
        ]
    )
story.append(
    table(
        seg_rows,
        [
            0.35 * inch,
            0.47 * inch,
            0.55 * inch,
            0.6 * inch,
            0.55 * inch,
            0.75 * inch,
            0.45 * inch,
            0.6 * inch,
            1.43 * inch,
        ],
        number=2,
        text="Every segment, chronologically (policy drives only; the last was still running).",
    )
)
story.append(
    P(
        f"In total the policy made {total_drives:,} training drives over {total_steps / 1e6:.0f}M environment steps and "
        f"completed {total_laps} laps. In the last complete segment {last_complete['laps']} of {last_complete['drives']:,} "
        f"drives ({100 * rate_last:.0f}%) were full laps, T3 was passed on {100 * last_complete['corners']['T3']:.0f}% of "
        f"arrivals and Vale on {100 * last_complete['corners']['T10']:.0f}%; the best 50-drive window of a complete segment "
        f"was {best_complete:,.0f} m, about {100 * best_complete / 5886.8:.0f}% of a lap per drive on average."
    )
)

story.append(CondPageBreak(1.6 * inch))
story.append(P("6  Limitations", h1))
for text in [
    "<b>One track.</b> Every result is on Silverstone, the only track the policy has seen. A policy that reads only vision "
    "can still memorise a place by its look (a building, a stand of trees before a braking zone). Whether it reads the "
    "road or remembers the circuit is untested.",
    "<b>Stochastic actions.</b> All numbers come from training drives with exploration noise (σ ≈ 0.3). The deterministic "
    "(mean-action) policy has not been re-evaluated since the teacher; before it, deterministic drives ended at ~550 m.",
    "<b>One seed, no ablations.</b> Changes were made sequentially on one run, so their individual effects are not "
    "isolated; the attribution in Table 1 is by timing.",
    "<b>Teacher-shaped behaviour.</b> The policy learned largely by imitating a privileged demonstrator. It drives on "
    "vision alone, but it did not discover driving by reinforcement alone, and the teacher has not been faded out.",
    "<b>Synthetic brain; no control eyes.</b> The 4,096-neuron brain is not FlyWire wiring, and the matched-size control "
    "eyes (CNN, random projection, degree-matched shuffled connectome) have not been trained with this recipe. The "
    "project's central question, whether connectome wiring helps, is therefore not yet addressed.",
    "<b>Mixed authorship of the recipe.</b> Some changes were proposed by the LLM coach, some by the human operator, and "
    "several of the coach's proposals were overridden; the coach's contribution is not separately measured.",
]:
    story.append(
        P(
            "• " + text,
            ParagraphStyle("li", parent=body, leftIndent=10, firstLineIndent=-8, alignment=0),
        )
    )

story.append(CondPageBreak(1.6 * inch))
story.append(P("7  Next steps", h1))
for text in [
    "Deterministic evaluation from the grid, so the policy's own driving is measured without exploration noise.",
    "Generalisation: a mirrored Silverstone and held-out TUMFTM circuits (e.g. Monza, Hungaroring, Suzuka, Spa), and a "
    "probe of whether the brain's state encodes position on the lap (memory) or the curvature ahead (seeing).",
    "Multi-track training with randomised scenery, the same teacher schedule for every eye condition, and the "
    "matched-size control eyes, to answer RQ1.",
    "Fading the teacher, then replacing the synthetic brain with FlyWire central-complex and descending-neuron wiring "
    "(RQ2), and a cell-type lesion map (RQ3).",
    "Recording every lap's seed and controls so any lap can be replayed and filmed exactly.",
]:
    story.append(
        P(
            "• " + text,
            ParagraphStyle("li2", parent=body, leftIndent=10, firstLineIndent=-8, alignment=0),
        )
    )

story.append(P("Acknowledgements", h1))
story.append(
    P(
        "Training ran on the CBU Compute Lab's RTX 5090 machines. Development was carried out with Claude Code (Claude Opus "
        "5.5) as an assistant, and the between-segment reward coach uses Claude Opus 5.5 through the Anthropic API. The car, "
        "track and evaluation code build on the Formula Fly team's practice-track environment."
    )
)

story.append(CondPageBreak(1.6 * inch))
story.append(P("References", h1))
refs = [
    "Dorkenwald, S. et al. Neuronal wiring diagram of an adult brain. <i>Nature</i> (2024).",
    "Lappalainen, J. K. et al. Connectome-constrained networks predict neural activity across the fly visual system. <i>Nature</i> (2024).",
    "Shiu, P. K. et al. A Drosophila computational brain model reveals sensorimotor processing. <i>Nature</i> (2024).",
    "Vaxenburg, R. et al. Whole-body physics simulation of fruit fly locomotion. <i>Nature</i> (2025).",
    "Todorov, E., Erez, T. &amp; Tassa, Y. MuJoCo: A physics engine for model-based control. <i>IROS</i> (2012).",
    "Heilmeier, A. et al. TUMFTM racetrack-database. github.com/TUMFTM/racetrack-database.",
    "Schulman, J. et al. Proximal policy optimization algorithms. arXiv:1707.06347 (2017).",
    "Schulman, J. et al. High-dimensional continuous control using generalized advantage estimation. <i>ICLR</i> (2016).",
    "Ma, Y. J. et al. Eureka: Human-level reward design via coding large language models. <i>ICLR</i> (2024).",
    "Hoffmann, G. M., Tomlin, C. J., Montemerlo, M. &amp; Thrun, S. Autonomous automobile trajectory tracking for off-road driving. <i>American Control Conference</i> (2007).",
    "Ross, S., Gordon, G. &amp; Bagnell, D. A reduction of imitation learning and structured prediction to no-regret online learning. <i>AISTATS</i> (2011).",
]
for i, r in enumerate(refs, 1):
    story.append(
        P(
            f"[{i}] {r}",
            ParagraphStyle("ref", parent=small, leftIndent=14, firstLineIndent=-14, spaceAfter=3),
        )
    )

story.append(PageBreak())
story.append(P("Appendix A: final recipe", h1))
hp = [
    ["Component", "Setting"],
    [
        "Camera / eye",
        "96×96 RGB at 50 Hz → 721-column hex lattice → flyvis flow/0000/000 (frozen); readout T4a–d, T5a–d (5,768)",
    ],
    [
        "Brain",
        "4,096 neurons (compass ring, steering, descending), synthetic sparse wiring, 32 outputs; trained",
    ],
    [
        "Policy",
        "MLP 64×64 tanh, Gaussian raw actions, initial mean (0, 0.4, −0.6), log σ ≤ −1.2 on warm start",
    ],
    [
        "PPO",
        "8 tracks × 512 steps = 4,096 per update; 32 minibatches; ≤10 epochs; target KL 0.0075; γ 0.997; λ 0.98; clip 0.2; entropy 0.001; lr 2×10⁻⁵ (annealed); grad clip 0.5",
    ],
    [
        "Reward",
        "Lap-time reward: pace weight cap 2 at a 105 s lap; crash/stall −18 m; corner +100 m; lap bonus; scale 0.01",
    ],
    [
        "Episodes",
        "max 15,000 steps (5 min); track limit 15% of car width past the kerb; stall under 30 km/h for 3 s",
    ],
    [
        "Curriculum",
        "start_focus share 0.3 over zones 470–620, 920–970, 1,290–1,700, 4,800–5,200 m (not scored)",
    ],
    [
        "Teacher",
        "Stanley (k_l = k_h = 1) + centreline speed profile at 75%, 0.6 s lookahead, 5 m/s per full pedal; pedals ×2.0, steering ×0.5, braking steps ×5; executes 4% of episodes (masked from PPO, not scored)",
    ],
    [
        "Segments",
        "1.5 h each; warm start from the latest weights; record kept separately; Claude Opus 5.5 review at max effort between segments",
    ],
]
story.append(
    table(hp, [1.1 * inch, 5.6 * inch], number=3, text="The recipe at the end of the run.")
)
story.append(P("Appendix B: where everything is", h1))
story.append(
    P(
        "Code (uncommitted at the time of writing): <font name='Sans'>fly_driver/training/teacher.py</font>, "
        "<font name='Sans'>vector_train.py</font>, <font name='Sans'>ppo.py</font>, <font name='Sans'>fly_driver/coach/</font>, "
        "<font name='Sans'>scripts/coach_loop.py</font>, <font name='Sans'>scripts/teacher_lap.py</font>. Run logs: "
        "<font name='Sans'>~/formula-fly/runs/</font> on the CBU lab. Lap and record weights: "
        "<font name='Sans'>runs/first_lap_20261105/</font> (lab) and <font name='Sans'>weights/first_lap_20261105/</font> "
        "(Mac). This report's figures are generated by <font name='Sans'>paper/make_figures.py</font> from "
        "<font name='Sans'>paper/paper_data.json</font>, itself produced by <font name='Sans'>lab_logs/paper_data.py</font> "
        "from the episode logs.",
        body,
    )
)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Sans", 7.5)
    canvas.setFillColor(INK2)
    canvas.drawCentredString(
        letter[0] / 2, 0.5 * inch, f"Formula Fly · technical report draft · {doc.page}"
    )
    canvas.restoreState()


out = HERE / "formula_fly_technical_report.pdf"
SimpleDocTemplate(
    str(out),
    pagesize=letter,
    leftMargin=0.9 * inch,
    rightMargin=0.9 * inch,
    topMargin=0.85 * inch,
    bottomMargin=0.85 * inch,
    title="Teaching a Fly with a Connectome Eye to Drive Silverstone",
    author="Joseph Russell",
).build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", out)

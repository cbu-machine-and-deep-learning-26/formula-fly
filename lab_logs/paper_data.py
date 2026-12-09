"""Per-segment summary of every training segment from Nov 5-6 2026, for the write-up. Policy drives only."""
import csv
import json
import statistics as st
from pathlib import Path

import yaml

from fly_driver.training import lab

L = 5886.8
CORNERS = {"T1": (370, 465), "T3": (855, 1115), "T5": (1895, 2310), "T8": (3590, 4230), "T10": (5485, 5810)}
RUNS = [("coached_20261105_s0", "A: PPO from scratch")]
RUNS += [(f"coached_20261105b_s{i}", "A: PPO + coach") for i in range(4)]
RUNS += [("lap_push_20261105_s0", "B: corner practice")]
RUNS += [("lap_teacher_20261105_s0", "C: pedal teacher (two-sided)"), ("lap_teacher_20261105_s1", "C: pedal teacher (one-sided)")]
RUNS += [(f"lap_teacher_20261105_fallback_s{i}", "D: full teacher") for i in range(20)]

LOOPS = ["coached_20261105", "coached_20261105b", "lap_push_20261105", "lap_teacher_20261105", "lap_teacher_20261105_fallback"]
starts = {}
for loop in LOOPS:
    path = Path("runs") / loop / "coach_loop.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            e = json.loads(line)
            if e.get("event") == "segment_start":
                starts[f"{loop}_s{e['segment']}"] = e["time"]

out = []
for name, phase in RUNS:
    d = Path("runs") / name / "seed_0"
    if not (d / "episodes.csv").exists():
        continue
    rows = [r for r in csv.DictReader(open(d / "episodes.csv")) if r.get("teacher_driven") != "True" and r.get("distance_m")]
    teacher_rows = sum(1 for r in csv.DictReader(open(d / "episodes.csv")) if r.get("teacher_driven") == "True")
    updates = list(csv.DictReader(open(d / "updates.csv")))
    drives = [x for x in lab.read_drives(d) if not x.teacher_driven]
    window = lab.best_window(drives, lab.saved_checkpoints(d))
    uniform = [float(r["distance_m"]) for r in rows if r["start_focused"] != "True"]
    laps = sorted(float(r["lap_time_s"]) for r in rows if r["lap_complete"] == "True" and r["lap_time_s"])
    corners = {}
    for c, (a, b) in CORNERS.items():
        arrived = passed = 0
        for r in rows:
            s, dist = float(r["start_m"]), float(r["distance_m"])
            ra, rb = (a - s) % L, (b - s) % L
            if 0 < ra < rb and dist >= ra:
                arrived += 1
                passed += dist >= rb
        corners[c] = None if arrived < 20 else passed / arrived
    cfg = yaml.safe_load(open(d / "config.yaml"))
    ppo, env = cfg["ppo"], cfg["env"]["params"]
    kls = [float(u["approx_kl"]) for u in updates if u.get("approx_kl")]
    out.append({
        "name": name, "phase": phase, "start": starts.get(name),
        "env_steps": int(updates[-1]["env_steps"]) if updates else 0, "updates": len(updates),
        "drives": len(rows), "teacher_drives": teacher_rows, "laps": len(laps), "lap_times": laps,
        "best_window_m": window.score if window else None,
        "uniform_mean_m": st.mean(uniform) if uniform else None,
        "longest_m": max(uniform) if uniform else None,
        "corners": corners,
        "kl_p95": sorted(kls)[int(0.95 * (len(kls) - 1))] if kls else None,
        "recipe": {
            "teacher_coef": ppo.get("teacher_coef", 0.0), "teacher_steer_coef": ppo.get("teacher_steer_coef", 0.0),
            "fraction": ppo.get("teacher_speed_fraction"), "lookahead": ppo.get("teacher_lookahead_s"),
            "lr": ppo["learning_rate"], "entropy": ppo["entropy_coef"], "gae_lambda": ppo["gae_lambda"],
            "init_log_std": cfg["policy"].get("init_log_std"), "corner_bonus": env["reward"].get("corner_bonus_m"),
            "teacher_drive": (env.get("teacher_drive") or {}).get("share", 0.0),
            "brake_weight": (env.get("teacher_weights") or {}).get("brake", 1.0),
            "focus_share": (env.get("start_focus") or {}).get("share", 0.0),
        },
    })
    print(f"{name:42s} drives {len(rows):6d} laps {len(laps):4d} best {out[-1]['best_window_m'] or 0:7.0f} T3 {corners['T3']}")
Path("lab_logs/paper_data.json").write_text(json.dumps(out, indent=1))

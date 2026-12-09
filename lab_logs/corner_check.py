"""One line: laps, uniform mean distance, and pass rates at the key corners for a run's newest segment."""
import csv
import glob
import sys

L = 5886.8
CORNERS = {"T1": (370, 465), "T3": (855, 1115), "T5": (1895, 2310), "T8": (3590, 4230), "T10": (5485, 5810)}
prefix = sys.argv[1]
runs = sorted(glob.glob(f"runs/{prefix}_s*/seed_0/episodes.csv"), key=lambda p: int(p.split("_s")[-1].split("/")[0]))
if not runs:
    print("no segments yet")
    sys.exit()
path = runs[-1]
rows = [r for r in csv.DictReader(open(path)) if r.get("distance_m") and r.get("teacher_driven") != "True"]
recent = rows[-1500:]
laps_total = sum(r["lap_complete"] == "True" for r in rows)
uniform = [float(r["distance_m"]) for r in recent if r["start_focused"] != "True"]
parts = []
for name, (a, b) in CORNERS.items():
    arrived = passed = 0
    for r in recent:
        if not r["start_m"]:
            continue
        s, d = float(r["start_m"]), float(r["distance_m"])
        ra, rb = (a - s) % L, (b - s) % L
        if 0 < ra < rb and d >= ra:
            arrived += 1
            passed += d >= rb
    parts.append(f"{name} {passed}/{arrived}")
brake = ""
try:
    upd = list(csv.DictReader(open(path.replace("episodes.csv", "updates.csv"))))
    brake = f" mean_brake {float(upd[-1]['mean_brake']):.2f}"
except Exception:
    pass
print(
    f"{path.split('/')[1]}: drives {len(rows)} LAPS {laps_total} | last {len(recent)}: uniform mean "
    f"{sum(uniform) / max(len(uniform), 1):.0f} m, longest {max(uniform, default=0):.0f} m | "
    + ", ".join(parts) + brake
)

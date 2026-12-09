"""Find a filmed lap's start in the replay scan that scripts/ac_view_app writes.

    python scripts/ac_find_replay_lap.py logs/replay_scan.csv <started_m> <track length m>

The scan (logs/replay_scan.csv) has every 33rd replay frame's place on the track spline and speed.
The lap is the last start from rest near the drive's start (``started_m`` in logs/film/lap.json);
its frame is printed as ``LAP_FRAME n`` (-1 if none), for the app's ``play`` command.
"""

import sys

import numpy as np

d = np.genfromtxt(sys.argv[1], delimiter=",", names=True)
frame, spline, speed = d["frame"], d["spline"], d["speed_kmh"]
start = float(sys.argv[2]) / float(sys.argv[3])
moving = speed > 3
starts = [i for i in range(1, len(d)) if moving[i] and not moving[i - 1]]
for i in starts[-8:]:
    j = next((k for k in range(i, len(d)) if not moving[k]), len(d))
    print(
        f"start frame {int(frame[i - 1])} spline {spline[i - 1]:.4f}",
        f"moving {frame[j - 1] - frame[i]:.0f} frames",
        flush=True,
    )
good = [i for i in starts if abs(spline[i - 1] - start) < 0.01]
print("LAP_FRAME", int(frame[good[-1] - 1]) if good else -1)

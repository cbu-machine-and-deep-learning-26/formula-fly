"""Filming: the cockpit fly's poses for AC's replay of the lap ``scripts/ac_film_lap.py`` drove.

    python scripts/cockpit/replay_pose_track.py runs/ac_trees/best/policy_best.pt

Reads ``logs/film/lap.npz`` and runs the checkpoint's eye and brain over its frames again, on
the CPU (:mod:`fly_driver.cockpit.replay_pose`). Writes ``logs/film/replay_pose.csv``, which
the Fly Pose app (``scripts/cockpit/fly_pose/``) reads when a replay starts. About 5 minutes.
"""

import os

# The trainer and AC on this PC own the GPU. Set before torch loads, so flyvis also picks the
# CPU. Not "": Windows takes an empty variable as unset, and CUDA then sees the GPU.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

W = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(W))
from fly_driver.cockpit.live_pose import LIMITS_DEG  # noqa: E402
from fly_driver.cockpit.replay_pose import drive_poses, replay_pose_rows  # noqa: E402
from fly_driver.interface import FRAME_RATE_HZ, FRAME_SHAPE  # noqa: E402
from fly_driver.training.config import TrainConfig  # noqa: E402
from fly_driver.training.train import load_driver  # noqa: E402

torch.set_num_threads(2)  # training on the same PC must keep its 50 Hz
config = TrainConfig.from_yaml(W / "fly_driver/configs/train_flyvis_cx_ac_lap.yaml")
camera = SimpleNamespace(frame_shape=FRAME_SHAPE, frame_rate_hz=FRAME_RATE_HZ)
driver = load_driver(config, sys.argv[1], camera, device="cpu")
lap = np.load(W / "logs/film/lap.npz")
rows = lap["rows"]  # t, lap metres, speed, steer, throttle, brake, lap time
poses, chosen = drive_poses(driver, lap["frames"], rows[:, 3:6])

# The drive sampled its actions round the policy's mean, so a re-run that follows the same
# brain states gives means that go with the recorded steer, most closely with no shift.
mean_steer = np.array([control.steer for control in chosen])
for shift in (-2, -1, 0, 1, 2):
    r = np.corrcoef(np.roll(mean_steer, shift)[2:-2], rows[2:-2, 3])[0, 1]
    print(f"re-run steer against the recorded steer, shifted {shift:+d} steps: r={r:.3f}")

out = W / "logs/film/replay_pose.csv"
track = replay_pose_rows(rows[:, 1], poses)
header = "spline," + ",".join(name.removesuffix("_deg") for name in LIMITS_DEG)
np.savetxt(out, track, fmt=["%.7f"] + ["%.3f"] * 8, delimiter=",", header=header, comments="")
print(f"POSE TRACK {out}: {len(track)} of {len(rows)} steps, spline {track[0, 0]:.5f} on")

"""The replay's pose track: the poses the live stream would have sent, found by place."""

from __future__ import annotations

import numpy as np
import pytest

from fly_driver.brains.populations import PopulationCounts
from fly_driver.cockpit.live_pose import FlyPose
from fly_driver.cockpit.pose_stream import PoseStream
from fly_driver.cockpit.replay_pose import GUARD_M, drive_poses, replay_pose_rows
from fly_driver.interface import ControlVector

POPULATIONS = PopulationCounts(compass=812, steering=3252, descending=32)
LENGTH_M = 1000.0


class _Brain:
    populations = POPULATIONS

    def __init__(self) -> None:
        self.steps = 0

    def rates(self) -> np.ndarray:
        rates = np.zeros(POPULATIONS.total, dtype=np.float32)
        rates[self.steps % POPULATIONS.compass] = 1.0  # the bump moves on every step
        return rates


class _Driver:
    def __init__(self) -> None:
        self.brain = _Brain()
        self.seen: list[int] = []

    def reset(self, seed: int | None = None) -> None:
        self.brain.steps = 0

    def act(self, frame: np.ndarray) -> ControlVector:
        self.seen.append(int(frame[0, 0, 0]))
        self.brain.steps += 1
        return ControlVector.neutral()


def _lap() -> np.ndarray:
    """Lap metres of a drive from rest at 300 m, once round and 30 m on, 2 m a step."""
    driven = np.concatenate([np.zeros(4), np.arange(1, 516) * 2.0])
    return (300.0 + driven) % LENGTH_M


def _shown(track: np.ndarray, spline: float) -> int:
    """The row scripts/cockpit/fly_pose/fly_pose.lua shows for a car at ``spline``."""
    if spline < track[0, 0]:
        spline += 1.0
    return max(int(np.searchsorted(track[:, 0], spline, side="right")) - 1, 0)


def test_the_rerun_shows_each_frame_twice_and_poses_as_the_live_stream_does() -> None:
    controls = np.random.default_rng(0).uniform(0, 1, (7, 3))
    frames = np.arange(4, dtype=np.uint8)[:, None, None, None] * np.ones((1, 2, 2, 3), np.uint8)
    driver = _Driver()
    poses, chosen = drive_poses(driver, frames, controls)
    # Step 2k + 1 saw frame k live; step 2k + 2 sees it again, and step 0 borrows frame 0.
    assert driver.seen == [0, 0, 0, 1, 1, 2, 2]
    assert chosen == [ControlVector.neutral()] * 7

    live, brain = PoseStream(port=9), _Brain()  # the discard port
    for step, control in enumerate(controls):
        brain.steps = step + 1
        assert poses[step] == live.publish(ControlVector(*control), brain)
    live.close()
    assert poses[3].head_yaw_deg != poses[4].head_yaw_deg  # the brain moved it, not the legs


def test_a_place_on_the_track_finds_the_pose_sent_there() -> None:
    metres = _lap()
    poses = [FlyPose(wheel_deg=float(step)) for step in range(len(metres))]
    track = replay_pose_rows(metres, poses)

    assert np.all(np.diff(track[:, 0]) >= 0)
    assert track[0, 0] == pytest.approx((300.0 - GUARD_M) / LENGTH_M)
    assert track[-1, 0] < track[0, 0] + 1.0  # one lap: no place names two poses
    # Pose i went out before step i moved the car: it shows from where step i - 1 ended.
    assert track[100, 0] == pytest.approx(metres[99] / LENGTH_M)
    assert _shown(track, (metres[99] + 1.0) / LENGTH_M) == 100
    # Past the line the spline starts again at 0; the track counts on past 1.
    assert metres[400] < 300.0
    assert track[_shown(track, (metres[400] + 1.0) / LENGTH_M), 1] == 401
    # Parked at the start, a rounding error either way is still the start, not the lap's end.
    assert _shown(track, (300.0 - 0.01) / LENGTH_M) == 0
    assert _shown(track, (300.0 + 0.01) / LENGTH_M) == 4


def test_a_drive_that_never_crosses_the_line_is_refused() -> None:
    with pytest.raises(ValueError, match="crosses the line 0 times"):
        replay_pose_rows(np.linspace(100.0, 200.0, 50), [FlyPose()] * 50)

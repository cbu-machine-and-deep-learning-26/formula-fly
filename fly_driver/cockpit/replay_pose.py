"""The cockpit fly's poses for Assetto Corsa's replay of a drive it made (filming).

A replay has no live brain, so nothing streams poses and the fly sits at rest. This turns a
recorded drive (``scripts/ac_film_lap.py``: every 2nd frame, and every step's controls and lap
metres) back into the pose :class:`~fly_driver.cockpit.pose_stream.PoseStream` would have sent
on each step, keyed by where the car was on the track. The Custom Shaders Patch app
(``scripts/cockpit/fly_pose/``) reads the file in a replay and shows the pose for where the
replayed car is.

Keyed by place, not time: AC records about 33.4 replay frames a second and the drive missed
ticks, so counted frames drift (0.2 s over a 3:18 lap), and the car's spline position is in
the replay itself.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from fly_driver.cockpit.live_pose import FlyPose
from fly_driver.cockpit.pose_stream import PoseStream
from fly_driver.interface import ControlVector

__all__ = ["GUARD_M", "drive_poses", "replay_pose_rows"]

#: The track starts this far before the drive did, so the parked car, whose place in the
#: replay may differ by a rounding error, is not taken for the end of the lap.
GUARD_M = 1.0


def drive_poses(
    driver: Any, frames: npt.NDArray[np.uint8], controls: npt.ArrayLike
) -> tuple[list[FlyPose], list[ControlVector]]:
    """Run ``driver`` over a recorded drive again, for the brain activity the poses need.

    ``frames[k]`` is the view the drive got back from step ``2k``, which the driver saw on step
    ``2k + 1``. Each frame is shown twice, on steps ``2k + 1`` and ``2k + 2``: every other
    step then sees exactly what it saw live, and the eye and brain, which integrate one step
    of 1/50 s a frame, take as many steps as they did live. One brain step per frame would
    halve that and show them a world moving twice as fast. Step 0 saw the reset frame, which
    was not saved; the car is parked then, so ``frames[0]`` stands in.

    Args:
        driver: A :class:`~fly_driver.drivers.DirectDriveAgent`, or anything with ``reset``,
            ``act`` and an optional ``brain``. With no brain the poses are the legs alone.
        frames: ``(ceil(steps / 2), height, width, 3)`` uint8.
        controls: ``(steps, 3)``: the steer, throttle and brake the car was sent.

    Returns:
        The smoothed pose of each step, and what the driver chose on the re-run (the policy's
        mean, where the drive sampled), to check the re-run against the recorded controls.
    """
    stream = PoseStream()
    # Closed, so publish maps and smooths but sends nothing: on the AC PC the app is listening.
    stream.close()
    driver.reset(seed=0)
    poses, chosen = [], []
    for step, control in enumerate(np.asarray(controls, dtype=np.float64)):
        chosen.append(driver.act(frames[max(step - 1, 0) // 2]))
        poses.append(stream.publish(ControlVector(*control), getattr(driver, "brain", None)))
    return poses, chosen


def replay_pose_rows(lap_metres: npt.ArrayLike, poses: Sequence[FlyPose]) -> npt.NDArray:
    """One row a step: where on the track the pose starts to show, then its eight angles.

    The place is AC's spline position (lap metres over the spline's length), counted on past
    1 where the drive crosses the line, so it only rises and the app can search it. Pose ``i``
    was sent before step ``i`` moved the car, so it shows from where step ``i - 1`` ended.
    The rows stop one lap after they start: past that the car is where the drive began, and
    a place can only name one pose.

    Args:
        lap_metres: AC's lap distance after each step, wrapping at the line.
        poses: Each step's pose, from :func:`drive_poses`.

    Raises:
        ValueError: If the drive does not cross the line exactly once.
    """
    metres = np.asarray(lap_metres, dtype=np.float64)
    crossings = np.flatnonzero(np.diff(metres) < -0.5 * metres.max())
    if crossings.size != 1 or crossings[0] == 0:
        raise ValueError(f"the drive crosses the line {crossings.size} times, not once")
    last = int(crossings[0])
    # shortcut: the spline's length is taken from the crossing, whose step is assumed as long
    # as the one before it (centimetres out); save track_length_m in lap.json to do better.
    length = metres[last] - metres[last + 1] + (metres[last] - metres[last - 1])
    # A car standing in telemetry noise may read a hair backwards.
    driven = np.maximum.accumulate(np.unwrap(metres, period=length))
    shows_from = np.concatenate([[driven[0] - GUARD_M], driven[:-1]])
    one_lap = shows_from < shows_from[0] + length
    angles = np.array([pose.values() for pose in poses], dtype=np.float64)
    return np.column_stack([shows_from[one_lap] / length, angles[one_lap]])

"""The driving teacher's laps as behaviour-cloning data (GH-29).

A fly that copies clean laps only ever sees the road from the middle of it, so its first small
mistake takes it somewhere it has never been. So short random steering pushes take the car off
the teacher's line while it drives, and every frame is saved with what the **teacher** asked for
there, never with the push: the data shows the mistake and its correction. (Laskey et al.'s
DART does the same: noise on the driving, clean labels.)

A lap has one launch, but every drive the fly makes in Assetto Corsa starts from rest. So
:func:`record_lap` can stop the car and start again every few hundred metres. Each start is a
new segment, where the eye and brain reset as they do at an episode's start.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from fly_driver.envs.car import CarConfig
from fly_driver.interface import FRAME_RATE_HZ, ControlVector
from fly_driver.training.bc_data import HumanLaps
from fly_driver.training.teacher import DrivingTeacher

__all__ = ["SteerPushes", "record_lap"]

#: A lap with more starts than this is not being driven: every step is late, or AC lost input.
MAX_STARTS = 60


class SteerPushes:
    """Random steering offsets: a push one way, then a gap for the teacher to recover in.

    A push is drawn as a sideways acceleration and turned into a steering offset at the car's
    speed, so it moves the car about as far at 250 km/h as at 80.

    Args:
        rng: Draws every push and gap.
        accel_mps2: Range of a push's size; its direction is random.
        hold_s: Range of a push's length.
        gap_s: Range of the time between pushes.
        min_speed_mps: No push below this speed, where the car would need most of its lock.
        max_offset: The largest offset, as a share of full lock.
    """

    def __init__(
        self,
        rng: np.random.Generator,
        *,
        accel_mps2: tuple[float, float] = (2.0, 6.0),
        hold_s: tuple[float, float] = (0.3, 0.6),
        gap_s: tuple[float, float] = (2.0, 5.0),
        min_speed_mps: float = 8.0,
        max_offset: float = 0.4,
    ) -> None:
        self._rng = rng
        self._accel_mps2, self._hold_s, self._gap_s = accel_mps2, hold_s, gap_s
        self._min_speed_mps, self._max_offset = min_speed_mps, max_offset
        car = CarConfig()
        self._wheelbase_m, self._lock_rad = car.wheelbase_m, car.max_steer_rad
        self.reset()

    def reset(self) -> None:
        """Start with a gap, as at the start of a drive."""
        self._accel = 0.0
        self._steps_left = self._draw_steps(self._gap_s)

    def offset(self, speed_mps: float) -> float:
        """This step's steering offset. Call once a step."""
        if self._steps_left <= 0:
            if self._accel:
                self.reset()
            else:
                self._accel = self._rng.choice([-1.0, 1.0]) * self._rng.uniform(*self._accel_mps2)
                self._steps_left = self._draw_steps(self._hold_s)
        self._steps_left -= 1
        if speed_mps < self._min_speed_mps:
            return 0.0
        wheel_rad = self._accel * self._wheelbase_m / speed_mps**2
        return float(np.clip(wheel_rad / self._lock_rad, -self._max_offset, self._max_offset))

    def _draw_steps(self, seconds: tuple[float, float]) -> int:
        return max(1, round(self._rng.uniform(*seconds) * FRAME_RATE_HZ))


def record_lap(
    env: Any,
    teacher: DrivingTeacher,
    rng: np.random.Generator,
    *,
    lap: int = 0,
    restart_m: tuple[float, float] | None = None,
) -> tuple[HumanLaps, dict[str, float]]:
    """Have the teacher drive one lap's distance, pushed off line, and keep what it asked for.

    Args:
        env: An :class:`~fly_driver.envs.assetto_corsa.AssettoCorsaTrack` with ``borders_csv``.
            Its own episode ends (off the road, a late step) start a new segment.
        teacher: Drives, and labels every frame.
        rng: Draws the pushes and the restarts.
        lap: The id saved with every frame.
        restart_m: Stop and start again after a distance drawn from this range; ``None`` only
            when an episode ends.

    Returns:
        The lap, and what happened on it: ``starts``, ``crashes``, ``missed_ticks``, how far
        from the centreline the car got (``lateral_max_m`` and the 95th percentile,
        ``lateral_p95_m``) and ``driven_m``.

    Raises:
        RuntimeError: If the car does not move, or the drive keeps ending.
    """
    pushes = SteerPushes(rng)
    frames, controls, segments, laterals = [], [], [], []
    driven_m, restart_at_m, starts, crashes, missed = 0.0, 0.0, 0, 0, 0
    ended = True
    while driven_m < env.centerline.length:
        if ended or driven_m >= restart_at_m:
            if starts >= MAX_STARTS:
                raise RuntimeError(f"{starts} starts in {driven_m:.0f} m: see the env's log")
            frame, info = env.reset()
            env.show_driver("teacher")
            pushes.reset()
            starts += 1
            restart_at_m = math.inf if restart_m is None else driven_m + rng.uniform(*restart_m)
        state = info["teacher_state"]
        wanted = ControlVector.clipped(*teacher.targets(*state)[0].tolist())
        frames.append(frame)
        controls.append(wanted.to_array())
        segments.append(starts - 1)
        laterals.append(abs(state[2]))
        pushed = wanted.steer + pushes.offset(state[1])
        frame, _, terminated, truncated, info = env.step(
            ControlVector.clipped(pushed, wanted.throttle, wanted.brake)
        )
        ended = terminated or truncated
        if info["stalled"]:
            raise RuntimeError("the teacher's car is not moving: is AC in front?")
        crashes += int(info["crashed"])
        missed += info["missed_ticks"]
        driven_m += info["progress_m"]
    data = HumanLaps(
        frames=np.array(frames),
        controls=np.array(controls, dtype=np.float32),
        segments=np.array(segments, dtype=np.int64),
        laps=np.full(len(frames), lap, dtype=np.int64),
    )
    return data, {
        "starts": starts,
        "crashes": crashes,
        "missed_ticks": missed,
        "lateral_p95_m": float(np.percentile(laterals, 95)),
        "lateral_max_m": float(np.max(laterals)),
        "driven_m": driven_m,
    }

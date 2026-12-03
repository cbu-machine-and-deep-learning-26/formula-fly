"""Assetto Corsa as a training environment (GH-29), with :class:`PracticeTrack`'s interface.

``reset(seed) -> (frame, info)`` and ``step(action) -> (frame, reward, terminated,
truncated, info)``, the same ``info`` keys as far as AC supplies them, and the same
:class:`~fly_driver.envs.practice_track.RewardFunction`, so the trainer, the evaluation
harness and any reward written for the practice track run here unchanged.

The car is anything with :class:`~fly_driver.bridge.env_link.AcCar`'s methods. In training
it is a :class:`~fly_driver.bridge.env_link.RemoteCar` talking to ``scripts/ac_env_server.py``
on the AC box (``127.0.0.1`` when the trainer runs there too); in tests it is
:class:`~fly_driver.bridge.fake_ac.FakeAc`. See ``docs/assetto-corsa-training.md``.

What differs from the practice track, because AC differs:

- **Starts.** AC has no call that places the car at a chosen point. A reset puts the car
  back on the road where it stopped, at rest (CSP's ``ac.ext_resetCar()``), so the next
  episode starts where the last one ended. There is no fixed evaluation start. A training
  env can spread its starts with ``relocate``: the driving teacher drives a random distance
  on, the car is reset there, and the episode starts from rest. ``seed`` only draws that
  distance. ``start_focus`` moves a share of the starts into zones of the track instead, as
  on the practice track: ``scripts/ac_view_app`` puts the car there (CSP's
  ``physics.setCarPosition``) and the reset stops it.
- **Track position** is AC's own: progress along AC's spline (``NormalizedSplinePosition``
  times its length, ``0`` at the line), distance from AC's racing line for ``lateral_m``,
  and tyres off the surface for the track limit. ``off_track_fraction`` is
  ``tyres_out / 4``; ``on_track`` is the car centre inside upstream's occupancy grid.
- **Real time.** A step blocks until the next 50 Hz tick. A trainer that comes back late
  misses ticks while the car drives on with its last control. Each step reports
  ``missed_ticks``, :attr:`AssettoCorsaTrack.missed_ticks` keeps the total, and a step
  that missed more than ``max_missed_ticks`` truncates the episode, so the policy is never
  credited with driving it did not do. PPO updates are such gaps, so every rollout
  boundary ends an episode on AC.
- **No off-track time penalty.** A lap's time is the stopwatch time.
"""

from __future__ import annotations

import contextlib
import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from fly_driver.bridge.env_link import AcCar, RemoteCar
from fly_driver.bridge.wire import DEFAULT_ENV_PORT, Telemetry
from fly_driver.envs.centerline import Centerline
from fly_driver.envs.lap import LapTimer
from fly_driver.envs.mujoco_match import MujocoMatch
from fly_driver.envs.practice_track import ProgressReward, RewardFunction, _build_reward
from fly_driver.envs.start_focus import StartFocus
from fly_driver.interface import FRAME_RATE_HZ, FRAME_SHAPE, ControlVector, Frame, validate_frame

if TYPE_CHECKING:
    from fly_driver.training.teacher import DrivingTeacher

__all__ = ["DEFAULT_CAR", "DEFAULT_TRACK", "AssettoCorsaTrack"]

logger = logging.getLogger(__name__)

DEFAULT_TRACK = "ks_silverstone-gp"
DEFAULT_CAR = "dallara_f317"

#: Longest drive to a new start, in ticks (60 s): a teacher that cannot get there gives up.
RELOCATE_MAX_TICKS = 3000
#: The same for ``options["start_m"]``, which can be a whole lap away (240 s).
START_MAX_TICKS = 12000
#: How long the view app gets to move the car to a ``start_focus`` start, in ticks (2 s).
MOVE_MAX_TICKS = 100
#: How near the car must end up to where it was sent, in metres.
MOVE_TOLERANCE_M = 3.0


@dataclass(frozen=True)
class _Loop:
    """AC's spline as :class:`~fly_driver.envs.lap.LapTimer` needs it: a length and a
    seam-safe progress delta."""

    length: float

    def progress_delta(self, previous_s: float, current_s: float) -> float:
        """Signed metres forward; a jump of more than half a lap is a seam crossing."""
        delta = current_s - previous_s
        if delta > self.length / 2.0:
            delta -= self.length
        elif delta < -self.length / 2.0:
            delta += self.length
        return delta


class AssettoCorsaTrack:
    """One AC car as a Gymnasium-style env.

    Args:
        car: The car, usually :meth:`connect`'s :class:`RemoteCar`.
        max_steps: Truncate after this many steps; ``None`` never.
        frame_shape: Every frame is checked against it and never resized.
        frame_rate_hz: AC's ego tick rate.
        track_limit: Fraction of tyres off the surface that ends the episode when
            ``terminate_off_track`` is on. ``0.5`` ends it at three tyres out, upstream's
            rule; ``0`` turns the rule off.
        terminate_off_track: End the episode on leaving the track.
        stall_s: End the episode once the car has been slower than ``stall_speed_mps`` for
            this long. ``None`` turns it off. A reset leaves the car at rest, so this is
            also how long a new episode has to get moving.
        stall_speed_mps: The stall threshold. Upstream uses 1 m/s.
        max_missed_ticks: Truncate the episode when one step missed more ticks than this;
            ``None`` only counts them.
        reward: Scores each step. Defaults to
            :class:`~fly_driver.envs.practice_track.ProgressReward`. A mapping builds one the
            way :class:`~fly_driver.envs.practice_track.PracticeTrack` does, so a run config's
            ``env.params.reward`` (e.g. ``{type: lap_time, ...}``) means the same in both.
        borders_csv: AssettoCorsaGym's track CSV on this machine, for the driving teacher.
            With it, every info carries ``teacher_state``.
        steer_lock_rad: The road wheels' angle at ``steer=±1``, for the teacher's steering.
            Defaults to the practice car's lock.
        relocate: Training starts: ``{min_m, max_m, speed_fraction}``. Every reset has the
            teacher, at ``speed_fraction`` of its speed profile, drive a distance drawn
            from that range before the episode starts. Needs ``borders_csv``.
        match_mujoco: Show the frames and answer the controls as the MuJoCo car does
            (:mod:`~fly_driver.envs.mujoco_match`). Needs ``scripts/ac_view_app`` running in
            AC. ``steer_lock_rad`` is then unused.
        ac_sky: With ``match_mujoco``, how much of AC's own sky, and what stands against it,
            shows through MuJoCo's plain sky, 0 to 1
            (:class:`~fly_driver.envs.mujoco_match.MujocoMatch`).
        driver_file: Where :meth:`show_driver` writes who is driving, for a display on the
            AC PC.
        start_focus: Start a share of the episodes on the centreline in zones of it
            (centreline arclengths, as on the practice track) instead of ``relocate``'s
            distance on, as a :class:`~fly_driver.envs.start_focus.StartFocus` or a mapping
            of its fields. A move that fails falls back to ``relocate``.
            ``info["start_focused"]`` says which kind the episode's start was. Needs
            ``relocate`` and ``move_file``.
        move_file: Where a ``start_focus`` start asks ``scripts/ac_view_app`` to move the car.
        start_on_crossing: Time the first lap from the start line, as on an out lap.
            ``False`` counts a lap after one track length of driving from the episode's
            start, so a drive that starts mid-lap can finish one.
    """

    def __init__(
        self,
        car: AcCar,
        *,
        max_steps: int | None = None,
        frame_shape: tuple[int, int, int] = FRAME_SHAPE,
        frame_rate_hz: float = FRAME_RATE_HZ,
        track_limit: float = 0.5,
        terminate_off_track: bool = True,
        stall_s: float | None = None,
        stall_speed_mps: float = 1.0,
        max_missed_ticks: int | None = 5,
        reward: RewardFunction | Mapping[str, Any] | None = None,
        borders_csv: str | Path | None = None,
        steer_lock_rad: float | None = None,
        relocate: Mapping[str, float] | None = None,
        match_mujoco: bool = False,
        driver_file: str | Path | None = None,
        start_focus: StartFocus | Mapping[str, Any] | None = None,
        move_file: str | Path | None = None,
        start_on_crossing: bool = True,
        ac_sky: float = 0.0,
    ) -> None:
        if max_steps is not None and max_steps <= 0:
            raise ValueError(f"max_steps must be positive or None, got {max_steps}")
        if not 0.0 <= track_limit <= 1.0:
            raise ValueError(f"track_limit must be in [0, 1], got {track_limit}")
        if stall_s is not None and stall_s <= 0:
            raise ValueError(f"stall_s must be positive or None, got {stall_s}")
        if max_missed_ticks is not None and max_missed_ticks < 0:
            raise ValueError(f"max_missed_ticks must be >= 0 or None, got {max_missed_ticks}")
        self.centerline = None if borders_csv is None else Centerline.from_borders(borders_csv)
        if ac_sky and not match_mujoco:
            raise ValueError("ac_sky needs match_mujoco")
        self._match = MujocoMatch(ac_sky=ac_sky) if match_mujoco else None
        # Matched controls already answer with the MuJoCo car's lock, the teacher's default.
        self._steer_lock_rad = None if match_mujoco else steer_lock_rad
        self._driver_file = None if driver_file is None else Path(driver_file)
        self._relocate_m: tuple[float, float] | None = None
        if relocate is not None:
            low, high = float(relocate["min_m"]), float(relocate["max_m"])
            if not 0.0 <= low <= high:
                raise ValueError(f"relocate needs 0 <= min_m <= max_m, got {low}, {high}")
            self._relocate_m = (low, high)
            self._relocate_teacher = self.driving_teacher(
                fraction=float(relocate["speed_fraction"]), lookahead_s=0.6
            )
        if isinstance(start_focus, Mapping):
            start_focus = StartFocus(**start_focus)
        if start_focus is not None and (self._relocate_m is None or move_file is None):
            raise ValueError("start_focus needs relocate and move_file")
        self._focus = start_focus
        self._move_file = None if move_file is None else Path(move_file)
        self._start_on_crossing = bool(start_on_crossing)
        self._rng = np.random.default_rng()
        self.car = car
        if isinstance(reward, Mapping):
            reward = _build_reward(reward)
        self.reward = reward or ProgressReward()
        self.frame_shape = tuple(int(size) for size in frame_shape)
        self.frame_rate_hz = float(frame_rate_hz)
        self._max_steps = max_steps
        self._track_limit = float(track_limit)
        self._terminate_off_track = bool(terminate_off_track)
        self._stall_s = stall_s
        self._stall_speed_mps = float(stall_speed_mps)
        self._max_missed_ticks = max_missed_ticks
        #: Ticks missed since construction, over every episode.
        self.missed_ticks = 0
        self._done = True
        self._frame: Frame | None = None

    @classmethod
    def connect(
        cls,
        host: str = "127.0.0.1",
        port: int | None = None,
        *,
        track: str = DEFAULT_TRACK,
        car: str = DEFAULT_CAR,
        **kwargs: Any,
    ) -> AssettoCorsaTrack:
        """Connect to ``scripts/ac_env_server.py`` and check it serves what was asked.

        Raises:
            ValueError: If the server's track, car, frame shape, rate or telemetry differ.
        """
        port = DEFAULT_ENV_PORT if port is None else port
        remote = RemoteCar(host, port)
        env = cls(remote, **kwargs)
        expected = {
            "track": track,
            "car": car,
            "frame_shape": list(env.frame_shape),
            "frame_rate_hz": env.frame_rate_hz,
            "telemetry": list(Telemetry._fields),
        }
        served = {key: remote.hello.get(key) for key in expected}
        if served != expected:
            remote.close()
            raise ValueError(f"env server at {host}:{port} serves {served}, expected {expected}")
        return env

    @property
    def observation_shape(self) -> tuple[int, int, int]:
        """Shape of the uint8 RGB frame."""
        return self.frame_shape

    @property
    def action_shape(self) -> tuple[int]:
        """``(steer, throttle, brake)``."""
        return (3,)

    @property
    def dt(self) -> float:
        """Seconds per step at the nominal tick rate."""
        return 1.0 / self.frame_rate_hz

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Frame, dict[str, Any]]:
        """Reset the car on the road where it stopped, or ``relocate`` further on.

        Args:
            seed: Seeds the ``relocate`` distance; AC cannot choose the start itself.
            options: ``start_m`` has the teacher drive on to that lap distance (AC's own)
                instead of a drawn one, so different drivers can share a start. Needs
                ``relocate``.

        Raises:
            ValueError: If ``start_m`` is given without ``relocate``.
        """
        start_m = (options or {}).get("start_m")
        if start_m is not None and self._relocate_m is None:
            raise ValueError("options.start_m needs env.params.relocate")
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        frame = self._reset_car()
        focused = False
        if self._relocate_m is not None:
            self.show_driver("teacher_move")
            moved = None
            focus = self._focus
            if focus is not None and start_m is None and self._rng.random() < focus.share:
                moved = self._move_to_focus()
            focused = moved is not None
            frame = moved if moved is not None else self._relocate(start_m)
        self.show_driver("fly")
        self._frame = self._see(frame)
        telemetry = self.car.telemetry()
        self._loop = _Loop(telemetry.track_length_m)
        self._lap = LapTimer(
            cast(Centerline, self._loop), start_on_crossing=self._start_on_crossing
        )
        self._lap.reset(telemetry.lap_dist_m, telemetry.time_s)
        self._previous = telemetry
        self._steps = 0
        self._episode_missed = 0
        self._slow_s = 0.0
        self._done = False
        info = self._info(telemetry, progress_m=0.0, missed=0, lap_time=None)
        info.update(crashed=False, stalled=False, interrupted=False, start_focused=focused)
        return self._frame, info

    def step(self, action: object) -> tuple[Frame, float, bool, bool, dict[str, Any]]:
        """Apply ``action`` now and return the next tick.

        Args:
            action: A :class:`~fly_driver.interface.ControlVector` or a length-3 array;
                out-of-range values raise, as on the practice track.
        """
        if self._done:
            raise RuntimeError("call reset() before step(); the episode has ended")
        self._apply(ControlVector.from_any(action), self._previous.speed_mps)
        frame, interrupted = self.car.step()
        self._frame = self._see(frame)
        telemetry = self.car.telemetry()
        previous, self._previous = self._previous, telemetry
        self._steps += 1

        missed = max(0, telemetry.tick - previous.tick - 1)
        if missed:
            self.missed_ticks += missed
            self._episode_missed += missed
            logger.info("missed %d ticks (%.0f ms) behind AC", missed, missed * self.dt * 1e3)
        progress_m = self._loop.progress_delta(previous.lap_dist_m, telemetry.lap_dist_m)
        lap_time = self._lap.update(
            telemetry.lap_dist_m, telemetry.time_s, on_track=telemetry.tyres_out == 0
        )
        if telemetry.speed_mps < self._stall_speed_mps:
            self._slow_s += telemetry.time_s - previous.time_s
        else:
            self._slow_s = 0.0
        stalled = self._stall_s is not None and self._slow_s >= self._stall_s

        info = self._info(telemetry, progress_m=progress_m, missed=missed, lap_time=lap_time)
        # `crashed` is PracticeTrack's key for ending the episode at the track limit; rewards
        # such as LapTimeReward read it.
        off_limit = (
            self._terminate_off_track
            and self._track_limit > 0.0
            and info["off_track_fraction"] > self._track_limit
        )
        info.update(crashed=off_limit, stalled=stalled, interrupted=interrupted)
        reward, terms = self.reward(info, self.dt)
        info["reward_terms"] = terms
        terminated = off_limit or stalled
        late = self._max_missed_ticks is not None and missed > self._max_missed_ticks
        capped = self._max_steps is not None and self._steps >= self._max_steps
        truncated = not terminated and (capped or late or interrupted)
        self._done = terminated or truncated
        if self._done and self._episode_missed:
            logger.warning(
                "episode ended after %d steps with %d missed ticks",
                self._steps,
                self._episode_missed,
            )
        return self._frame, float(reward), terminated, truncated, info

    def driving_teacher(self, *, fraction: float, lookahead_s: float) -> DrivingTeacher:
        """The training-only driving teacher for AC's own track and steering lock."""
        # Imported here: the bridge side imports this package without the training code.
        from fly_driver.training.teacher import DrivingTeacher

        if self.centerline is None:
            raise ValueError("the driving teacher needs env.params.borders_csv")
        teacher = DrivingTeacher.for_centerline(
            self.centerline, fraction=fraction, lookahead_s=lookahead_s
        )
        if self._steer_lock_rad is None:
            return teacher
        return replace(teacher, max_steer_rad=float(self._steer_lock_rad))

    def show_driver(self, driver: str) -> None:
        """Write who is driving to ``driver_file``; a failed write never stops a drive.

        :meth:`reset` writes ``teacher_move`` while it relocates, then ``fly``. The trainer
        writes ``teacher`` for a drive the teacher makes and ``learning`` during an update.
        """
        if self._driver_file is not None:
            with contextlib.suppress(OSError):
                self._driver_file.write_text(driver, encoding="utf-8")

    def _see(self, frame: Frame) -> Frame:
        """The frame the driver gets, checked."""
        frame = validate_frame(frame, self.frame_shape)
        return frame if self._match is None else self._match.view(frame)

    def _reset_car(self) -> Frame:
        """Put the car back on the road at rest, with no steering left over."""
        if self._match is not None:
            self._match.reset()
        return self.car.reset()

    def _apply(self, control: ControlVector, speed_mps: float) -> None:
        """Send the driver's control to AC."""
        if self._match is not None:
            control = self._match.controls(control, speed_mps)
        self.car.apply(control)

    def _teacher_state(self, telemetry: Telemetry) -> tuple[float, float, float, float]:
        """``(arclength, speed, lateral, heading error)`` on the centreline, for the teacher.

        Not ``lap_dist_m``: AC's spline is its racing line, 76 m shorter than the centreline.
        """
        centerline = cast(Centerline, self.centerline)
        projection = centerline.project(telemetry.x_m, telemetry.y_m)
        _, track_yaw = centerline.pose_at(projection.arclength)
        heading = (telemetry.yaw_rad - track_yaw + math.pi) % (2.0 * math.pi) - math.pi
        return projection.arclength, telemetry.speed_mps, projection.lateral, heading

    def _relocate(self, start_m: float | None = None) -> Frame:
        """Have the teacher drive to ``start_m``, or a random distance on, and reset there.

        Going off the road or running out of time ends the drive early: the reset puts the
        car back on the road wherever it got to.
        """
        telemetry = self.car.telemetry()
        if start_m is None:
            target_m = float(self._rng.uniform(*cast(tuple[float, float], self._relocate_m)))
            max_ticks = RELOCATE_MAX_TICKS
        else:
            target_m = (float(start_m) - telemetry.lap_dist_m) % telemetry.track_length_m
            max_ticks = START_MAX_TICKS
        loop, driven_m = _Loop(telemetry.track_length_m), 0.0
        for _ in range(max_ticks):
            if driven_m >= target_m or telemetry.tyres_out > 2:
                break
            controls = self._relocate_teacher.targets(*self._teacher_state(telemetry))[0]
            self._apply(ControlVector.clipped(*controls.tolist()), telemetry.speed_mps)
            _, ended = self.car.step()
            if ended:
                break
            previous, telemetry = telemetry, self.car.telemetry()
            driven_m += loop.progress_delta(previous.lap_dist_m, telemetry.lap_dist_m)
        if driven_m < target_m:
            logger.warning(
                "relocation stopped after %.0f of %.0f m at %.0f m, %d tyres out",
                driven_m,
                target_m,
                telemetry.lap_dist_m,
                telemetry.tyres_out,
            )
        self.car.apply(ControlVector.neutral())
        return self._reset_car()

    def _move_to_focus(self) -> Frame | None:
        """Have the view app move the car to a random point of a ``start_focus`` zone, and
        reset it there; ``None`` if the car did not get there in time."""
        focus, centerline = cast(StartFocus, self._focus), cast(Centerline, self.centerline)
        from_m, to_m = focus.zones[int(self._rng.integers(len(focus.zones)))]
        (x, y), yaw = centerline.pose_at(float(self._rng.uniform(from_m, to_m)))
        # The id is new to the app even after a restart; AC's ground axes are (x, z) = the
        # env's (y, x), and telemetry swaps them back.
        request = f"{time.time_ns()} {y:.3f} {x:.3f} {math.sin(yaw):.6f} {math.cos(yaw):.6f}"
        cast(Path, self._move_file).write_text(request, encoding="utf-8")
        for _ in range(MOVE_MAX_TICKS):
            self.car.step()
            telemetry = self.car.telemetry()
            if math.hypot(telemetry.x_m - x, telemetry.y_m - y) < MOVE_TOLERANCE_M:
                return self._reset_car()
        logger.warning("the view app did not move the car to (%.0f, %.0f); relocating", x, y)
        return None

    def render(self) -> Frame:
        """The last frame, copied."""
        if self._frame is None:
            raise RuntimeError("call reset() before render()")
        return self._frame.copy()

    def close(self) -> None:
        """Release the car (for a :class:`RemoteCar`, hang up)."""
        self.car.close()

    def __enter__(self) -> AssettoCorsaTrack:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _info(
        self, telemetry: Telemetry, *, progress_m: float, missed: int, lap_time: float | None
    ) -> dict[str, Any]:
        """PracticeTrack's keys, as far as AC supplies them. ``lap_time`` is the completed
        lap's time and ``None`` otherwise, which is what the evaluation harness reads."""
        info = {
            "lap_complete": lap_time is not None,
            "lap_time": lap_time,
            "lap_time_raw": lap_time,
            "off_track": telemetry.tyres_out > 0,
            "off_track_fraction": telemetry.tyres_out / 4.0,
            "on_track": telemetry.centre_on_track,
            "reward_terms": {},
            "progress_m": float(progress_m),
            "speed_mps": telemetry.speed_mps,
            "lateral_m": telemetry.lateral_m,
            "arclength_m": telemetry.lap_dist_m,
            "steps": self._steps,
            "sim_time": telemetry.time_s,
            "lap_elapsed_s": self._lap.current_lap_time(telemetry.time_s),
            "lap_fraction": self._lap.lap_fraction,
            "lap_count": self._lap.completed,
            "on_out_lap": not self._lap.timing,
            "tyres_out": telemetry.tyres_out,
            "missed_ticks": missed,
        }
        if self.centerline is not None:
            info["teacher_state"] = self._teacher_state(telemetry)
        return info

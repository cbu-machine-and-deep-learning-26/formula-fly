"""Teacher laps for cloning: clean labels, real pushes, starts from rest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fly_driver.envs.assetto_corsa import AssettoCorsaTrack
from fly_driver.interface import FRAME_RATE_HZ, ControlVector
from fly_driver.training.bc_data import HumanLaps
from fly_driver.training.teacher_laps import MAX_STARTS, SteerPushes, record_lap
from tests.envs.test_assetto_corsa_teacher import LOCK_RAD, CircleCar, borders  # noqa: F401


class LoggedCar(CircleCar):
    """Keeps the steering it was sent and its speed at each reset."""

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[float] = []

    def apply(self, control: ControlVector) -> None:
        super().apply(control)
        self.sent.append(control.steer)


def _env(car: CircleCar, path: Path, **kwargs: object) -> AssettoCorsaTrack:
    return AssettoCorsaTrack(car, borders_csv=path, steer_lock_rad=LOCK_RAD, **kwargs)


def test_labels_are_the_teachers_while_the_car_is_pushed(borders: Path) -> None:  # noqa: F811
    car = LoggedCar()
    env = _env(car, borders)
    teacher = env.driving_teacher(fraction=0.5, lookahead_s=0.6)
    asked: list[np.ndarray] = []

    class Spy:
        def targets(self, *state: float) -> np.ndarray:
            asked.append(teacher.targets(*state)[0])
            return teacher.targets(*state)

    laps, stats = record_lap(env, Spy(), np.random.default_rng(0), lap=3)
    labels = np.clip(np.array(asked), [-1.0, 0.0, 0.0], 1.0)
    np.testing.assert_allclose(laps.controls, labels, atol=1e-6)
    pushed = np.abs(np.array(car.sent) - laps.controls[:, 0]) > 0.01
    assert 0.02 < pushed.mean() < 0.4
    assert stats["lateral_max_m"] > 0.3
    assert stats["crashes"] == 0 and stats["starts"] == 1
    assert stats["driven_m"] >= env.centerline.length
    assert set(laps.laps) == {3}


def test_restarts_make_segments_and_the_file_round_trips(
    borders: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    car = LoggedCar()
    env = _env(car, borders)
    teacher = env.driving_teacher(fraction=0.5, lookahead_s=0.6)
    laps, stats = record_lap(env, teacher, np.random.default_rng(1), restart_m=(150.0, 250.0))
    assert 4 <= stats["starts"] <= 7  # a 942 m lap
    assert len(laps.segment_bounds()) == stats["starts"] == car.resets
    for start, _ in laps.segment_bounds():
        assert laps.controls[start, 1] == 1.0  # from rest the teacher asks for full throttle
    loaded = HumanLaps.load(laps.save(tmp_path / "lap.npz"))
    np.testing.assert_array_equal(loaded.controls, laps.controls)
    np.testing.assert_array_equal(loaded.segments, laps.segments)


def test_a_car_that_does_not_move_or_keeps_ending_is_an_error(borders: Path) -> None:  # noqa: F811
    class Parked(CircleCar):
        def apply(self, control: ControlVector) -> None:
            pass

    env = _env(Parked(), borders, stall_s=1.0)
    teacher = env.driving_teacher(fraction=0.5, lookahead_s=0.6)
    with pytest.raises(RuntimeError, match="not moving"):
        record_lap(env, teacher, np.random.default_rng(0))
    env = _env(Parked(), borders, max_steps=1)
    with pytest.raises(RuntimeError, match=f"{MAX_STARTS} starts"):
        record_lap(env, teacher, np.random.default_rng(0))


def test_pushes_shrink_with_speed_go_both_ways_and_leave_gaps() -> None:
    def run(speed_mps: float) -> np.ndarray:
        pushes = SteerPushes(np.random.default_rng(0))
        return np.array([pushes.offset(speed_mps) for _ in range(int(300 * FRAME_RATE_HZ))])

    slow, fast = run(20.0), run(60.0)
    assert np.all(run(5.0) == 0.0)
    assert slow.min() < 0.0 < slow.max()
    assert np.abs(slow).max() == pytest.approx(9.0 * np.abs(fast).max(), rel=1e-6)
    assert np.abs(run(8.0)).max() <= 0.4
    assert 0.05 < (slow != 0.0).mean() < 0.2

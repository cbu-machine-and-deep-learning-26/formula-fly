"""The driving teacher on AssettoCorsaTrack: signs, relocated starts, and the trainer."""

from __future__ import annotations

import csv
import math
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fly_driver.bridge.env_link import serve_env
from fly_driver.bridge.fly_side import open_listener
from fly_driver.bridge.wire import Telemetry
from fly_driver.envs.assetto_corsa import AssettoCorsaTrack
from fly_driver.envs.centerline import Centerline
from fly_driver.interface import FRAME_RATE_HZ, FRAME_SHAPE, ControlVector, Frame

RADIUS_M, HALF_WIDTH_M, LOCK_RAD = 150.0, 7.0, 0.27
LAP_M = 2.0 * math.pi * RADIUS_M


class CircleCar:
    """A kinematic bicycle on a clockwise circle, with ``steer`` +1 full right, as in AC."""

    def __init__(self, lateral_m: float = 0.0) -> None:
        self.x, self.y, self.yaw = 0.0, RADIUS_M + lateral_m, 0.0  # clockwise: left is outwards
        self.speed, self.tick, self.resets = 0.0, 0, 0
        self.control = ControlVector.neutral()

    def reset(self) -> Frame:
        angle = math.atan2(self.y, self.x)
        if self.resets and self.telemetry().tyres_out:
            self.x, self.y = RADIUS_M * math.cos(angle), RADIUS_M * math.sin(angle)
        if self.resets:
            self.yaw = angle - math.pi / 2.0
        self.speed, self.tick = 0.0, 0
        self.resets += 1
        self.control = ControlVector.neutral()
        return np.zeros(FRAME_SHAPE, dtype=np.uint8)

    def apply(self, control: ControlVector) -> None:
        self.control = control

    def step(self) -> tuple[Frame, bool]:
        dt = 1.0 / FRAME_RATE_HZ
        self.speed += (10.0 * self.control.throttle - 20.0 * self.control.brake) * dt
        self.speed = min(max(self.speed, 0.0), 30.0)
        self.yaw -= self.speed * math.tan(LOCK_RAD * self.control.steer) / 3.6 * dt
        self.x += self.speed * math.cos(self.yaw) * dt
        self.y += self.speed * math.sin(self.yaw) * dt
        self.tick += 1
        return np.zeros(FRAME_SHAPE, dtype=np.uint8), False

    def telemetry(self) -> Telemetry:
        lateral = math.hypot(self.x, self.y) - RADIUS_M
        along = (math.pi / 2.0 - math.atan2(self.y, self.x)) % (2.0 * math.pi) * RADIUS_M
        return Telemetry(
            tick=self.tick,
            time_s=self.tick / FRAME_RATE_HZ,
            lap_dist_m=along,
            track_length_m=LAP_M,
            lateral_m=abs(lateral),
            speed_mps=self.speed,
            tyres_out=4 if abs(lateral) > HALF_WIDTH_M else 0,
            centre_on_track=abs(lateral) <= HALF_WIDTH_M,
            x_m=self.x,
            y_m=self.y,
            yaw_rad=(self.yaw + math.pi) % (2.0 * math.pi) - math.pi,
        )

    def close(self) -> None:
        pass


@pytest.fixture
def borders(tmp_path: Path) -> Path:
    path = tmp_path / "track.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["left_border_x", "left_border_y", "right_border_x", "right_border_y"])
        for angle in np.linspace(math.pi / 2.0, -1.5 * math.pi, 600, endpoint=False):
            unit = np.array([math.cos(angle), math.sin(angle)])
            edges = [*(unit * (RADIUS_M + HALF_WIDTH_M)), *(unit * (RADIUS_M - HALF_WIDTH_M))]
            writer.writerow([f"{value:.6f}" for value in edges])
    return path


def test_from_borders_is_midway_with_left_positive(borders: Path) -> None:
    line = Centerline.from_borders(borders)
    assert line.length == pytest.approx(LAP_M, rel=1e-3)
    outside = line.project(0.0, RADIUS_M + 2.0)  # left of a car going clockwise
    assert outside.lateral == pytest.approx(2.0, abs=0.01)
    assert outside.half_width_left == pytest.approx(HALF_WIDTH_M, abs=0.01)


@pytest.mark.parametrize("lateral_m", [-4.0, 4.0])
def test_the_teacher_brings_the_car_back_to_the_centreline(borders: Path, lateral_m: float) -> None:
    env = AssettoCorsaTrack(CircleCar(lateral_m), borders_csv=borders, steer_lock_rad=LOCK_RAD)
    teacher = env.driving_teacher(fraction=0.5, lookahead_s=0.6)
    assert teacher.max_steer_rad == LOCK_RAD
    _, info = env.reset()
    assert info["teacher_state"][2] == pytest.approx(lateral_m, abs=0.01)
    for _ in range(1500):
        control = ControlVector.clipped(*teacher.targets(*info["teacher_state"])[0].tolist())
        _, _, terminated, truncated, info = env.step(control)
        assert not (terminated or truncated)
    assert abs(info["teacher_state"][2]) < 1.5
    assert info["speed_mps"] > 10.0


def test_relocate_starts_each_episode_at_rest_further_round_the_lap(borders: Path) -> None:
    relocate = {"min_m": 100.0, "max_m": 200.0, "speed_fraction": 0.5}
    car = CircleCar()
    env = AssettoCorsaTrack(car, borders_csv=borders, steer_lock_rad=LOCK_RAD, relocate=relocate)
    moved, start = [], 0.0
    for seed in range(3):
        _, info = env.reset(seed=seed)
        moved.append((info["arclength_m"] - start) % LAP_M)
        start = info["arclength_m"]
        assert info["speed_mps"] == 0.0 and info["steps"] == 0 and info["on_track"]
    assert car.resets == 6  # one before each drive, one where it stopped
    assert all(99.0 < distance < 202.0 for distance in moved)
    assert len({round(distance) for distance in moved}) == 3


def test_start_m_puts_every_drive_at_the_same_place(borders: Path) -> None:
    env = AssettoCorsaTrack(
        CircleCar(),
        borders_csv=borders,
        steer_lock_rad=LOCK_RAD,
        relocate={"min_m": 5.0, "max_m": 10.0, "speed_fraction": 0.5},
    )
    for start_m in (300.0, 700.0, 100.0, 100.5):  # the third is past the line
        _, info = env.reset(options={"start_m": start_m})
        assert (info["arclength_m"] - start_m) % LAP_M == pytest.approx(0.0, abs=1.0)
        assert info["speed_mps"] == 0.0
    plain = AssettoCorsaTrack(CircleCar(), borders_csv=borders)
    with pytest.raises(ValueError, match="relocate"):
        plain.reset(options={"start_m": 100.0})


def test_show_driver_names_the_teacher_move_then_the_fly_and_never_raises(
    borders: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "driver.txt"
    relocate = {"min_m": 5.0, "max_m": 10.0, "speed_fraction": 0.5}
    env = AssettoCorsaTrack(CircleCar(), borders_csv=borders, relocate=relocate, driver_file=path)
    during = []
    relocate_car = env._relocate
    monkeypatch.setattr(
        env, "_relocate", lambda start_m: (during.append(path.read_text()), relocate_car())[1]
    )
    env.reset(seed=0)
    assert during == ["teacher_move"] and path.read_text() == "fly"

    AssettoCorsaTrack(CircleCar(), driver_file=tmp_path / "no" / "dir.txt").reset()


def test_relocate_that_leaves_the_road_still_gives_a_start(borders: Path) -> None:
    relocate = {"min_m": 100.0, "max_m": 200.0, "speed_fraction": 0.5}
    car = CircleCar()
    env = AssettoCorsaTrack(car, borders_csv=borders, relocate=relocate)
    # Steers hard left whatever it is told: off the outside of the road.
    env._relocate_teacher = replace(env._relocate_teacher, k_heading=-5.0, k_lateral=-5.0)
    car.y += 2.0
    _, info = env.reset(seed=0)
    assert info["on_track"] and info["speed_mps"] == 0.0


class MovedCircleCar(CircleCar):
    """CircleCar that, like scripts/ac_view_app, goes where ``move_file`` says on its next tick."""

    def __init__(self, move_file: Path) -> None:
        super().__init__()
        self.move_file, self.moved = move_file, None

    def step(self) -> tuple[Frame, bool]:
        if self.move_file.exists():
            request, ac_x, ac_z, dx, dz = self.move_file.read_text().split()
            if request != self.moved:
                self.moved = request
                self.x, self.y = float(ac_z), float(ac_x)  # AC's (x, z) is the env's (y, x)
                self.yaw, self.speed = math.atan2(float(dx), float(dz)), 0.0
        return super().step()


def test_start_focus_moves_a_share_of_the_starts_into_its_zone(
    borders: Path, tmp_path: Path
) -> None:
    move_file = tmp_path / "move.txt"
    env = AssettoCorsaTrack(
        MovedCircleCar(move_file),
        borders_csv=borders,
        relocate={"min_m": 5.0, "max_m": 10.0, "speed_fraction": 0.5},
        start_focus={"share": 0.999, "zones": [[300.0, 320.0]]},
        move_file=move_file,
    )
    for seed in range(3):
        _, info = env.reset(seed=seed)
        arclength, speed, lateral, heading = info["teacher_state"]
        assert info["start_focused"] and 299.0 < arclength < 321.0
        assert speed == 0.0 and abs(lateral) < 0.1 and abs(heading) < 0.01

    # A view app that never moves the car: the start falls back to relocate's.
    stuck = AssettoCorsaTrack(
        CircleCar(),
        borders_csv=borders,
        relocate={"min_m": 5.0, "max_m": 10.0, "speed_fraction": 0.5},
        start_focus={"share": 0.999, "zones": [[300.0, 320.0]]},
        move_file=move_file,
    )
    _, info = stuck.reset(seed=0)
    assert not info["start_focused"] and info["teacher_state"][0] < 20.0
    with pytest.raises(ValueError, match="move_file"):
        AssettoCorsaTrack(CircleCar(), start_focus={"share": 0.5, "zones": [[1.0, 2.0]]})


def test_the_teacher_needs_the_track_borders() -> None:
    with pytest.raises(ValueError, match="borders_csv"):
        AssettoCorsaTrack(CircleCar()).driving_teacher(fraction=0.5, lookahead_s=0.6)
    with pytest.raises(ValueError, match="borders_csv"):
        AssettoCorsaTrack(CircleCar(), relocate={"min_m": 1.0, "max_m": 2.0, "speed_fraction": 0.5})


def test_one_ac_env_trains_with_the_teacher_over_the_link(
    borders: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole path: pose over the wire, AC's own teacher, its loss and its drives."""
    pytest.importorskip("torch")
    from fly_driver.training import EnvConfig, EyeConfig, PolicyConfig, PPOConfig, TrainConfig
    from fly_driver.training.env_factory import build_env, env_params
    from fly_driver.training.train import train_seed

    listener = open_listener("127.0.0.1", 0)
    hello = {
        "track": "ks_silverstone-gp",
        "car": "dallara_f317",
        "frame_shape": list(FRAME_SHAPE),
        "frame_rate_hz": FRAME_RATE_HZ,
    }
    threading.Thread(target=serve_env, args=(CircleCar(), listener, hello), daemon=True).start()
    env = EnvConfig(
        type="assetto_corsa",
        max_steps=40,
        params={
            "port": listener.getsockname()[1],
            "borders_csv": str(borders),
            "steer_lock_rad": LOCK_RAD,
            "relocate": {"min_m": 5.0, "max_m": 10.0, "speed_fraction": 0.5},
            "teacher_drive": {"share": 0.5},
            "teacher_weights": {"brake": 5.0},
        },
    )
    assert "relocate" not in env_params(env, training=False)
    config = TrainConfig(
        name="ac_teacher",
        output_dir=str(tmp_path / "runs"),
        seeds=(0,),
        total_env_steps=512,
        device="cpu",
        eye=EyeConfig(type="pixels", frozen=True, params={"downsample": 8}),
        policy=PolicyConfig(hidden_sizes=(8,)),
        env=env,
        ppo=PPOConfig(
            rollout_steps=256, minibatches=4, epochs=1, teacher_coef=1.0, teacher_steer_coef=0.25
        ),
    )
    assert config.num_envs == 1
    shown: list[str] = []
    monkeypatch.setattr(AssettoCorsaTrack, "show_driver", lambda env, who: shown.append(who))
    try:
        train_seed(config, 0)
        with build_env(env, training=True) as built:
            assert "teacher_state" in built.reset(seed=0)[1]
    finally:
        listener.close()
    with (config.run_dir(0) / "episodes.csv").open(encoding="utf-8") as handle:
        drives = list(csv.DictReader(handle))
    assert {row["teacher_driven"] for row in drives} == {"True", "False"}
    assert set(shown) == {"teacher_move", "fly", "teacher", "learning"}
    # Each drive is a move, the reset's "fly", then the trainer's own label, which must match.
    labels = ["teacher" if row["teacher_driven"] == "True" else "fly" for row in drives]
    moves = [index for index, who in enumerate(shown) if who == "teacher_move"]
    assert [shown[index + 2] for index in moves[: len(labels)]] == labels

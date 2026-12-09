"""The AC-to-MuJoCo match: what the fly sees, and which controls AC gets."""

from __future__ import annotations

import numpy as np
import pytest

from fly_driver.bridge.fake_ac import FakeAc
from fly_driver.envs.assetto_corsa import AssettoCorsaTrack
from fly_driver.envs.mujoco_match import _CHECKER_ROWS, MATCH_DATA_PATH, MujocoMatch
from fly_driver.interface import FRAME_SHAPE, ControlVector


@pytest.fixture(scope="module")
def match() -> MujocoMatch:
    return MujocoMatch()


# As AC shows what the app draws; the checker's dark cells are its light ones, dimmer.
LIGHT, KERB, GRASS = (159, 154, 142), (253, 5, 6), (9, 225, 11)
DARK = tuple(0.206 * value for value in LIGHT)
MUJOCO_DARK, MUJOCO_LIGHT = (56, 56, 61), (76, 76, 84)


def road_frame(colour: tuple[float, ...] = LIGHT) -> np.ndarray:
    frame = np.empty(FRAME_SHAPE, dtype=np.uint8)
    frame[:] = np.rint(colour)
    return frame


def mujoco_road(row: int, light: float) -> np.ndarray:
    """The road ``light`` of the way from dark to light, faded as it is in ``row``."""
    below = row - 48  # the first ground row
    kept = _CHECKER_ROWS[below] if below < len(_CHECKER_ROWS) else 1.0
    dark, bright = np.array(MUJOCO_DARK), np.array(MUJOCO_LIGHT)
    return dark + (0.5 + kept * (light - 0.5)) * (bright - dark)


def test_the_view_is_the_middle_square_under_the_mujoco_car_and_sky(match: MujocoMatch) -> None:
    # Road, but columns 12-83 (the middle square) end in kerbs and the rest is grass, as a
    # sidebar would be: the edge colour belongs only in the first and last columns.
    frame = road_frame()
    frame[:, :12] = frame[:, 84:] = GRASS
    frame[:, 12] = frame[:, 83] = KERB
    before = frame.copy()
    seen = match.view(frame)
    assert seen.shape == FRAME_SHAPE and seen.dtype == np.uint8
    assert np.array_equal(frame, before)  # the caller's frame is untouched

    with np.load(MATCH_DATA_PATH) as data:
        straight = len(data["steer"]) // 2
        car, pixels, sky = data["car"][straight], data["pixels"][straight], data["sky"]
    assert np.array_equal(seen[car], pixels[car])
    assert (seen[: len(sky)] == sky[:, None]).all()
    assert not car[50].any()
    for column in (0, 95):  # kerb, with at most a little of the grass beside it
        assert seen[50, column, 0] > 110 and seen[50, column, 0] > seen[50, column, 1]
    assert np.abs(seen[50, 4:92].astype(int) - mujoco_road(50, 1.0)).max() <= 1


def test_the_ground_gets_the_mujoco_colours_and_keeps_the_near_checker(
    match: MujocoMatch,
) -> None:
    frame = road_frame()
    frame[50:53, :48] = GRASS
    frame[50:53, 60:72] = KERB
    frame[64:67] = np.rint(DARK)
    seen = match.view(frame).astype(int)
    for pixel, colour in (
        (seen[51, 5], (38, 86, 38)),
        (seen[51, 72], (225, 129, 129)),
        (seen[65, 0], MUJOCO_DARK),
        (seen[68, 0], MUJOCO_LIGHT),
    ):
        assert np.abs(pixel - colour).max() <= 1
    # A near cell's edge stays sharp: nothing smooths the pattern the fly judges its speed by.
    assert seen[67, 0, 0] - seen[66, 0, 0] >= 19
    # Cells finer than a pixel blend to the middle.
    middle = match.view(road_frame(np.mean([LIGHT, DARK], axis=0)))[65, 0].astype(int)
    assert np.abs(middle - np.mean([MUJOCO_DARK, MUJOCO_LIGHT], axis=0)).max() <= 1


def test_the_far_checker_fades_as_mujocos_does(match: MujocoMatch) -> None:
    with np.load(MATCH_DATA_PATH) as data:
        assert len(data["sky"]) == 48
    light, dark = (match.view(road_frame(c)).astype(int)[:, 0, 0] for c in (LIGHT, DARK))
    contrast = light - dark
    assert contrast[48] == 0 and np.all(contrast[49:52] <= 6)
    assert 14 <= contrast[52] <= 18 and np.all(contrast[56:66] >= 19)
    assert contrast[66] == 20


def test_a_thin_kerb_is_blended_not_lost(match: MujocoMatch) -> None:
    kerb, grass = np.array(KERB, dtype=float), np.array(GRASS, dtype=float)
    for road, light in ((LIGHT, 1.0), (DARK, 0.0)):
        for shares in ((0.2, 0.0), (0.5, 0.0), (0.8, 0.0), (0.3, 0.3)):
            rest = 1.0 - sum(shares)
            frame = road_frame(road)
            frame[53] = np.rint(shares[0] * kerb + shares[1] * grass + rest * np.array(road))
            seen = match.view(frame).astype(int)
            expected = (
                shares[0] * np.array([225, 129, 129])
                + shares[1] * np.array([38, 86, 38])
                + rest * mujoco_road(53, light)
            )
            assert np.abs(seen[53, 50] - expected).max() <= 2
            for row in (52, 54):
                assert np.abs(seen[row, 50] - mujoco_road(row, light)).max() <= 1
    # White paint and bright clouds at the horizon are not kerbs.
    assert np.ptp(match.view(road_frame((245, 245, 245)))[51, 50].astype(int)) < 30


def test_the_wheels_turn_with_the_steering_and_straighten_on_reset(match: MujocoMatch) -> None:
    with np.load(MATCH_DATA_PATH) as data:
        levels, cars, pixels = data["steer"], data["car"], data["pixels"]
    assert levels[0] == -1.0 and levels[-1] == 1.0 and levels[len(levels) // 2] == 0.0
    frame = road_frame()
    match.reset()
    straight = match.view(frame)
    seen = {}
    for steer in (-1.0, 1.0):
        match.reset()
        for _ in range(6):
            match.controls(ControlVector(steer, 0.0, 0.0), 8.5)  # 0.98 of the command
        seen[steer] = match.view(frame)
        level = int(np.argmin(np.abs(levels - 0.98 * steer)))
        assert np.array_equal(seen[steer][cars[level]], pixels[level][cars[level]])
        assert not np.array_equal(seen[steer], straight)
    assert not np.array_equal(seen[-1.0], seen[1.0])
    # Turned left (-1), the left wheel turns edge on and the right one shows its inner face.
    left, right = (seen[-1.0][56:76, :32], seen[1.0][56:76, :32])
    assert (left.mean(axis=-1) < 45).sum() != (right.mean(axis=-1) < 45).sum()
    match.reset()
    assert np.array_equal(match.view(frame), straight)


def test_a_frame_of_another_size_is_refused(match: MujocoMatch) -> None:
    with pytest.raises(ValueError, match="measured on"):
        match.view(np.zeros((48, 48, 3), dtype=np.uint8))


def steer_for(match: MujocoMatch, steers: list[float], speed: float) -> list[float]:
    match.reset()
    return [match.controls(ControlVector(steer, 0.0, 0.0), speed).steer for steer in steers]


def test_held_steering_settles_weaker_at_speed_and_keeps_its_sign(match: MujocoMatch) -> None:
    for steer in (-1.0, -0.1, 0.0, 0.3, 1.0):
        for speed, scale in ((0.0, 0.95), (21.0, 0.865), (30.0, 0.805), (90.0, 0.835)):
            sent = steer_for(match, [steer] * 6, speed)
            assert sent[-1] == pytest.approx(steer * scale)
            assert all(value * steer >= 0.0 for value in sent)


def test_steering_answers_at_once_but_jitter_is_smoothed(match: MujocoMatch) -> None:
    step = steer_for(match, [0.4] * 4, 30.0)
    assert 0.5 < step[0] / step[-1] < 0.7  # most of it on the first tick: a short filter
    assert step == sorted(step)
    jitter = steer_for(match, [0.1, -0.1] * 20, 30.0)[8:]
    assert max(abs(value) for value in jitter) < 0.35 * 0.1


def test_reset_forgets_the_last_drives_steering(match: MujocoMatch) -> None:
    steer_for(match, [1.0] * 5, 20.0)
    match.reset()
    assert match.controls(ControlVector(0.0, 0.0, 0.0), 0.0).steer == 0.0


@pytest.mark.parametrize("speed", [0.0, 5.0, 10.0, 26.0, 80.0])
def test_pedals_are_released_at_zero_never_fall_and_stay_in_range(
    match: MujocoMatch, speed: float
) -> None:
    for name in ("throttle", "brake"):
        sent = []
        for level in np.linspace(0.0, 1.0, 101):
            pedals = {"throttle": 0.0, "brake": 0.0, name: float(level)}
            control = match.controls(ControlVector(0.0, **pedals), speed)
            sent.append(getattr(control, name))
            assert getattr(control, "brake" if name == "throttle" else "throttle") == 0.0
        assert sent[0] == 0.0 and sent[-1] == 1.0
        assert (np.diff(sent) >= -1e-9).all()


def test_light_pedals_are_the_measured_ones(match: MujocoMatch) -> None:
    # At 13.5 m/s AC needs 62% throttle for MuJoCo's 10% (+2.0 m/s2), 70% brake for its 20%.
    sent = match.controls(ControlVector(0.0, 0.1, 0.0), 13.5)
    assert sent.throttle == pytest.approx(0.62, abs=0.01)
    assert match.controls(ControlVector(0.0, 0.0, 0.2), 13.5).brake == pytest.approx(0.70, abs=0.01)


def test_ac_sky_keeps_acs_sky_and_what_stands_against_it(match: MujocoMatch) -> None:
    frame = road_frame()
    frame[:30] = (120, 170, 230)  # AC's sky
    frame[30:47] = (30, 70, 25)  # a line of trees against it, whole rows so the squeeze keeps them
    frame[47] = GRASS  # AC's plain grass just above MuJoCo's horizon
    seen = MujocoMatch(ac_sky=1.0).view(frame)
    with np.load(MATCH_DATA_PATH) as data:
        car, mujoco_sky = data["car"][len(data["steer"]) // 2], data["sky"]
    sky = ~car[:47]
    assert np.array_equal(seen[:47][sky], frame[:47][sky])
    assert (seen[47][~car[47]] == mujoco_sky[47]).all()
    assert np.array_equal(seen[48:], match.view(frame)[48:])  # the ground is matched as before
    assert not np.array_equal(match.view(frame)[:48], frame[:48])  # off by default
    half = MujocoMatch(ac_sky=0.5).view(frame)[:47].astype(int)
    expected = np.rint(
        mujoco_sky[:47, None] + 0.5 * (frame[:47].astype(int) - mujoco_sky[:47, None])
    )
    assert np.abs(half[sky] - expected[sky]).max() <= 1  # faded in
    with pytest.raises(ValueError, match="ac_sky must be in"):
        MujocoMatch(ac_sky=1.5)


def test_ac_sky_needs_the_match() -> None:
    with pytest.raises(ValueError, match="ac_sky needs match_mujoco"):
        AssettoCorsaTrack(FakeAc(realtime=False, drift=0.0), ac_sky=0.5)


def test_the_env_shows_the_matched_frame_and_sends_matched_controls(match: MujocoMatch) -> None:
    car = FakeAc(realtime=False, drift=0.0)
    env = AssettoCorsaTrack(car, match_mujoco=True)
    raw = car._frame()
    frame, _ = env.reset()
    assert np.array_equal(frame, match.view(raw))
    frame, *_ = env.step(ControlVector(0.1, 0.2, 0.0))
    match.reset()
    first = match.controls(ControlVector(0.1, 0.2, 0.0), 0.0)
    assert car.control == first
    assert np.array_equal(frame, match.view(car._frame()))
    env.step(ControlVector(0.1, 0.2, 0.0))
    assert car.control.steer > first.steer
    env.reset()
    env.step(ControlVector(0.1, 0.2, 0.0))
    assert car.control == first  # a new episode starts with a clean filter

    plain = AssettoCorsaTrack(FakeAc(realtime=False, drift=0.0))
    plain.reset()
    plain.step(ControlVector(0.1, 0.2, 0.0))
    assert plain.car.control == ControlVector(0.1, 0.2, 0.0)  # off by default

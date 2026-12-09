"""Make Assetto Corsa look and respond like the MuJoCo car a fly learned in (GH-29).

A fly trained on the practice track meets three differences in AC, all measured on Nov 30, 2026
(docs/assetto-corsa-training.md, "Matching AC to MuJoCo"):

- **View.** :meth:`MujocoMatch.view` takes the middle square of AC's squeezed 4:3 capture, which
  also drops AC's sidebar, and draws the MuJoCo car's nose and wheels, turned as its wheels
  would be, and its plain sky over it.
  ``scripts/ac_view_app`` puts AC's camera where the MuJoCo head camera is, hides AC's own car
  and scenery, and draws MuJoCo's kerbs, grass and checkered road on AC's own track. The ground
  is live, in MuJoCo's colours. Without the kerbs and grass the 5090 lap-teacher brain drove
  231 m from 12 starts, with them 627 m. Without the checker it does not brake: fading it on
  MuJoCo's own frames stops it braking there too.
- **Pedals.** 50% throttle at 49 km/h gives 11.4 m/s² in MuJoCo and 1.2 in AC, and AC's brake
  pedal is curved. :meth:`MujocoMatch.controls` sends the AC pedal whose measured acceleration at
  this speed matches MuJoCo's, up to the most AC's car can do. A released pedal stays released.
- **Steering.** The MuJoCo wheels smooth the command (18.3 direction changes a second with
  jitter on it, 6.5 at the wheels) and reach less of it at speed; AC's follow it on the same
  tick. Unmatched, the fly's steering chattered above 100 km/h. ``controls`` filters the
  command as the MuJoCo wheels do and scales it so the car turns as much.

The car's speed picks the pedals and the steering scale; the fly never sees it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fly_driver.interface import FRAME_SHAPE, ControlVector, Frame

__all__ = ["MATCH_DATA_PATH", "MujocoMatch"]

#: ``car`` (mask) and ``pixels`` of the MuJoCo car at each ``steer`` wheel angle (share of lock,
#: from ``scripts/ac_match_car.py``), the ``sky`` of its camera's frame, and the pedal tables:
#: ``throttle`` and ``brake``, AC's pedal by ``speed_mps`` row and MuJoCo's pedal (``level``).
MATCH_DATA_PATH = Path(__file__).parent / "data" / "ac_mujoco_match.npz"

#: AC captures 640x480 and squeezes it to a square frame; the middle 480 columns are square.
_CAPTURE_WIDTH, _CAPTURE_HEIGHT = 640, 480

#: The practice track's ground colours: the road's checker, the median grass, and a whole pixel
#: of kerb (its red and white stripes together; the median kerb pixel is part road and grass).
_ROAD_DARK, _ROAD_LIGHT = (56.0, 56.0, 61.0), (76.0, 76.0, 84.0)
_GRASS, _EDGE = (38.0, 86.0, 38.0), (225.0, 129.0, 129.0)

#: How AC shows what ``scripts/ac_view_app`` draws, at the held clock: medians of a 640x480
#: capture (Dec 1, 2026). The checker's dark cells are its light ones' colour, dimmer.
_AC_EDGE, _AC_GRASS = (253.0, 5.0, 6.0), (9.0, 225.0, 11.0)
_AC_ROAD_LIGHT, _AC_DARK_SHARE = (159.0, 154.0, 142.0), 0.206

#: How much of the checker MuJoCo still shows in each row from the horizon down, and all of it
#: below: its road brightness spread over AC's (a teacher lap of each, Dec 1, 2026, AC's with
#: area-averaged capture). MuJoCo filters the far road to plain grey; AC's capture still shows
#: some of its cells there.
_CHECKER_ROWS = np.array(
    [0.0, 0.24, 0.28, 0.15, 0.81, 0.71, 0.94, 0.91, 0.99, 0.98, 1.0], dtype=np.float32
)

#: Shares of kerb or grass below this are noise, not paint.
_LEAST_SHARE = 0.04

#: The MuJoCo wheels' response to the last four steering commands, newest first: least squares
#: on 7,800 steps of a jittered teacher lap (0.034 of lock RMSE on held-out blocks, against
#: 0.064 for the command itself), here with unit gain. About 11 ms of delay: AC's image may
#: already be ~50 ms late (a rough estimate), so the filter must stay short.
_STEER_TAPS = np.array([0.59, 0.31, 0.05, 0.05])

#: AC's steering command per filtered MuJoCo command, by speed (m/s): MuJoCo's share of the
#: command reached (0.98 down to 0.77) times its yaw rate per wheel angle and speed (0.0755),
#: over AC's (0.0778, 0.0788, 0.0816, 0.0759, 0.0701). Too few samples above 48 m/s: held.
_STEER_SPEEDS = (8.5, 14.5, 21.0, 30.0, 41.5)
_STEER_SCALES = (0.95, 0.92, 0.865, 0.805, 0.835)
#: The share of the command MuJoCo's wheels reach at those speeds.
_STEER_REACHED = (0.98, 0.96, 0.935, 0.81, 0.775)


#: From a pixel to its share of kerb, of grass, and of road times how light the road is.
_UNMIX = np.linalg.inv(np.array([_AC_EDGE, _AC_GRASS, _AC_ROAD_LIGHT])).astype(np.float32)


def _mujoco_ground(ground: np.ndarray) -> np.ndarray:
    """AC's ground pixels in the practice track's colours.

    Every painted pixel is a mix of kerb, grass and road: a kerb is thinner than a pixel a few
    metres away. MuJoCo blends them, so each pixel here is the same mix of MuJoCo's colours,
    with the far road's checker faded as MuJoCo fades it. ``ground`` starts at the horizon.
    """
    mix = ground @ _UNMIX
    paint = np.where(mix[..., :2] < _LEAST_SHARE, 0.0, mix[..., :2])
    paint /= np.maximum(paint.sum(axis=-1, keepdims=True), 1.0)
    road = 1.0 - paint.sum(axis=-1)
    light = np.clip((mix[..., 2] - _AC_DARK_SHARE * road) / (1.0 - _AC_DARK_SHARE), 0.0, road)
    kept = np.ones(len(ground), dtype=np.float32)
    kept[: len(_CHECKER_ROWS)] = _CHECKER_ROWS
    light = 0.5 * road + kept[:, None] * (light - 0.5 * road)
    dark_road, light_road = np.array([_ROAD_DARK, _ROAD_LIGHT], dtype=np.float32)
    out = paint @ np.array([_EDGE, _GRASS], dtype=np.float32)
    out += road[..., None] * dark_road + light[..., None] * (light_road - dark_road)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


class MujocoMatch:
    """The frame and control changes between a MuJoCo-trained fly and Assetto Corsa.

    Call :meth:`reset` whenever the car is put back at rest, and :meth:`controls` once a step.

    Args:
        path: The measured data.
        ac_sky: How much of AC's own sky, and what stands against it (trees, stands, buildings,
            once ``scripts/ac_view_app`` shows them), shows through MuJoCo's plain sky: 0 none,
            1 all of it. The first stage back to AC's own picture, faded in.
    """

    def __init__(self, path: Path = MATCH_DATA_PATH, *, ac_sky: float = 0.0) -> None:
        if not 0.0 <= ac_sky <= 1.0:
            raise ValueError(f"ac_sky must be in [0, 1], got {ac_sky}")
        self._ac_sky = float(ac_sky)
        self._steers = np.zeros(len(_STEER_TAPS))
        self._wheel = 0.0  # the MuJoCo wheels' angle now, as a share of lock
        with np.load(path) as data:
            self._cars = [
                (mask, colours[mask])
                for mask, colours in zip(data["car"], data["pixels"], strict=True)
            ]
            self._sky = data["sky"][:, None]
            self._speeds = data["speed_mps"]
            self._levels = data["level"]
            self._throttle = data["throttle"]
            self._brake = data["brake"]
        width = FRAME_SHAPE[1]
        kept = width * _CAPTURE_HEIGHT / _CAPTURE_WIDTH
        columns = (np.arange(width) + 0.5) * kept / width + (width - kept) / 2.0 - 0.5
        self._left = np.floor(columns).astype(int)
        self._weight = (columns - self._left).astype(np.float32)[None, :, None]

    def reset(self) -> None:
        """Forget the last steering commands: the car is at rest, its wheels straight."""
        self._steers[:] = 0.0
        self._wheel = 0.0

    def view(self, frame: Frame) -> Frame:
        """AC's frame as the MuJoCo car's camera would show it, its wheels where the last
        :meth:`controls` left them."""
        if frame.shape != FRAME_SHAPE:
            raise ValueError(f"the match was measured on {FRAME_SHAPE} frames, got {frame.shape}")
        pixels = frame.astype(np.float32)
        square = pixels[:, self._left] * (1.0 - self._weight)
        square += pixels[:, self._left + 1] * self._weight
        out = np.empty(FRAME_SHAPE, dtype=np.uint8)
        sky = len(self._sky)
        if self._ac_sky:
            top = square[:sky]
            # AC's plain grass shows a row or two above MuJoCo's horizon, where MuJoCo has sky.
            ac = np.where((top @ _UNMIX)[..., 1:2] > 0.5, self._sky, top)
            out[:sky] = np.clip(np.rint(self._sky + self._ac_sky * (ac - self._sky)), 0, 255)
        else:
            out[:sky] = self._sky
        out[sky:] = _mujoco_ground(square[sky:])
        mask, colours = self._cars[round((self._wheel + 1.0) / 2.0 * (len(self._cars) - 1))]
        out[mask] = colours
        return out

    def controls(self, control: ControlVector, speed_mps: float) -> ControlVector:
        """The AC controls that answer like ``control`` does in MuJoCo at ``speed_mps``."""
        self._steers = np.roll(self._steers, 1)
        self._steers[0] = control.steer
        steer = float(_STEER_TAPS @ self._steers)
        self._wheel = steer * float(np.interp(speed_mps, _STEER_SPEEDS, _STEER_REACHED))
        scale = np.interp(speed_mps, _STEER_SPEEDS, _STEER_SCALES)
        return ControlVector.clipped(
            float(scale * steer),
            self._pedal(self._throttle, control.throttle, speed_mps),
            self._pedal(self._brake, control.brake, speed_mps),
        )

    def _pedal(self, table: np.ndarray, pedal: float, speed_mps: float) -> float:
        if pedal <= 0.0:
            return 0.0
        at_speed = [np.interp(pedal, self._levels, row) for row in table]
        return float(np.interp(speed_mps, self._speeds, at_speed))

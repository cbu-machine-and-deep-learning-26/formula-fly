"""Render the MuJoCo car's nose and turned front wheels for the Assetto Corsa view (GH-29).

    python scripts/ac_match_car.py

The fly's camera sees its own front wheels turn, so the AC view has to show them too. This
renders the practice car, parked, with its wheels at ``LEVELS`` angles across the lock, and
replaces ``steer``, ``car`` and ``pixels`` in ``fly_driver/envs/data/ac_mujoco_match.npz``.
Everything else in the file is kept. Needs MuJoCo.
"""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fly_driver.envs.car import CarConfig  # noqa: E402
from fly_driver.envs.mujoco_match import MATCH_DATA_PATH  # noqa: E402
from fly_driver.envs.practice_track import PracticeTrack  # noqa: E402
from fly_driver.envs.scene import SceneConfig  # noqa: E402
from fly_driver.interface import FRAME_SHAPE  # noqa: E402

LEVELS = 41
#: The tyres' shading changes slightly as they roll: average a quarter turn of it.
ROLLS_RAD = np.linspace(0.0, np.pi / 2.0, 6, endpoint=False)


def main() -> None:
    """Render every level and rewrite the data file."""
    env = PracticeTrack(scene=SceneConfig(racing_line=False))
    env.reset(seed=0)
    model, data = env._model, env._data  # noqa: SLF001  the render needs the simulation itself
    car_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "car")
    car_geoms = [
        g for g in range(model.ngeom) if model.body_rootid[model.geom_bodyid[g]] == car_body
    ]
    segments = mujoco.Renderer(model, *FRAME_SHAPE[:2])
    segments.enable_segmentation_rendering()
    visible = mujoco.MjvOption()
    visible.geomgroup[3] = 0

    levels = np.linspace(-1.0, 1.0, LEVELS)
    masks, colours = [], []
    for level in levels:
        frames = []
        for roll in ROLLS_RAD:
            for side in ("fl", "fr"):
                # A positive joint angle turns left; a positive steer turns right.
                data.joint(f"steer_{side}").qpos[0] = -level * CarConfig().max_steer_rad
                data.joint(f"roll_{side}").qpos[0] = roll
            mujoco.mj_forward(model, data)
            frames.append(env._render())  # noqa: SLF001
        segments.update_scene(data, camera="fly_head", scene_option=visible)
        ids = segments.render()
        is_geom = ids[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        mask = is_geom & np.isin(ids[..., 0], car_geoms)
        masks.append(mask)
        colours.append(np.rint(np.mean(frames, axis=0)).astype(np.uint8) * mask[..., None])

    with np.load(MATCH_DATA_PATH) as old:
        arrays = {name: old[name] for name in old.files}
    arrays.update(steer=levels, car=np.array(masks), pixels=np.array(colours))
    np.savez_compressed(MATCH_DATA_PATH, **arrays)
    print(
        f"{MATCH_DATA_PATH}: {LEVELS} wheel angles, {MATCH_DATA_PATH.stat().st_size / 1e3:.0f} kB"
    )


if __name__ == "__main__":
    main()

"""Record the driving teacher's Assetto Corsa laps for behaviour cloning (GH-29).

    python scripts/bc_record_teacher.py data/teacher_laps --laps 10

Run on the AC PC with the env server up and no trainer connected. Writes one
:class:`~fly_driver.training.bc_data.HumanLaps` file per lap (``lap_00.npz``, ...), so a stopped
recording keeps its finished laps: run it again and it records only the missing ones. Odd laps
stop and start again every 300-900 m. See ``fly_driver/training/teacher_laps.py``.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fly_driver.training.config import TrainConfig  # noqa: E402
from fly_driver.training.env_factory import build_env  # noqa: E402
from fly_driver.training.teacher_laps import record_lap  # noqa: E402

RESTART_M = (300.0, 900.0)


def main() -> None:
    """Record the missing laps."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--config", default="fly_driver/configs/train_flyvis_cx_ac_lap.yaml")
    parser.add_argument("--laps", type=int, default=10)
    parser.add_argument("--fraction", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    env_config = replace(TrainConfig.from_yaml(args.config).env, max_steps=10**6)
    with build_env(env_config) as env:
        teacher = env.driving_teacher(fraction=args.fraction, lookahead_s=0.6)
        for lap in range(args.laps):
            path = args.out / f"lap_{lap:02d}.npz"
            if path.exists():
                print(f"{path} exists, kept", flush=True)
                continue
            rng = np.random.default_rng([args.seed, lap])
            restart_m = RESTART_M if lap % 2 else None
            data, stats = record_lap(env, teacher, rng, lap=lap, restart_m=restart_m)
            env.reset()  # stop the car: saving takes seconds
            data.save(path)
            summary = ", ".join(f"{name} {value:.4g}" for name, value in stats.items())
            print(f"{path}: {len(data)} frames, {summary}", flush=True)


if __name__ == "__main__":
    main()

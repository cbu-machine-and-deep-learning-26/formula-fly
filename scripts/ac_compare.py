"""Drive checkpoints in Assetto Corsa from the same starts and compare them (GH-29).

    python scripts/ac_compare.py base=weights/lap_teacher_20261106/policy_best.pt \\
        clone=runs/bc_ac_teacher/policy_final.pt --out logs/compare.json

Run on the AC PC with the env server up and no trainer connected. Every driver drives once from
each start, spread evenly round the lap, up to ``--cap-m``. The teacher drives the car to each
start, then it is reset at rest. The checkpoints share ``--config``'s eye, brain and policy
shapes, and each needs its ``brain_*.pt`` beside it. Drives use the policy's mean action.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fly_driver.analysis.paired_starts import next_drive, paired_difference  # noqa: E402
from fly_driver.interface import FRAME_RATE_HZ, FRAME_SHAPE  # noqa: E402
from fly_driver.training.config import TrainConfig  # noqa: E402
from fly_driver.training.env_factory import build_env  # noqa: E402
from fly_driver.training.train import load_driver  # noqa: E402

#: A steering change this small, as a share of full lock, is not a change of direction.
STEER_STEP = 0.02
FAST_MPS = 100.0 / 3.6


def drive(env, driver, start_m: float, cap_m: float) -> dict[str, float | str]:
    """One drive from ``start_m``."""
    driver.reset(seed=0)  # before the env's reset: a slow reset after it makes the first step late
    frame, info = env.reset(options={"start_m": start_m})
    steers, speeds, distance_m, terminated, truncated = [], [], 0.0, False, False
    started_m = info["arclength_m"]
    # What AC is sent, after the matched steering filter: that is the chatter on screen.
    apply = env.car.apply
    env.car.apply = lambda control: (steers.append(control.steer), apply(control))[1]
    try:
        while not (terminated or truncated or distance_m >= cap_m):
            frame, _, terminated, truncated, info = env.step(driver.act(frame))
            speeds.append(info["speed_mps"])
            distance_m += info["progress_m"]
    finally:
        env.car.apply = apply
    changes = np.diff(steers)
    signs = np.where(np.abs(changes) > STEER_STEP, np.sign(changes), 0.0)
    flips = signs[1:] * signs[:-1] < 0
    fast = np.array(speeds[2:]) > FAST_MPS
    end = "crash" if info["crashed"] else "stall" if info["stalled"] else "late"
    return {
        "started_m": started_m,
        "distance_m": min(distance_m, cap_m),
        "end": "cap" if distance_m >= cap_m else end,
        "seconds": len(steers) / FRAME_RATE_HZ,
        "top_kmh": 3.6 * max(speeds),
        "fast_s": float(fast.sum()) / FRAME_RATE_HZ,
        "fast_flips": int((flips & fast).sum()),
    }


def main() -> None:
    """Drive every checkpoint from every start, then compare each with the first."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("drivers", nargs="+", help="name=policy_*.pt; the first is the baseline")
    parser.add_argument("--config", default="fly_driver/configs/train_flyvis_cx_ac_lap.yaml")
    parser.add_argument("--starts", type=int, default=12)
    parser.add_argument("--cap-m", type=float, default=1000.0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = TrainConfig.from_yaml(args.config)
    # 25 late ticks, not 5: the eye's first step after a long move can be slow.
    params = {**config.env.params, "max_missed_ticks": 25}
    with build_env(replace(config.env, params=params), training=True) as env:
        drivers = {}
        for item in args.drivers:
            name, _, path = item.partition("=")
            drivers[name] = load_driver(config, path, env)
            drivers[name].act(np.zeros(FRAME_SHAPE, dtype=np.uint8))
        _, info = env.reset()
        lap_m = env.car.telemetry().track_length_m
        starts = [lap_m * (index + 0.5) / args.starts for index in range(args.starts)]
        pending = [(start, name) for start in starts for name in drivers]
        rows = []
        while pending:
            start, name = next_drive(pending, info["arclength_m"], lap_m)
            pending.remove((start, name))
            row = {"driver": name, "start_m": start, **drive(env, drivers[name], start, args.cap_m)}
            rows.append(row)
            args.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
            print(
                f"{len(rows)}: {name} from {start:.0f} m (at {row['started_m']:.0f}): "
                f"{row['distance_m']:.0f} m, {row['end']}, top {row['top_kmh']:.0f} km/h",
                flush=True,
            )
            info = {"arclength_m": env.car.telemetry().lap_dist_m}
        env.reset()  # stop the car

    distances = {
        name: {row["start_m"]: row["distance_m"] for row in rows if row["driver"] == name}
        for name in drivers
    }
    for name, by_start in distances.items():
        mine = [row for row in rows if row["driver"] == name]
        ends = {end: sum(row["end"] == end for row in mine) for end in ("cap", "crash", "stall")}
        fast_s = sum(row["fast_s"] for row in mine)
        rate = sum(row["fast_flips"] for row in mine) / fast_s if fast_s else float("nan")
        print(
            f"{name}: mean {np.mean(list(by_start.values())):.0f} m, median "
            f"{np.median(list(by_start.values())):.0f} m, {ends}, "
            f"steering direction changes above 100 km/h {rate:.1f}/s over {fast_s:.0f} s"
        )
    baseline, *others = drivers
    for name in others:
        mean, low, high = paired_difference(distances[name], distances[baseline])
        print(f"{name} - {baseline}: {mean:+.0f} m a start (95% {low:+.0f} to {high:+.0f})")


if __name__ == "__main__":
    main()

"""Record what matching Assetto Corsa to the MuJoCo car needs (GH-29). Run on the AC PC.

    python scripts/ac_calibrate.py record logs/ac_lap.npz     # a teacher lap: frames and targets
    python scripts/ac_calibrate.py sweep logs/ac_pedals.npz   # pedal responses on the straights

``record`` saves each frame the env gives the fly with the teacher's controls for it, so image
changes can be compared by how well the brain steers. ``sweep`` has the teacher steer while it
holds random throttle and brake levels (and launches from rest) wherever the road is straight,
and saves what was asked for and the speed that followed.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fly_driver.interface import ControlVector  # noqa: E402
from fly_driver.training.config import TrainConfig  # noqa: E402
from fly_driver.training.env_factory import build_env  # noqa: E402

CONFIG = "fly_driver/configs/train_flyvis_cx_ac_lap.yaml"
#: Straight enough to measure pedals alone: the teacher's steering, as a share of full lock.
STRAIGHT_STEER = 0.08
TEACHER, THROTTLE, BRAKE, LAUNCH = 0, 1, 2, 3


def connect(config: str, fraction: float):
    """The AC env with no episode ends of its own, and its teacher."""
    env_config = TrainConfig.from_yaml(config).env
    params = {**env_config.params, "max_missed_ticks": None, "stall_s": None}
    env = build_env(replace(env_config, max_steps=10**6, params=params))
    return env, env.driving_teacher(fraction=fraction, lookahead_s=0.6)


def record(env, teacher, out: str, max_s: float) -> None:
    """One lap's distance of the teacher's driving."""
    frame, info = env.reset()
    env.show_driver("teacher")
    frames, states, controls, missed, driven = [], [], [], [], 0.0
    started = time.perf_counter()
    while driven < env.centerline.length and time.perf_counter() - started < max_s:
        control = ControlVector.clipped(*teacher.targets(*info["teacher_state"])[0].tolist())
        frames.append(frame)
        states.append(info["teacher_state"])
        controls.append(control.to_array())
        frame, _, terminated, truncated, info = env.step(control)
        missed.append(info["missed_ticks"])
        driven += info["progress_m"]
        if terminated or truncated:
            print(f"ended at {info['arclength_m']:.0f} m, tyres out {info['tyres_out']}")
            break
    arrays = {"frames": frames, "states": states, "controls": controls, "missed": missed}
    np.savez_compressed(out, **{name: np.array(rows) for name, rows in arrays.items()})
    print(f"recorded {len(frames)} steps, {driven:.0f} m, {sum(missed)} missed ticks -> {out}")


def sweep(env, teacher, out: str, seconds: float, seed: int) -> None:
    """Random pedal holds on the straights; the teacher drives everywhere else."""
    rng = np.random.default_rng(seed)
    _, info = env.reset()
    env.show_driver("teacher")
    rows, mode, level, until, stopped = [], TEACHER, 0.0, 0, False
    for step in range(int(seconds * env.frame_rate_hz)):
        arclength, speed, lateral, heading = info["teacher_state"]
        control = ControlVector.clipped(
            *teacher.targets(arclength, speed, lateral, heading)[0].tolist()
        )
        if step >= until:
            mode = int(rng.choice([THROTTLE, BRAKE, LAUNCH], p=[0.45, 0.35, 0.2]))
            level = float(rng.integers(1, 11)) / 10.0
            until, stopped = step + (400 if mode == LAUNCH else 60), False
        below_target = speed < float(teacher.target_speed(arclength, speed)) - 1.0
        used, pedals = TEACHER, (control.throttle, control.brake)
        if abs(control.steer) < STRAIGHT_STEER:
            if mode == THROTTLE and below_target:
                used, pedals = THROTTLE, (level, 0.0)
            elif mode == BRAKE and speed > 2.0:
                used, pedals = BRAKE, (0.0, level)
            elif mode == LAUNCH:
                stopped = stopped or speed < 0.5
                if not stopped:
                    pedals = (0.0, 0.7)
                elif below_target and speed < 20.0:
                    used, pedals = LAUNCH, (level, 0.0)
                else:
                    until = step
        sent = ControlVector(control.steer, *pedals)
        _, _, terminated, truncated, info = env.step(sent)
        rows.append([used, *sent.to_array(), speed, info["speed_mps"], info["missed_ticks"], step])
        if terminated or truncated:
            print(f"reset at {info['arclength_m']:.0f} m, tyres out {info['tyres_out']}")
            _, info = env.reset()
            env.show_driver("teacher")
            until = step  # a new hold, so no row spans the reset
        if step % 3000 == 2999:
            np.savez_compressed(out, rows=np.array(rows))
            print(f"{(step + 1) / env.frame_rate_hz:.0f} s, {len(rows)} rows", flush=True)
    np.savez_compressed(out, rows=np.array(rows))
    env.reset()  # stop the car
    print(f"saved {len(rows)} rows -> {out}")


def main() -> None:
    """Parse the command and run it."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("what", choices=("record", "sweep"))
    parser.add_argument("out")
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--fraction", type=float, default=0.75)
    parser.add_argument("--seconds", type=float, default=600.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    env, teacher = connect(args.config, args.fraction)
    with env:
        if args.what == "record":
            record(env, teacher, args.out, args.seconds)
        else:
            sweep(env, teacher, args.out, args.seconds, args.seed)


if __name__ == "__main__":
    main()

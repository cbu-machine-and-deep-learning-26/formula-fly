"""Filming: a checkpoint drives AC (actions sampled as in training, no learning) until a lap.

    python scripts/ac_film_lap.py runs/ac_trees/best/policy_best.pt 5740 1500 3000

Run on the AC PC with the env server up and no trainer connected, like scripts/ac_compare.py.
It drives once from each start (AC lap metres) until one drive completes a lap, then saves that
drive's view (every 2nd frame) and telemetry to logs/film/lap.npz and its timing to
logs/film/lap.json, for finding the lap in AC's replay (scripts/ac_find_replay_lap.py).
"""

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W))
from fly_driver.interface import FRAME_SHAPE, ControlVector  # noqa: E402
from fly_driver.training.config import TrainConfig  # noqa: E402
from fly_driver.training.env_factory import build_env  # noqa: E402
from fly_driver.training.train import load_driver  # noqa: E402

config = TrainConfig.from_yaml(W / "fly_driver/configs/train_flyvis_cx_ac_lap.yaml")
params = {k: v for k, v in config.env.params.items() if k != "start_focus"}
out = W / "logs" / "film"
out.mkdir(exist_ok=True)
with build_env(replace(config.env, params=params), training=True) as env:
    driver = load_driver(config, sys.argv[1], env, device="cuda")
    policy = driver.policy

    def sampled(features):
        # As training drives: the mean alone never brakes for some corners (two crashes in 40 s).
        raw, _, _ = policy.sample(torch.as_tensor(features, device=policy.device)[None])
        return ControlVector.clipped(*raw[0].tolist())

    policy.act = sampled
    driver.act(np.zeros(FRAME_SHAPE, dtype=np.uint8))
    for start_m in map(float, sys.argv[2:]):
        driver.reset(seed=0)
        frame, info = env.reset(options={"start_m": start_m})
        t0, started_m = time.time(), info["arclength_m"]
        frames, rows, after_lap = [], [], None
        terminated = truncated = False
        while not (terminated or truncated) and (after_lap is None or after_lap > 0):
            control = driver.act(frame)
            frame, _, terminated, truncated, info = env.step(control)
            if len(rows) % 2 == 0:
                frames.append(frame)
            rows.append(
                (
                    time.time() - t0,
                    info["arclength_m"],
                    info["speed_mps"],
                    control.steer,
                    control.throttle,
                    control.brake,
                    info["lap_elapsed_s"] or 0.0,
                )
            )
            if info["lap_complete"] and after_lap is None:
                after_lap, lap_time = 150, info["lap_time"]
            elif after_lap is not None:
                after_lap -= 1
        end = time.time()
        result = {
            "start_m": start_m,
            "started_m": started_m,
            "t0": t0,
            "end": end,
            "seconds": end - t0,
            "lap": after_lap is not None,
            "lap_time": lap_time if after_lap is not None else None,
            "missed_ticks": env.missed_ticks,
            "ended": (
                "crash" if info.get("crashed") else "stall" if info.get("stalled") else "other"
            ),
        }
        print(json.dumps(result), flush=True)
        if after_lap is not None:
            np.savez_compressed(out / "lap.npz", frames=np.array(frames), rows=np.array(rows))
            (out / "lap.json").write_text(json.dumps(result))
            break
print("DRIVES DONE", flush=True)

"""Drive the checkpoint on Silverstone and on mirrored Silverstone from the same random starts.

Usage: mirror_eval.py <ckpt dir> <mirror 0|1> <drives>. Prints metres and lap per drive.
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from fly_driver.interface import ControlVector
from fly_driver.training.config import TrainConfig
from fly_driver.training.env_factory import build_env
from fly_driver.training.train import load_driver

ckpt, mirror, drives = Path(sys.argv[1]), bool(int(sys.argv[2])), int(sys.argv[3])
config = TrainConfig.from_yaml(ckpt / "config.yaml")
params = {k: v for k, v in config.env.params.items() if k not in ("start_focus", "teacher_drive", "teacher_weights")}
params.update(random_start=True, mirror=mirror)
env_config = replace(config.env, params=params, max_steps=9000)
env = build_env(env_config, training=True)
driver = load_driver(config, ckpt / "policy_best.pt", env)
device = next(driver.policy.parameters()).device
results = []
for seed in range(drives):
    torch.manual_seed(seed)
    frame, info = env.reset(seed=seed)
    driver.reset()
    distance, lapped = 0.0, False
    while True:
        features = driver.eye.encode(frame)
        if driver.brain is not None:
            features = driver.brain.step(features)
        with torch.no_grad(), torch.device(device):
            raw, _, _ = driver.policy.sample(torch.as_tensor(np.asarray(features), dtype=torch.float32, device=device)[None])
        frame, _, terminated, truncated, info = env.step(ControlVector.clipped(*raw[0].cpu().tolist()))
        distance += max(float(info.get("progress_m") or 0.0), 0.0)
        lapped |= bool(info.get("lap_complete"))
        if terminated or truncated:
            break
    end = "crash" if info.get("crashed") or info.get("off_track") else ("stall" if info.get("stalled") else "time")
    results.append(distance)
    print(f"{'mirror' if mirror else 'normal'} seed {seed}: {distance:6.0f} m  start {info.get('start_arclength_m', '?')}  end {end} at s={info.get('arclength_m', 0):.0f}" + ("  LAP" if lapped else ""), flush=True)
print(f"{'MIRROR' if mirror else 'NORMAL'} mean {np.mean(results):.0f} m over {drives} drives")

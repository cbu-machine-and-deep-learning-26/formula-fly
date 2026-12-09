"""The fly side: frames are validated, never resized, and resets reach the driver."""

from __future__ import annotations

import socket
from pathlib import Path

import numpy as np
import pytest

from fly_driver.bridge.fly_side import ConstantDriver, load_trained_driver, open_listener, serve
from fly_driver.bridge.wire import CONTROL, decode_control, recv_exactly, send_frame
from fly_driver.interface import FRAME_SHAPE, ControlVector

SHAPE = (4, 6, 3)


class CountingDriver(ConstantDriver):
    def __init__(self) -> None:
        super().__init__(ControlVector(0.5, 0.2, 0.0), SHAPE)
        self.resets = 0

    def reset(self, seed: int | None = None) -> None:
        self.resets += 1


def _connect(listener: socket.socket) -> socket.socket:
    return socket.create_connection(listener.getsockname()[:2])


def test_answers_every_frame_and_resets_only_on_flagged_frames() -> None:
    driver = CountingDriver()
    with open_listener("127.0.0.1", 0) as listener, _connect(listener) as car:
        for seq, is_reset in enumerate([True, False, False]):
            send_frame(car, seq, np.zeros(SHAPE, np.uint8), is_reset=is_reset)
        car.shutdown(socket.SHUT_WR)

        assert serve(driver, listener) == 3
        answers = [decode_control(recv_exactly(car, CONTROL.size)) for _ in range(3)]
    assert driver.resets == 1
    assert [seq for seq, _, _ in answers] == [0, 1, 2]
    assert all(control == driver.control for _, control, _ in answers)


@pytest.mark.usefixtures("cpu_default_device")
def test_trained_driver_loads_the_brain_beside_the_checkpoint(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from fly_driver.training import (
        BrainConfig,
        EnvConfig,
        EyeConfig,
        PolicyConfig,
        PPOConfig,
        TrainConfig,
    )
    from fly_driver.training.train import FINAL_CHECKPOINT, train_seed

    config = TrainConfig(
        name="cx",
        output_dir=str(tmp_path),
        seeds=(0,),
        total_env_steps=64,
        device="cpu",
        eye=EyeConfig(type="pixels", params={"downsample": 8}),
        brain=BrainConfig(type="central_complex", params={"neuron_count": 16, "output_dim": 4}),
        policy=PolicyConfig(hidden_sizes=(8,)),
        env=EnvConfig(type="dummy", max_steps=40, params={"frame_shape": FRAME_SHAPE}),
        ppo=PPOConfig(rollout_steps=64, minibatches=4, epochs=1),
    )
    run_dir = train_seed(config, 0).run_dir

    driver = load_trained_driver(run_dir / FINAL_CHECKPOINT)

    saved = torch.load(run_dir / "brain_final.pt", weights_only=True)
    for name, value in driver.brain.state_dict().items():
        assert torch.equal(value, saved[name]), name
    driver.reset()
    ControlVector.from_any(driver.act(np.zeros(FRAME_SHAPE, np.uint8)))


def test_wrong_frame_shape_raises_instead_of_resizing() -> None:
    with open_listener("127.0.0.1", 0) as listener, _connect(listener) as car:
        send_frame(car, 0, np.zeros((8, 6, 3), np.uint8), is_reset=True)
        with pytest.raises(ValueError, match="No implicit resize"):
            serve(CountingDriver(), listener)

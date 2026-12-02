"""The kerb and grass strips drawn in AC: they start at the edge and never cover road."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from fly_driver.envs.centerline import Centerline
from fly_driver.envs.track_edges import edge_strips

HALF_WIDTH_M, RADIUS_M, STRAIGHT_M = 6.0, 14.0, 300.0


@pytest.fixture
def hairpins(tmp_path: Path) -> Path:
    """Two straights 28 m apart, centre to centre, joined by tight hairpins."""
    path = tmp_path / "track.csv"
    centre, normal = [], []
    for along in np.linspace(0.0, STRAIGHT_M, 60, endpoint=False):
        centre.append((along, -RADIUS_M))
        normal.append((0.0, 1.0))
    for angle in np.linspace(-math.pi / 2, math.pi / 2, 20, endpoint=False):
        unit = (math.cos(angle), math.sin(angle))
        centre.append((STRAIGHT_M + RADIUS_M * unit[0], RADIUS_M * unit[1]))
        normal.append((-unit[0], -unit[1]))
    for along in np.linspace(STRAIGHT_M, 0.0, 60, endpoint=False):
        centre.append((along, RADIUS_M))
        normal.append((0.0, -1.0))
    for angle in np.linspace(math.pi / 2, 3 * math.pi / 2, 20, endpoint=False):
        unit = (math.cos(angle), math.sin(angle))
        centre.append((RADIUS_M * unit[0], RADIUS_M * unit[1]))
        normal.append((-unit[0], -unit[1]))
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["left_border_x", "left_border_y", "right_border_x", "right_border_y"])
        for point, left in zip(np.array(centre), np.array(normal), strict=True):
            writer.writerow([*(point + HALF_WIDTH_M * left), *(point - HALF_WIDTH_M * left)])
    return path


def test_strips_run_outwards_from_the_edges(hairpins: Path) -> None:
    line = Centerline.from_borders(hairpins)
    strips = edge_strips(hairpins)
    assert strips.shape[1:] == (2, 6, 2)
    assert len(strips) == pytest.approx(line.length / 4.0, abs=1)
    for side, sign in ((0, 1.0), (1, -1.0)):
        offsets = np.array(
            [[sign * line.project(*point).lateral for point in row[side, :2]] for row in strips]
        )
        np.testing.assert_allclose(offsets[:, 0], HALF_WIDTH_M, atol=0.4)
        np.testing.assert_allclose(offsets[:, 1] - offsets[:, 0], 1.0, atol=0.2)
        widths = np.linalg.norm(strips[:, side, -1] - strips[:, side, 1], axis=1)
        assert np.all(widths <= 100.0 + 1e-9)
    # Outside the loop there is room; between the straights there are 14 m of it, less margins.
    middle = np.argmin(np.abs(strips[:, 0, 0, 0] - 150.0) + (strips[:, 0, 0, 1] > 0.0) * 1e3)
    widths = np.linalg.norm(strips[middle, :, -1] - strips[middle, :, 1], axis=1)
    assert widths[1] == pytest.approx(100.0)
    assert 10.0 < widths[0] < 15.0


def test_grass_never_covers_road_or_kerb(hairpins: Path) -> None:
    line = Centerline.from_borders(hairpins).resample(2.0)
    strips = edge_strips(hairpins)
    grass = [
        (1.0 - share) * strips[:, :, 1] + share * strips[:, :, -1]
        for share in np.linspace(0.0, 1.0, 9)[1:]
    ]
    points = np.concatenate([layer.reshape(-1, 2) for layer in grass])
    gaps = np.linalg.norm(points[:, None] - line.points[None], axis=2).min(axis=1)
    assert gaps.min() > HALF_WIDTH_M + 1.0 - 0.3  # the edge, the kerb, the corners' chords

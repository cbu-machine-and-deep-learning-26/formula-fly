"""Kerb and grass strips along a track's edges, for drawing them in Assetto Corsa (GH-29).

The practice track has a 1 m kerb along every edge and grass beyond it. Silverstone in AC has
neither in many places: the run-off is the same asphalt as the road, so the edge the fly
learned to follow is missing from the picture. ``scripts/ac_view_app`` draws these strips on
AC's ground, from the same border file the driving teacher uses.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt

from fly_driver.envs.centerline import Centerline

__all__ = ["edge_strips"]

#: How far the grass points are from the kerb's outer edge, as shares of the grass's width. More
#: than one, because AC's ground is not flat.
_GRASS_SHARES = (0.05, 0.2, 0.5, 1.0)


def edge_strips(
    borders_csv: Path | str,
    *,
    spacing_m: float = 4.0,
    kerb_m: float = 1.0,
    grass_m: float = 100.0,
    margin_m: float = 1.0,
) -> npt.NDArray[np.float64]:
    """Points across each edge of the track, outwards, every ``spacing_m`` round the lap.

    The grass stops short wherever it would reach another stretch of road, such as the
    other side of a hairpin.

    Args:
        borders_csv: AssettoCorsaGym's track CSV (:meth:`Centerline.from_borders`).
        spacing_m: Distance between cross-sections along the lap.
        kerb_m: Width of the kerb, outside the edge.
        grass_m: The most grass outside the kerb.
        margin_m: Least distance from the grass to any other road's kerb.

    Returns:
        ``(stations, 2, 6, 2)``: left then right edge; the edge, the kerb's outer side and
        four grass points; ``(x, y)`` in the CSV's coordinates.
    """
    line = Centerline.from_borders(borders_csv).resample(spacing_m)
    left, right = (edge[:-1] for edge in line.edges())
    across = (left - right) / np.linalg.norm(left - right, axis=1, keepdims=True)
    widest = np.maximum(line.half_width_left, line.half_width_right)[:-1]
    keep_out = widest + kerb_m + margin_m

    strips = np.empty((len(left), 2, 2 + len(_GRASS_SHARES), 2))
    for side, (edge, outward) in enumerate(((left, across), (right, -across))):
        outer = edge + outward * kerb_m
        strips[:, side, 0], strips[:, side, 1] = edge, outer
        grass = _room(outer, outward, line.points[:-1], keep_out, grass_m, margin_m)
        for index, share in enumerate(_GRASS_SHARES):
            strips[:, side, 2 + index] = outer + outward * (share * grass)[:, None]
    return strips


def _room(
    start: npt.NDArray[np.float64],
    outward: npt.NDArray[np.float64],
    centre: npt.NDArray[np.float64],
    keep_out_m: npt.NDArray[np.float64],
    most_m: float,
    margin_m: float,
) -> npt.NDArray[np.float64]:
    """How far each ``start`` can go ``outward``, up to ``most_m``, before any road's keep-out."""
    room = np.zeros(len(start))
    clear = np.ones(len(start), dtype=bool)
    # Up to margin_m a point is still inside its own road's keep-out.
    for step in np.arange(margin_m + 0.5, most_m + 0.25, 0.5):
        points = start + outward * step
        gaps = np.linalg.norm(points[:, None] - centre[None], axis=2) - keep_out_m[None]
        clear &= gaps.min(axis=1) > 0.0
        room[clear] = step
    return room

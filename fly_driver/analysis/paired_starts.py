"""Comparing drivers from the same Assetto Corsa starts (GH-29).

Different stretches of the track are so different that the same set-up drove 319 m from some
starts and 61 m from others. So drivers are compared start by start, each from every start.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

__all__ = ["next_drive", "paired_difference"]


def next_drive(
    pending: Sequence[tuple[float, str]], position_m: float, lap_m: float, *, margin_m: float = 5.0
) -> tuple[float, str]:
    """The ``(start_m, driver)`` still to drive whose start comes up first.

    The car can only be driven forwards to a start, so this keeps the total driving short.
    Of two drivers due at the same start, the one with more drives left goes first, so neither
    always takes the first turn.

    Args:
        pending: The drives left, at least one.
        position_m: Where the car is.
        lap_m: The lap's length.
        margin_m: A start this close behind the car counts as here: a reset moves it a little.
    """
    left = {name: sum(1 for _, other in pending if other == name) for _, name in pending}
    return min(
        pending,
        key=lambda drive: ((drive[0] - position_m + margin_m) % lap_m, -left[drive[1]], drive[1]),
    )


def paired_difference(
    first: Mapping[float, float], second: Mapping[float, float], *, seed: int = 0
) -> tuple[float, float, float]:
    """How much farther ``first`` went than ``second`` from the same starts.

    Args:
        first: Distance by start.
        second: The other driver's, for the same starts.
        seed: Seeds the bootstrap over starts.

    Returns:
        The mean difference, and its 95% bootstrap interval's ends.

    Raises:
        ValueError: If the starts differ.
    """
    if set(first) != set(second) or not first:
        raise ValueError("both drivers need the same starts, at least one")
    gaps = np.array([first[start] - second[start] for start in sorted(first)])
    draws = np.random.default_rng(seed).choice(gaps, (10_000, len(gaps))).mean(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(gaps.mean()), float(low), float(high)

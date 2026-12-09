"""Paired starts: nothing skipped, forward only, and an honest interval."""

from __future__ import annotations

import pytest

from fly_driver.analysis.paired_starts import next_drive, paired_difference


def test_next_drive_goes_forwards_over_the_line_and_takes_turns() -> None:
    pending = [(100.0, "a"), (100.0, "b"), (900.0, "a")]
    assert next_drive(pending, 500.0, 1000.0) == (900.0, "a")
    assert next_drive(pending, 950.0, 1000.0) == (100.0, "a")  # a has more drives left
    assert next_drive([(100.0, "a"), (100.0, "b"), (900.0, "b")], 950.0, 1000.0) == (100.0, "b")
    assert next_drive(pending, 102.0, 1000.0) == (100.0, "a")  # just behind counts as here
    assert next_drive(pending, 110.0, 1000.0) == (900.0, "a")


def test_every_drive_is_done_once() -> None:
    pending = [(float(start), name) for start in range(0, 1000, 100) for name in "ab"]
    done, position = [], 0.0
    while pending:
        drive = next_drive(pending, position, 1000.0)
        pending.remove(drive)
        done.append(drive)
        position = (drive[0] + 130.0) % 1000.0
    assert len(done) == len(set(done)) == 20


def test_paired_difference_uses_the_same_starts() -> None:
    second = {float(start): 100.0 * start for start in range(12)}
    mean, low, high = paired_difference({s: d + 50.0 for s, d in second.items()}, second)
    assert mean == low == high == pytest.approx(50.0)
    noisy = {s: d + (200.0 if s % 2 else -200.0) for s, d in second.items()}
    mean, low, high = paired_difference(noisy, second)
    assert low < 0.0 < high and mean == pytest.approx(0.0)
    with pytest.raises(ValueError, match="same starts"):
        paired_difference({1.0: 5.0}, {2.0: 5.0})

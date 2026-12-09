"""Write the kerb and grass strips ``scripts/ac_view_app`` draws in Assetto Corsa (GH-29).

    python scripts/ac_view_edges.py <track borders csv> logs/track_edges.csv

One line per cross-section: twelve points (left edge outwards, then right edge outwards) as AC's
``x,z``. AssettoCorsaGym's ``x`` is AC's ``z`` and its ``y`` is AC's ``x``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fly_driver.envs.track_edges import edge_strips  # noqa: E402


def main() -> None:
    """Write the file."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("borders", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    strips = edge_strips(args.borders)
    rows = strips[..., ::-1].reshape(len(strips), -1)
    np.savetxt(args.out, rows, fmt="%.3f", delimiter=",")
    print(f"{args.out}: {len(rows)} cross-sections")


if __name__ == "__main__":
    main()

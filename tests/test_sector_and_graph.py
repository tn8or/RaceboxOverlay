"""
Pytest-compatible tests for sector color and significant lap selection.
Run with: pytest -q
"""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from commons import (
    compute_sector_color,
    compute_significant_laps_for_speed_graph,
)


def test_compute_sector_color_basic():
    # No historical -> session best is green, otherwise gray
    series = [30.2, 27.8, 29.1]
    # lap 2 sector time is session best
    assert compute_sector_color(None, series, 27.8, 3) == (0, 255, 0, 255)
    # lap 1 not session best
    assert compute_sector_color(None, series, 30.2, 3) == (180, 180, 180, 180)

    # With historical: beating historical -> purple
    assert compute_sector_color(28.0, series, 27.8, 3) == (128, 0, 128, 255)


def test_compute_significant_laps_for_speed_graph():
    # Current lap active, no historical; show current and session best among completed
    laps = [82.5, 79.2, 81.0]
    # Expect session-best among completed (lap 2) and current (lap 4)
    assert compute_significant_laps_for_speed_graph(None, laps, 4) == [2, 4]

    # With historical and a purple in-session lap
    laps2 = [82.5, 79.2, 77.8, 79.0]
    # current lap 5 -> include 5, purple lap 3, and green lap 3 is same as purple so not repeated
    assert compute_significant_laps_for_speed_graph(78.0, laps2, 5) == [3, 5]

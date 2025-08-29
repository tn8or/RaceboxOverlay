"""
Sector color edge-case tests.
Run with: pytest -q
"""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from commons import compute_sector_color


def test_sector_color_no_historical_with_none_and_context():
    # None values should be ignored; best among available is 27.8
    series = [30.2, None, 27.8, 29.1]
    # Context up to 2 laps: available times [30.2, None] => best=30.2
    assert compute_sector_color(None, series, 30.2, 2) == (0, 255, 0, 255)
    # Context up to 4 laps: best=27.8 (lap 3), a slower time is gray
    assert compute_sector_color(None, series, 29.1, 4) == (180, 180, 180, 180)
    # Exact best is green
    assert compute_sector_color(None, series, 27.8, 4) == (0, 255, 0, 255)


def test_sector_color_historical_equality_and_no_purple_when_missing():
    series = [30.2, 28.0, 28.1]
    # Equality with historical is purple
    assert compute_sector_color(28.0, series, 28.0, 3) == (128, 0, 128, 255)
    # Historical missing (None) should not produce purple
    assert compute_sector_color(None, series, 28.0, 3) == (0, 255, 0, 255)

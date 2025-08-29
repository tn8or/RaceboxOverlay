"""
Plain-Python tests for compute_lap_color.
Run with: python tests/test_lap_color.py
"""

import os
import sys

# Ensure we can import modules from repo root without PYTHONPATH
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from commons import compute_lap_color


def run():
    cases = [
        # No historical best: session best should be green, others white
        (None, [82.5, 79.2, 81.0], 2, 3, (0, 255, 0, 255)),
        (None, [82.5, 79.2, 81.0], 1, 3, (255, 255, 255, 200)),
        # With historical best: lap <= historical -> purple
        (78.0, [82.5, 79.2, 77.8], 3, 3, (128, 0, 128, 255)),
    # With historical best: fastest in session but not historical -> green
    # Make lap 2 the fastest in-session result
    (78.0, [80.0, 79.2, 79.4], 2, 3, (0, 255, 0, 255)),
        # Context limits session best window
        (None, [82.5, 79.2, 81.0], 3, 2, (255, 255, 255, 200)),
    ]

    for i, (historical, laps, lap, ctx, expected) in enumerate(cases, 1):
        color = compute_lap_color(historical, laps, lap, ctx)
        assert (
            color == expected
        ), f"Case {i} failed: got {color}, expected {expected}"
        print(f"Case {i} passed: {color} == {expected}")


if __name__ == "__main__":
    run()

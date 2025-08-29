"""
Speed graph selection edge-case tests.
Run with: pytest -q
"""

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from commons import compute_significant_laps_for_speed_graph


def test_selection_review_mode_only_completed():
    # Review mode: current_lap=0 means show only completed-based selections
    laps = [82.5, 79.2, 81.0]
    assert compute_significant_laps_for_speed_graph(None, laps, 0) == [2]


def test_selection_ties_and_exclusion():
    # Two laps tie for session best among completed, choose first min by scan order
    laps = [79.2, 79.2, 80.0]
    assert compute_significant_laps_for_speed_graph(None, laps, 4) == [1, 4]


def test_selection_with_historical_and_current_overlap():
    # When the session-best equals the purple lap, include it once along with current
    laps = [82.5, 77.8, 79.2]
    assert compute_significant_laps_for_speed_graph(78.0, laps, 3) == [2, 3]

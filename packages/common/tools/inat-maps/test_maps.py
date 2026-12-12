"""Tests for maps.py: run with `uv run --script maps.py --test` or `pytest test_maps.py`."""

import numpy as np
import pytest

import maps


def test_count_bins_run_from_one_to_the_cap():
    bounds = maps.count_bounds(1000)
    assert bounds[0] == 1
    assert bounds[-1] == 1001
    assert bounds == sorted(set(bounds))


def test_count_labels_are_ranges_with_no_overlap():
    labels = maps.count_labels([1, 2, 4, 1001])
    assert labels == ["1", "2-3", "4-1,000"]


def test_quantile_labels_are_distinct_ranges():
    values = np.concatenate([np.full(50, 0.3201), np.full(50, 0.3249), np.linspace(0.1, 0.4, 900)])
    bounds = maps.quantile_bounds(values, 10)
    labels = maps.range_labels(bounds)
    assert len(labels) == len(bounds) - 1
    assert len(set(labels)) == len(labels)


def test_a_ring_over_the_antimeridian_is_drawn_on_both_sides():
    ring = np.array([[179.5, 10.0], [-179.5, 10.0], [-179.5, 11.0], [179.5, 11.0]])
    sides = maps.sides(ring)
    assert len(sides) == 2
    assert all(np.ptp(s[:, 0]) < 2 for s in sides)


def test_a_ring_elsewhere_is_drawn_once():
    ring = np.array([[10.0, 10.0], [11.0, 10.0], [11.0, 11.0]])
    assert len(maps.sides(ring)) == 1


def test_unit_range_clips_each_column():
    values = np.column_stack([np.arange(100.0), np.zeros(100)])
    scaled = maps.unit_range(values)
    assert scaled.min() == 0
    assert scaled[:, 0].max() == 1
    assert (scaled[:, 1] == 0).all()


@pytest.mark.parametrize("name", ["map.png", "diversity.png", "look.png"])
def test_every_map_says_resolution_5_only(name):
    text = maps.LEGENDS[name]
    assert "resolution 5" in text
    assert "resolution 4" not in text
    assert "all " in text  # says it covers all photos, not a threshold subset

"""Run length encoded areas: (row, first column, number of pixels)."""
import numpy as np
import pytest

from core.roi import AreaAnalysis as area

SQUARE = [(2, 3, 4), (3, 3, 4), (4, 3, 4), (5, 3, 4)]
#: Open to the right, so its middle rows hold less than its bounding box
HORSESHOE = [(0, 0, 5), (1, 0, 1), (1, 4, 1), (2, 0, 1), (2, 4, 1)]


@pytest.mark.parametrize("runs, box, surface", [(SQUARE, (2, 3, 4, 4), 16),
                                                (HORSESHOE, (0, 0, 3, 5), 9)])
def test_box_and_surface(runs, box, surface):
    assert tuple(area.get_bounding_box(runs)) == box
    assert area.get_surface(runs) == surface
    binary = area.convert_area_to_binary_map(runs)
    assert binary.shape == box[2:] and binary.sum() == surface


def test_center_is_the_pixel_nearest_their_mean():
    pixels = np.array([(row, column + i) for row, column, n in HORSESHOE for i in range(n)])
    assert area.get_center(HORSESHOE) == tuple(pixels.mean(axis=0).round())


def test_intersection_matches_the_pixels_with_several_runs_in_a_row():
    other = [(1, 0, 5), (2, 3, 4)]
    maps = []
    for runs in (HORSESHOE, other, area.get_rle_area_intersection(HORSESHOE, other)):
        maps.append(np.zeros((4, 8)))
        for row, column, n in runs:
            maps[-1][row, column:column + n] = 1
    assert np.array_equal(maps[2], maps[0] * maps[1])


def test_intersection_with_nothing():
    assert area.get_rle_area_intersection([], SQUARE) == []
    assert area.get_rle_area_intersection(SQUARE, [(50, 0, 3)]) == []


def test_imprint_and_extraction_reverse_each_other():
    channel = np.arange(100).reshape(10, 10)
    target = np.zeros((10, 10))
    area.imprint_area_into_array(HORSESHOE, target, 7)
    assert (target == 7).sum() == area.get_surface(HORSESHOE)
    extracted = area.convert_area_to_array(HORSESHOE, channel)
    assert np.array_equal(extracted, np.where(target == 7, channel, 0)[0:3, 0:5])


def test_extremes_need_no_sentinel():
    values = np.array([-20_000_000, -30_000_000])
    assert (area.amax(values), area.amin(values)) == (-20_000_000, -30_000_000)
    with pytest.raises(ValueError):
        area.amax(np.array([], dtype=np.int64))

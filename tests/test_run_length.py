"""The one encoder of areas, and the three places that use it."""
import numpy as np
import pytest
from skimage.measure import label

from core.detector_modules.AreaAndROIExtractor import encode_areas, encode_blob
from core.roi.run_length import encode_label_map, encode_pixels


def pixel_by_pixel(mask):
    """The definition of the format, written as plainly as possible to compare against"""
    runs = []
    for y, row in enumerate(mask):
        for x, inside in enumerate(row):
            if inside and x and row[x - 1]:
                runs[-1] = (y, runs[-1][1], runs[-1][2] + 1)
            elif inside:
                runs.append((y, x, 1))
    return runs


#: Blobs and the hashes they had before there was one encoder (2026-12-24). They are the identity of
#: stored foci: a change here means that a new analysis no longer matches a stored one
BLOBS = [((10, 10, 2), 1429149594860256790), ((10.4, 11.7, 1.3), 705633094218920698),
         ((0, 0, 3), 752666035897276944), ((39, 59, 4.5), 430864362239394827),
         ((20, 30.5, 0.5), 1208301152964397760), ((12, 58.2, 6), 766565578399004692)]


@pytest.mark.parametrize("blob, expected", BLOBS)
def test_blobs_keep_their_identity(blob, expected):
    assert hash(encode_blob(blob, "Red", (40, 60))) == expected


@pytest.mark.parametrize("seed", range(20))
def test_maps_and_pixels_give_the_runs_of_the_definition(seed):
    rng = np.random.default_rng(seed)
    shape = rng.integers(1, 40, 2)
    # Touching labels on even seeds, separate areas on odd ones
    map_ = np.asarray(rng.integers(0, 4, shape) if seed % 2 == 0
                      else label(rng.random(shape) > 0.4))
    areas = encode_label_map(map_)
    assert list(areas) == [x for x in np.unique(map_) if x]
    for number, runs in areas.items():
        # repr, because the hash is taken from the text: np.int64(3) equals 3 and reads differently
        assert repr(runs) == repr(pixel_by_pixel(map_ == number))
        rows, columns = np.nonzero(np.equal(map_, number))
        shuffled = rng.permutation(rows.size)
        assert repr(encode_pixels(rows[shuffled], columns[shuffled])) == repr(runs)


def test_an_area_ending_at_the_border_does_not_continue_in_the_next_row():
    assert encode_label_map(np.array([[0, 5], [5, 0]])) == {5: [(0, 1, 1), (1, 0, 1)]}


def test_a_map_without_background():
    """Failed with a KeyError: the lowest label was taken for the background"""
    assert encode_areas(np.array([[1, 1], [2, 2]])) == {1: [(0, 0, 2)], 2: [(1, 0, 2)]}


def test_nothing_to_encode():
    assert encode_areas(np.zeros((3, 3), dtype=int)) == {}
    assert encode_pixels([], []) == []


def test_the_editor_encodes_what_is_free_and_claims_it():
    from gui.dialogs.GraphicsItems import EditorView

    map_ = np.zeros((5, 8), dtype=np.int64)
    map_[2, 3] = 99
    mask = np.zeros(map_.shape, dtype=bool)
    mask[1:4, 1:7] = True
    rows, columns = np.nonzero(mask)
    runs = EditorView.encode_new_roi(rows.tolist(), columns.tolist(), map_)
    mask[2, 3] = False
    assert repr(runs) == repr(pixel_by_pixel(mask))
    assert np.array_equal(map_ == -1, mask) and map_[2, 3] == 99

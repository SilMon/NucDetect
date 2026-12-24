"""Storing and reading nuclei and foci."""
import pytest

from core.database.connections import STATISTICS_COLUMNS

IMAGE, OTHER = "image", "other image"


def nucleus(number, image=IMAGE, **values):
    return {"hash": number, "image": image, "auto": True, "channel": "Blue", **values}


def focus(number, image=IMAGE, **values):
    return {"hash": number, "image": image, "auto": True, "channel": "Red", **values}


def test_a_focus_outside_every_nucleus_is_not_a_nucleus(database):
    inserter, requester = database
    inserter.save_nuclei([nucleus(1)])
    inserter.save_foci([focus(10, associated=1), focus(11)])
    assert requester.get_nuclei_hashes_for_image(IMAGE) == [1]
    assert requester.get_hashes_of_associated_foci(1, IMAGE) == [10]
    assert {(x.hash, x.is_nucleus, x.associated) for x in requester.get_associated_roi(IMAGE)} == {
        (1, True, None), (10, False, 1), (11, False, None)}


def test_a_value_the_table_has_no_column_for_is_refused(database):
    inserter, _ = database
    with pytest.raises(ValueError, match="associated"):
        inserter.save_nuclei([nucleus(1, associated=5)])
    with pytest.raises(ValueError, match="roundness"):
        inserter.save_foci([focus(1, roundness=1)])


def test_measurements_come_back_in_one_order_for_both(database):
    inserter, requester = database
    inserter.save_nuclei([nucleus(1, area=9, roundness=0.5, ellipse_major=3)])
    inserter.save_foci([focus(10, area=4, ellipse_major=2)])
    for number, area, roundness, major in ((1, 9, 0.5, 3), (10, 4, None, 2)):
        found = dict(zip(STATISTICS_COLUMNS, requester.get_statistics_for_roi(number, IMAGE)))
        assert (found["area"], found["roundness"], found["ellipse_major"]) == (area, roundness, major)


def test_a_roi_without_measurements_has_none(database):
    inserter, requester = database
    inserter.save_nuclei([nucleus(1)])
    assert requester.get_statistics_for_roi(1, IMAGE) is None
    assert requester.get_statistics_for_roi(2, IMAGE) is None


@pytest.mark.parametrize("clear", [
    lambda inserter: inserter.delete_existing_image_data(IMAGE),
    lambda inserter: inserter.delete_roi_from_database(10, IMAGE),
])
def test_an_area_shared_with_another_image_survives(database, clear):
    inserter, requester = database
    inserter.save_foci([focus(10), focus(10, OTHER)])
    inserter.save_roi_line_data([(10, 1, 2, 3)])
    clear(inserter)
    assert [x.image for x in requester.get_associated_roi(OTHER)] == [OTHER]
    assert requester.get_associated_roi(IMAGE) == []
    assert requester.get_points_for_roi(10) == [(10, 1, 2, 3)]
    inserter.delete_roi_from_database(10, OTHER)
    assert requester.get_points_for_roi(10) == []

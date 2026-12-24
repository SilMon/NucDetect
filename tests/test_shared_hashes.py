"""
Two images holding the same focus.

A hash covers the channel and the area, not the image, so an identical small focus in two images has
ONE hash and ONE set of points, with a row of its own in each image. Whatever is done to one image
must leave the other as it was.
"""
import re
from pathlib import Path

import pytest

from core.database import transfer
from core.database.connections import Connector, Inserter, Requester

ROOT = Path(__file__).resolve().parent.parent
A, B = "image a", "image b"
SHARED, ONLY_A = 50, 51


@pytest.fixture
def two_images(tmp_path):
    """Images A and B, each with its own nucleus, sharing one focus; as the path of the database"""
    path = str(tmp_path / "source.db")
    connector = Connector(path=path)
    connector.create_tables()
    inserter = Inserter(connector)
    for image, nucleus in ((A, 1), (B, 2)):
        inserter.add_new_image(image, 2026, 1, 1, 1, 1, 3, 9, 9)
        inserter.save_nuclei([{"hash": nucleus, "image": image, "channel": "Blue", "area": 9}])
        inserter.save_foci([{"hash": SHARED, "image": image, "channel": "Red", "area": 1,
                             "associated": nucleus}])
    inserter.save_foci([{"hash": ONLY_A, "image": A, "channel": "Red", "area": 1, "associated": 1}])
    inserter.save_roi_line_data([(number, 1, 1, 1) for number in (1, 2, SHARED, ONLY_A)])
    inserter.commit()
    connector.close_connection()
    return path


def with_inserter(path, action):
    connector = Connector(path=path)
    try:
        action(Inserter(connector))
        connector.commit_changes()
    finally:
        connector.close_connection()


def state(path, image):
    """What an image holds: every roi with its association, and the areas they have"""
    connector = Connector(path=path)
    try:
        requester = Requester(connector)
        return {x.hash: (x.associated, requester.get_points_for_roi(x.hash))
                for x in requester.get_associated_roi(image)}
    finally:
        connector.close_connection()


def migrate(path, image):
    target = str(Path(path).with_name("target.db"))
    if not Path(target).exists():
        connector = Connector(path=target)
        connector.create_tables()
        connector.close_connection()
    return transfer.transfer_images(path, target, [image], move=True)


#: Every way an image, or a focus of it, leaves a database
REMOVALS = {
    "re-analysis": lambda path, image: with_inserter(
        path, lambda inserter: inserter.delete_existing_image_data(image)),
    "editor": lambda path, image: with_inserter(
        path, lambda inserter: [inserter.delete_roi_from_database(number, image)
                                for number in (1, 2, SHARED, ONLY_A)]),
    "migrate": migrate,
}


@pytest.mark.parametrize("remove", REMOVALS.values(), ids=REMOVALS.keys())
def test_removing_one_image_leaves_the_other_whole(two_images, remove):
    before = state(two_images, B)
    assert all(points for _, points in before.values())
    remove(two_images, A)
    assert state(two_images, A) == {}
    assert state(two_images, B) == before
    # What only A held is gone, and nothing is left once B goes too
    connector = Connector(path=two_images)
    assert Requester(connector).get_points_for_roi(ONLY_A) == []
    connector.close_connection()
    remove(two_images, B)
    connector = Connector(path=two_images)
    left = connector.cursor.execute("SELECT * FROM points").fetchall()
    connector.close_connection()
    assert left == []


def test_images_migrated_together_take_their_shared_area_with_them(two_images, tmp_path):
    target = str(tmp_path / "both.db")
    connector = Connector(path=target)
    connector.create_tables()
    connector.close_connection()
    before = state(two_images, A), state(two_images, B)
    report = transfer.transfer_images(two_images, target, [A, B], move=True)
    assert (state(target, A), state(target, B)) == before
    assert report.removed["points"] == report.copied["points"] == 4


def test_associating_a_focus_leaves_the_other_image_alone(two_images):
    before = state(two_images, B)
    with_inserter(two_images, lambda x: x.associate_focus_with_nucleus(7, SHARED, A))
    assert state(two_images, A)[SHARED][0] == 7
    assert state(two_images, B) == before


def test_releasing_the_foci_of_a_nucleus_leaves_the_other_image_alone(two_images):
    # The nucleus is shared as well here: two copies of one image hold the same nuclei
    with_inserter(two_images, lambda x: x.associate_focus_with_nucleus(1, SHARED, B))
    before = state(two_images, B)
    with_inserter(two_images, lambda x: x.reset_nuclei_foci_associations((1,), A))
    assert {x[0] for x in state(two_images, A).values()} == {None}
    assert state(two_images, B) == before


def test_points_are_deleted_in_one_place_only():
    """The rule was written out at each place, and forgotten at one of them until 2026-12-24"""
    statement = re.compile(r'DELETE\s+FROM\s+(?:\S+\.)?"?points\b|\bdelete\(\s*"points"', re.I)
    found = {path.relative_to(ROOT).as_posix() for folder in ("core", "gui")
             for path in (ROOT / folder).rglob("*.py")
             if statement.search(path.read_text(encoding="utf-8"))}
    assert found == {"core/database/areas.py"}

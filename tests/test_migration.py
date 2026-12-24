"""Converting databases written before nuclei and foci had tables of their own."""
import hashlib
import os
import sqlite3
from contextlib import closing
from typing import cast

import pytest

from core.database import experiments, migration, schema_version, selection, transfer
from core.database.connections import Connector, Requester
from gui import Paths


def digest(path):
    with open(path, "rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def query(path, sql, *values):
    with closing(sqlite3.connect(path)) as con:
        return con.execute(sql, values).fetchall()


def change(path, sql):
    with closing(sqlite3.connect(path)) as con:
        con.execute(sql)
        con.commit()


def test_every_row_goes_to_the_table_it_belongs_in(old_database):
    migration.convert(old_database)
    assert query(old_database, "SELECT hash, image FROM nuclei ORDER BY 1, 2") == [
        (1, "no_main"), (1, "with_main"), (2, "with_main")]
    # 11 lies in no nucleus. Its association alone made it look like one
    assert query(old_database, "SELECT hash, image, associated FROM foci ORDER BY 1") == [
        (10, "with_main", 1), (11, "with_main", None), (12, "no_main", 1)]


def test_no_value_is_changed(old_database):
    columns = ["auto", "channel", "center_x", "center_y", "width", "height", "detection_method",
               "match", "area", "intensity_average", "intensity_std", "ellipse_center_x",
               "ellipse_major", "ellipse_angle"]
    names = ", ".join(columns)
    before = query(old_database, f"SELECT r.hash, r.image, {names} FROM roi r LEFT JOIN statistics "
                                 f"s ON s.hash = r.hash AND s.image = r.image ORDER BY 1, 2")
    shapes = "eccentricity, roundness, ellipse_area, orientation_vector_x, ellipticity"
    nuclei = query(old_database, f"SELECT {shapes} FROM statistics WHERE hash = 1")
    points = query(old_database, "SELECT * FROM points")
    migration.convert(old_database)
    assert query(old_database, f"SELECT hash, image, {names} FROM nuclei UNION ALL "
                               f"SELECT hash, image, {names} FROM foci ORDER BY 1, 2") == before
    assert query(old_database, f"SELECT {shapes} FROM nuclei WHERE hash = 1") == nuclei
    assert query(old_database, "SELECT co_localized FROM foci WHERE hash = 10") == [(77,)]
    assert query(old_database, "SELECT * FROM points") == points


def test_the_copy_is_the_old_database(old_database):
    before = query(old_database, "SELECT * FROM roi"), query(old_database, "SELECT * FROM statistics")
    done = migration.convert(old_database)
    assert (done.before, done.after) == (5, schema_version.SCHEMA_VERSION)
    assert done.backup is not None and not done.backup.endswith(".db")
    assert (query(done.backup, "SELECT * FROM roi"),
            query(done.backup, "SELECT * FROM statistics")) == before


def test_converting_twice_does_nothing_the_second_time(old_database):
    migration.convert(old_database)
    before = digest(old_database)
    assert migration.convert(old_database) == (old_database, 6, 6, [], None)
    assert digest(old_database) == before


@pytest.mark.parametrize("damage, reason", [
    ("INSERT INTO statistics (hash, image, area) VALUES (99, 'with_main', 5)", "belong to no"),
    ("UPDATE statistics SET roundness = 0.5 WHERE hash = 11", "only nuclei"),
    ("UPDATE roi SET co_localized = 10 WHERE hash = 2", "co-localization partner"),
])
def test_refuses_rather_than_lose_something(old_database, damage, reason):
    change(old_database, damage)
    before = digest(old_database)
    with pytest.raises(schema_version.Unconvertible, match=reason):
        migration.convert(old_database, backup=False)
    assert digest(old_database) == before


def test_not_enough_room_is_noticed_before_anything_is_written(old_database, monkeypatch):
    monkeypatch.setattr(migration.shutil, "disk_usage", lambda _: type("", (), {"free": 10}))
    before = digest(old_database), sorted(os.listdir(os.path.dirname(old_database)))
    with pytest.raises(OSError, match="free"):
        migration.convert(old_database)
    assert (digest(old_database), sorted(os.listdir(os.path.dirname(old_database)))) == before


def test_opening_an_old_database_is_refused_and_leaves_it_alone(old_database):
    before = digest(old_database)
    with pytest.raises(schema_version.OutdatedDatabase, match="converted first"):
        Connector(path=old_database)
    assert digest(old_database) == before


def test_transfers_refuse_an_old_database_on_either_side(old_database, tmp_path):
    new = str(tmp_path / "target.db")
    connector = Connector(path=new)
    connector.create_tables()
    connector.close_connection()
    for source, target in ((old_database, new), (new, old_database)):
        with pytest.raises(schema_version.OutdatedDatabase):
            transfer.transfer_images(source, target, ["with_main"])


def test_the_result_table_lists_nuclei_only(old_database):
    migration.convert(old_database)
    connector = Connector(path=old_database)
    try:
        rows = Requester(connector).get_table_data_for_image("with_main", "image")
    finally:
        connector.close_connection()
    assert {row[2] for row in rows} == {"1", "2"}


def test_an_old_experiment_database_is_left_out_until_converted(old_database):
    Paths.ensure_directories()
    path = os.path.join(Paths.data_dir, "Old experiment.db")
    with closing(sqlite3.connect(old_database)) as con:
        con.execute("INSERT INTO experiments VALUES ('Old experiment', '', '')")
        con.commit()
    os.replace(old_database, path)
    try:
        assert experiments.experiment_databases() == []
        assert experiments.experiment_databases(outdated=True) == [os.path.abspath(path)]
        migration.convert(path, backup=False)
        assert experiments.experiment_databases() == [os.path.abspath(path)]
    finally:
        os.remove(path)


class TestCommandLine:

    def test_check_changes_nothing(self, old_database, capsys):
        before = digest(old_database)
        assert migration.main(["--check", old_database]) == 0
        assert "separate tables" in capsys.readouterr().out
        assert digest(old_database) == before

    def test_converts(self, old_database, capsys):
        assert migration.main([old_database]) == 0
        assert "from version 5 to 6" in capsys.readouterr().out
        assert migration.inspect(old_database).version == 6

    def test_reports_what_it_cannot_convert(self, tmp_path, capsys):
        text = tmp_path / "text.db"
        text.write_text("not a database, but long enough to be looked at as one")
        assert migration.main([str(text), str(tmp_path / "missing.db")]) == 1
        output = capsys.readouterr().out
        assert "does not exist" in output and "cannot be converted" in output
        assert not (tmp_path / "missing.db").exists()


class TestAtStartUp:
    """The question asked before the program opens its databases"""

    @pytest.fixture
    def window(self, old_database, monkeypatch):
        import tensorflow  # noqa: F401 -- has to be loaded before PyQt5
        from PyQt5.QtWidgets import QApplication
        from gui import NucDetectAppQT as app

        class Window:
            """Stands in for the main window, and answers the question"""
            application = QApplication.instance() or QApplication([])

            def __init__(self):
                self.answer = True
                self.asked = []

            def confirm_conversion(self, outdated):
                self.asked.append(outdated)
                return self.answer

            def offer(self):
                app.NucDetect.offer_conversion(cast(app.NucDetect, self))

        monkeypatch.setattr(selection, "get_active", lambda: old_database)
        return Window()

    def test_converts_after_yes(self, window, old_database):
        window.offer()
        assert [x.path for x in window.asked[0]] == [os.path.abspath(old_database)]
        assert migration.inspect(old_database).version == 6

    def test_leaves_the_file_alone_after_no(self, window, old_database):
        window.answer = False
        before = digest(old_database)
        window.offer()
        assert window.asked and digest(old_database) == before

    def test_does_not_ask_when_everything_is_current(self, window, old_database):
        migration.convert(old_database, backup=False)
        window.offer()
        assert window.asked == []

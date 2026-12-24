"""
Shared fixtures.

The program keeps its databases, settings and images in the user's home folder, and gui.Paths fixes
those locations when it is imported. The home folder is therefore replaced HERE, before any test
module is imported, so that no test can reach a real database.
"""
import atexit
import os
import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

HOME = tempfile.mkdtemp(prefix="nucdetect_tests_")
atexit.register(shutil.rmtree, HOME, ignore_errors=True)
os.environ["HOME"] = os.environ["USERPROFILE"] = HOME
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402

from core.database.connections import Connector, Inserter, Requester  # noqa: E402
from gui import Paths  # noqa: E402

assert os.path.abspath(Paths.database).startswith(os.path.abspath(HOME)), Paths.database

#: The last schema with nuclei and foci in one table, frozen
SCHEMA_V5 = Path(__file__).parent / "data" / "schema_v5.sql"


@pytest.fixture
def database(tmp_path):
    """A new, empty database, as (Inserter, Requester) on one connection"""
    connector = Connector(path=str(tmp_path / "new.db"))
    connector.create_tables()
    yield Inserter(connector), Requester(connector)
    connector.close_connection()


@pytest.fixture
def old_database(tmp_path):
    """
    A version-5 database holding every kind of row that matters to the split, as its path

    Image "with_main": nucleus 1; focus 10 in it; focus 11 OUTSIDE every nucleus, which version 5
    cannot tell from a nucleus; nucleus 2 without measurements. Image "no_main" names no main
    channel: nucleus 1 again, the same area as in the first image, and focus 12 in it.
    """
    path = tmp_path / "old.db"
    with closing(sqlite3.connect(path)) as con:
        con.executescript(SCHEMA_V5.read_text(encoding="utf-8"))
        for image in ("with_main", "no_main"):
            con.execute("INSERT INTO images VALUES (?,2026,1,2,3,4,3,512,512,6.4,6.4,'µm',1,-1,"
                        "NULL,0)", (image,))
            for index, name in enumerate(("Red", "Green", "Blue")):
                con.execute("INSERT INTO channels VALUES (?,?,?,1,?)",
                            (image, index, name, int(name == "Blue" and image == "with_main")))
        roi = [(1, "with_main", "Blue", None, 0.25, 0), (2, "with_main", "Blue", None, None, None),
               (10, "with_main", "Red", 1, 0.5, 77), (11, "with_main", "Red", None, -1, 0),
               (1, "no_main", "Blue", None, 0.75, 0), (12, "no_main", "Green", 1, 0, 0)]
        for number, image, channel, associated, match, partner in roi:
            con.execute("INSERT INTO roi VALUES (?,?,1,?,433,435.94,7,8,?,'Combined',?,?)",
                        (number, image, channel, associated, match, partner))
            if number == 2:
                continue
            shape = (0.9, 0.8) if number == 1 else (None, None)
            rest = (1400.5, 1.0, 0.0, 0.95) if number == 1 else (None,) * 4
            con.execute(f"INSERT INTO statistics VALUES ({','.join('?' * 19)})",
                        (number, image, 40 + number, 12.5, 11, 250, 3, 0.4, *shape,
                         433.0, 435.9, 22.5, 20.0, 0.5, *rest))
        for number in (1, 2, 10, 11, 12):
            con.executemany("INSERT INTO points VALUES (?,?,?,?)",
                            [(number, row, 5, 4) for row in range(3)])
        con.commit()
    return str(path)

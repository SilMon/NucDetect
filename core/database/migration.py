"""
Converting database files to the schema this build writes.

RW, 2026-12-24: *"implement a migration tool for older db versions"*. ``schema_version`` knows WHAT
changes between versions; this module applies it to a file, and it is the one road for that: the
Settings dialog, the question asked at start-up and the command line all call ``convert``.

**Nothing here runs unasked.** ``inspect`` only reads, and ``convert`` is called after the user agreed
to it -- RW, 2026-09-22: *"Do not migrate the existing databases."*

**A copy is kept.** The conversion is one transaction and leaves the file as it was if it fails, but a
successful one cannot be undone, and an older build cannot open the result. The copy lies beside the
database and does not end in ``.db``, so the program does not offer it as a database.

From the command line, in the folder holding ``core`` and ``gui``::

    python -m core.database.migration DATABASE [DATABASE ...]            convert, keeping a copy
    python -m core.database.migration --check DATABASE [DATABASE ...]    only say what would happen
"""
import argparse
import os
import shutil
import sqlite3
import sys
import time
from contextlib import closing
from typing import Iterable, List, NamedTuple, Optional, Sequence

from core.database import schema_version

#: Free space a conversion needs, as a multiple of the file: SQLite keeps the replaced pages in a
#: journal, and the file holds the old and the new tables side by side until the old ones are dropped
WORKING_SPACE = 2
#: The memory a conversion may use for its page cache
CACHE_KILOBYTES = 400_000


class Inspection(NamedTuple):
    """What a file is, and what converting it would do."""
    path: str
    #: The schema version found, or None when the file is not a readable NucDetect database
    version: Optional[int]
    #: The versions a conversion passes through, oldest first. Empty when there is nothing to do
    steps: List[schema_version.SchemaVersion]
    #: Why the file cannot be converted, or None
    problem: Optional[str]


class Conversion(NamedTuple):
    """What a conversion did."""
    path: str
    before: int
    after: int
    #: The statements executed. Empty when the file was current already
    statements: List[str]
    #: The copy of the file as it was, or None when none was asked for or needed
    backup: Optional[str]


def _read_only(path: str) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path.replace(os.sep, '/')}?mode=ro", uri=True)


def inspect(path: str) -> Inspection:
    """
    Say which version a file is at and what converting it would do, through a read-only connection

    :param path: The file
    :return: The findings. A file that cannot be converted is reported, not raised
    """
    if not os.path.isfile(path):
        return Inspection(path, None, [], "the file does not exist")
    version = None
    try:
        with closing(_read_only(path)) as connection:
            version = schema_version.detect(connection)
            return Inspection(path, version, schema_version.pending(connection), None)
    except (schema_version.Unconvertible, sqlite3.Error) as exc:
        return Inspection(path, version, [], str(exc))


def needs_conversion(paths: Iterable[str]) -> List[Inspection]:
    """
    Pick the files this build cannot work with until they are converted

    Not every older version is one: the files that count are those keeping their results in the
    tables used before version 6.

    :param paths: The files to look at. Missing and unreadable ones are left out
    :return: The inspections of those needing conversion, in the given order
    """
    found = []
    for path in dict.fromkeys(os.path.abspath(p) for p in paths):
        if not os.path.isfile(path):
            continue
        try:
            with closing(_read_only(path)) as connection:
                schema_version.refuse_outdated(connection, path)
        except schema_version.OutdatedDatabase:
            found.append(inspect(path))
        except sqlite3.Error:
            continue
    return found


def back_up(path: str, version: int) -> str:
    """
    Copy a database beside itself

    Through SQLite's own backup rather than a file copy: a database left by a crash has its last
    changes in a journal next to it, which a file copy would leave out.

    :param path: The database
    :param version: Its schema version, which goes into the name
    :return: The path of the copy
    """
    target = f"{path}.v{version}-{time.strftime('%Y%m%d-%H%M%S')}.bak"
    if os.path.exists(target):
        raise FileExistsError(f"{target} already exists")
    with closing(_read_only(path)) as source, closing(sqlite3.connect(target)) as copy:
        source.backup(copy)
    return target


def convert(path: str, backup: bool = True) -> Conversion:
    """
    Convert a database file to the current schema version

    :param path: The file
    :param backup: Whether to keep a copy of the file as it was
    :return: What was done
    :raises schema_version.Unconvertible: if the file cannot be converted; it is unchanged
    :raises sqlite3.Error: if the conversion fails; the file is unchanged
    :raises OSError: if the disk has no room for the conversion or the copy
    """
    found = inspect(path)
    if found.problem or found.version is None:
        raise schema_version.Unconvertible(found.problem or "not a NucDetect database")
    if not found.steps:
        return Conversion(path, found.version, found.version, [], None)
    needed = os.path.getsize(path) * (WORKING_SPACE + (1 if backup else 0))
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(path))).free
    if free < needed:
        raise OSError(f"converting {os.path.basename(path)} needs {needed / 1e9:.1f} GB of free "
                      f"space and {free / 1e9:.1f} GB are left")
    copy = back_up(path, found.version) if backup else None
    with closing(sqlite3.connect(path)) as connection:
        # SQLite's default cache of 2 MB is far smaller than the tables being filled. Measured on
        # 233 602 roi: 10.3 s with it, 4.6 s with this. Memory is taken only as it is needed
        connection.execute(f"PRAGMA cache_size = -{CACHE_KILOBYTES}")
        statements = schema_version.upgrade(connection)
    return Conversion(path, found.version, schema_version.SCHEMA_VERSION, statements, copy)


def main(arguments: Optional[Sequence[str]] = None) -> int:
    """
    The command line

    :param arguments: The arguments, those of the process when not given
    :return: 0 if every file is, or with --check can be brought, at the current version, else 1
    """
    parser = argparse.ArgumentParser(
        prog="python -m core.database.migration",
        description=f"Convert NucDetect databases to schema version "
                    f"{schema_version.SCHEMA_VERSION}.")
    parser.add_argument("databases", nargs="+", help="the files to convert")
    parser.add_argument("--check", action="store_true",
                        help="only report what would be done; no file is changed")
    parser.add_argument("--no-backup", action="store_true",
                        help="do not keep a copy of the file as it was")
    options = parser.parse_args(arguments)
    failed = False
    for path in options.databases:
        found = inspect(path)
        if found.problem:
            print(f"{path}: cannot be converted: {found.problem}")
            failed = True
            continue
        if not found.steps:
            print(f"{path}: already at version {found.version}")
            continue
        if options.check:
            print(f"{path}: version {found.version}, would be converted:")
            for step in found.steps:
                print(f"    to version {step.number}: {step.description}")
            continue
        started = time.perf_counter()
        try:
            done = convert(path, backup=not options.no_backup)
        except (schema_version.Unconvertible, sqlite3.Error, OSError) as exc:
            print(f"{path}: not converted, the file is unchanged: {exc}")
            failed = True
            continue
        print(f"{path}: converted from version {done.before} to {done.after} in "
              f"{time.perf_counter() - started:.1f} s"
              + (f", copy kept as {done.backup}" if done.backup else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

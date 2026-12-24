"""
Deleting the stored areas of nuclei and foci: the one place that does it.

`points` holds each area once PER HASH, and a hash covers the channel and the area, not the image. Two
images with an identical small focus therefore share one set of points -- 4506 hashes in the testing
database are shared that way. So an area may go only when no image that stays still holds its hash.

That rule used to be written out wherever areas are deleted, and each place was found and fixed on its
own: re-analysis and the editor on 2026-09-05, migrating an image on 2026-12-24. All of them call this
now; whatever deletes areas next has to as well.
"""
import sqlite3
from typing import Optional, Sequence


def delete_areas(cursor: sqlite3.Cursor, images: Sequence[str], roi: Optional[int] = None) -> int:
    """
    Delete the areas only the given images hold

    **Before their nuclei and foci are deleted**, which are what says which areas are theirs. Runs in
    the caller's transaction, on the main database of the connection.

    :param cursor: The cursor to use
    :param images: The images that are leaving, or that `roi` is removed from
    :param roi: Delete the area of this one nucleus or focus only; all of the images' when not given
    :return: The number of rows deleted
    """
    if not images:
        return 0
    leaving = ", ".join("?" * len(images))
    values = list(images) * 2
    only = ""
    if roi is not None:
        only = "AND hash = ? "
        values = [*images, roi] * 2
    cursor.execute(
        f"DELETE FROM main.points WHERE hash IN ("
        f"SELECT hash FROM main.nuclei WHERE image IN ({leaving}) {only}"
        f"UNION SELECT hash FROM main.foci WHERE image IN ({leaving}) {only}) "
        f"AND NOT EXISTS (SELECT 1 FROM main.nuclei AS n "
        f"WHERE n.hash = points.hash AND n.image NOT IN ({leaving})) "
        f"AND NOT EXISTS (SELECT 1 FROM main.foci AS f "
        f"WHERE f.hash = points.hash AND f.image NOT IN ({leaving}))",
        (*values, *images, *images))
    return max(cursor.rowcount, 0)

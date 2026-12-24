"""
Encoding pixels as runs -- the one place an area is written down

An area is a list of ``(row, first column, number of pixels)``, one entry per unbroken stretch of
pixels in a row, in scanline order: by row, then by column. A row with a gap has several entries.

**The list is what a ROI is identified by** (``ROI.__hash__``), so the same pixels always have to give
the same list, whoever encodes them. That is why there is one implementation: the detector's label
maps, the blobs of the focus detection and the areas drawn in the editor all come through here.
"""
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

Run = Tuple[int, int, int]


def encode_pixels(rows: Union[Sequence[int], np.ndarray],
                  columns: Union[Sequence[int], np.ndarray]) -> List[Run]:
    """
    Function to encode the area made up of the given pixels

    :param rows: The row of each pixel. Any order, but every pixel only once
    :param columns: The column of each pixel
    :return: The runs, empty if there are no pixels
    """
    rows = np.asarray(rows, dtype=np.int64)
    columns = np.asarray(columns, dtype=np.int64)
    if rows.size == 0:
        return []
    order = np.lexsort((columns, rows))
    rows, columns = rows[order], columns[order]
    # A run begins where the row changes or the column does not follow the previous one
    begins = np.ones(rows.size, dtype=bool)
    begins[1:] = (rows[1:] != rows[:-1]) | (columns[1:] != columns[:-1] + 1)
    first = np.flatnonzero(begins)
    lengths = np.diff(np.append(first, rows.size))
    # tolist() gives plain ints. The hash is taken from the text of the list, and a numpy integer
    # is written differently
    return list(zip(rows[first].tolist(), columns[first].tolist(), lengths.tolist()))


def encode_label_map(label_map: np.ndarray) -> Dict[int, List[Run]]:
    """
    Function to encode every labelled area of a map

    :param label_map: Two-dimensional map holding the label of each pixel, 0 for the background
    :return: The runs of each label, ordered by label
    """
    height, width = label_map.shape
    # A run begins at the start of a row or where the label differs from the pixel to the left
    begins = np.ones(label_map.shape, dtype=bool)
    begins[:, 1:] = label_map[:, 1:] != label_map[:, :-1]
    rows, columns = np.nonzero(begins)
    labels = label_map[rows, columns]
    lengths = np.diff(np.append(rows * width + columns, height * width))
    inside = labels != 0
    labels = labels[inside]
    areas: Dict[int, List[Run]] = {label: [] for label in np.unique(labels)}
    for label, row, column, length in zip(labels, rows[inside].tolist(), columns[inside].tolist(),
                                          lengths[inside].tolist()):
        areas[label].append((row, column, length))
    return areas

BEGIN TRANSACTION;
CREATE TABLE IF NOT EXISTS "encountered_names"
(
    "md5"       TEXT,
    "file_name" TEXT,
    PRIMARY KEY ("md5")
) WITHOUT ROWID;
/*
channels.name, groups.image and groups.experiment are TEXT since schema version 5, 2026-09-24. They
were declared INTEGER while holding names and md5s, and SQLite's type affinity converts any stored
value that LOOKS numeric: an experiment named "2024" came back as the number 2024, a channel named
"1e3" as the number 1000, and an md5 made only of digits as a float that cannot be turned back into it.
*/
CREATE TABLE IF NOT EXISTS "channels"
(
    "md5"    TEXT,
    "index_" INTEGER,
    "name"   TEXT,
    "active" INTEGER,
    "main"   INTEGER,
    PRIMARY KEY ("md5", "index_")
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS "experiments"
(
    "name"    TEXT,
    "details" TEXT,
    "notes"   TEXT,
    PRIMARY KEY ("name")
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS "groups"
(
    "image"      TEXT,
    "experiment" TEXT,
    "name"       TEXT,
    PRIMARY KEY ("image", "experiment")
) WITHOUT ROWID;
/*
x_res / y_res are REAL and unit TEXT since schema version 4, 2026-09-24. They were declared INTEGER
while holding a float and a name; SQLite's type affinity kept the values intact, so nothing failed,
but the schema misdescribed them. They hold the conversion factor an analysis used, in pixels per
micrometre, with unit naming it -- see Requester.get_image_scale.
*/
CREATE TABLE IF NOT EXISTS "images"
(
    "md5"        TEXT,
    "year"       INTEGER,
    "month"      INTEGER,
    "day"        INTEGER,
    "hour"       INTEGER,
    "minute"     INTEGER,
    "channels"   INTEGER NOT NULL,
    "width"      INTEGER NOT NULL,
    "height"     INTEGER NOT NULL,
    "x_res"      REAL,
    "y_res"      REAL,
    "unit"       TEXT,
    "analysed"   INTEGER NOT NULL,
    "settings"   TEXT,
    "experiment" TEXT,
    "modified"   INTEGER NOT NULL,
    PRIMARY KEY ("md5")
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS "points"
(
    "hash"    INTEGER,
    "row"     INTEGER,
    "column_" INTEGER,
    "width"   INTEGER,
    PRIMARY KEY ("hash", "row", "column_")
) WITHOUT ROWID;
/*
nuclei and foci -- schema version 6, 2026-12-24. RW: "implement two separate tables for nuclei and
foci." Until version 5 both lived in one table, roi, with their measurements in a second one,
statistics, and a nucleus was recognised by roi.associated being NULL. A focus outside every nucleus
is stored with NULL there as well, so it was counted as a nucleus. Now the TABLE says what a row is,
and foci.associated NULL means only "belongs to no nucleus".

The measurements are part of the row they describe. area is NULL when a row was stored without any.

foci has no eccentricity, roundness, ellipse_area, orientation or ellipticity: they are computed for
nuclei only and were NULL for every focus ever stored. image is TEXT, as the md5 it holds is.

nuclei.match, foci.match and foci.co_localized are the values of analyses made before
co-localization was stored per channel pair. This build writes NULL to all three.
*/
CREATE TABLE IF NOT EXISTS "nuclei"
(
    "hash"                 INTEGER,
    "image"                TEXT,
    "auto"                 INTEGER,
    "channel"              TEXT,
    "center_x"             INTEGER,
    "center_y"             INTEGER,
    "width"                INTEGER,
    "height"               INTEGER,
    "detection_method"     TEXT,
    "match"                INTEGER,
    "area"                 INTEGER,
    "intensity_average"    INTEGER,
    "intensity_median"     INTEGER,
    "intensity_maximum"    INTEGER,
    "intensity_minimum"    INTEGER,
    "intensity_std"        INTEGER,
    "eccentricity"         INTEGER,
    "roundness"            INTEGER,
    "ellipse_center_x"     INTEGER,
    "ellipse_center_y"     INTEGER,
    "ellipse_major"        INTEGER,
    "ellipse_minor"        INTEGER,
    "ellipse_angle"        INTEGER,
    "ellipse_area"         INTEGER,
    "orientation_vector_x" INTEGER,
    "orientation_vector_y" INTEGER,
    "ellipticity"          INTEGER,
    PRIMARY KEY ("hash", "image")
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS "foci"
(
    "hash"              INTEGER,
    "image"             TEXT,
    "auto"              INTEGER,
    "channel"           TEXT,
    "center_x"          INTEGER,
    "center_y"          INTEGER,
    "width"             INTEGER,
    "height"            INTEGER,
    "associated"        INTEGER,
    "detection_method"  TEXT,
    "match"             INTEGER,
    "co_localized"      INTEGER,
    "area"              INTEGER,
    "intensity_average" INTEGER,
    "intensity_median"  INTEGER,
    "intensity_maximum" INTEGER,
    "intensity_minimum" INTEGER,
    "intensity_std"     INTEGER,
    "ellipse_center_x"  INTEGER,
    "ellipse_center_y"  INTEGER,
    "ellipse_major"     INTEGER,
    "ellipse_minor"     INTEGER,
    "ellipse_angle"     INTEGER,
    PRIMARY KEY ("hash", "image")
) WITHOUT ROWID;
/*
Co-localization, per CHANNEL PAIR -- schema version 3, 2026-09-24. RW: "The co-localization should
be stored for each defined channel pair. This requires to move it out of the main table."

nuclei.match and foci.co_localized above are the version-2 form: ONE percentage per nucleus and ONE
partner per focus, which cannot express more than one pair. They are read only for an image analysed
before these tables existed.

colocalization_pairs records what an analysis was CONFIGURED to compare, including a pair that
found no foci at all -- that pair's answer is "nothing to compare", which an absent row cannot
distinguish from "never computed". max_distance is in PIXELS as applied to this image, so a
recomputation after an edit reproduces the analysis exactly.

colocalization holds one row per focus per pair it takes part in; partner is NULL for a focus with
none. The per-nucleus percentage is derived from these rows, never stored, so it cannot disagree
with them.
*/
CREATE TABLE IF NOT EXISTS "colocalization_pairs"
(
    "image"        TEXT,
    "channel_a"    TEXT,
    "channel_b"    TEXT,
    "max_distance" REAL,
    PRIMARY KEY ("image", "channel_a", "channel_b")
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS "colocalization"
(
    "image"     TEXT,
    "focus"     INTEGER,
    "channel_a" TEXT,
    "channel_b" TEXT,
    "partner"   INTEGER,
    PRIMARY KEY ("image", "focus", "channel_a", "channel_b")
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS "settings"
(
    "key_"  TEXT,
    "value" TEXT,
    "type_" TEXT,
    PRIMARY KEY ("key_")
) WITHOUT ROWID;
-- Create search-relevant indices to speed up the search
-- hash needs none in nuclei, foci and points: it leads their primary keys
CREATE INDEX IF NOT EXISTS foci_associated_idx ON foci(associated);
CREATE INDEX IF NOT EXISTS foci_image_idx ON foci(image);
CREATE INDEX IF NOT EXISTS images_md5_idx ON images(md5);
CREATE INDEX IF NOT EXISTS nuclei_image_idx ON nuclei(image);
CREATE INDEX IF NOT EXISTS points_hash_idx ON points(hash);
COMMIT;

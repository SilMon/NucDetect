/*Delete the needed view if it already exists*/
DROP VIEW IF EXISTS roi_hashes;
/*
Hashes of this image's nuclei and foci that NO OTHER image also holds.

A hash is md5(channel name + area) and carries no image, so two images containing an identical small
focus in the same channel get the SAME hash. nuclei and foci key on (hash, image) and can hold both;
points keys on (hash, row, column_) and has NO image column, so the two share ONE set of points.
Deleting points by hash alone removed the area of another image's focus.
*/
CREATE VIEW roi_hashes AS
    SELECT hash FROM nuclei WHERE image=<img_hash>
    UNION SELECT hash FROM foci WHERE image=<img_hash>
    EXCEPT SELECT hash FROM nuclei WHERE image<><img_hash>
    EXCEPT SELECT hash FROM foci WHERE image<><img_hash>;
/*Delete all saved rle lines, except those another image's roi also depends on*/
DELETE FROM points WHERE hash in roi_hashes;
/*Delete all saved ROI. By image, so the row of another image with the same hash survives*/
DELETE FROM foci WHERE image=<img_hash>;
DELETE FROM nuclei WHERE image=<img_hash>;
/*Delete the needed view if it already exists*/
DROP VIEW IF EXISTS roi_hashes;

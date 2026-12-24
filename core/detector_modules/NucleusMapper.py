import warnings

import numpy as np
from scipy import ndimage as ndi
from skimage import img_as_ubyte
from skimage.filters import threshold_local
from skimage.morphology import opening
from skimage.segmentation import watershed

from core.DataProcessing import create_circular_mask
from core.detector_modules.AreaMapper import AreaMapper
from core.progress import ITERMAX_BOUNDS, NUCLEUS_BOUNDS, NO_PROGRESS
from core.settings_types import AnalysisSettings


class NucleusMapper(AreaMapper):
    """
    Class to detect foci on image channels
    """
    STANDARD_SETTINGS: AnalysisSettings = {
        "iterations": 5,
        "mask_size": 7,
        "percent_hmax": 0.05,
        "local_threshold_multiplier": 8,
        "maximum_size_multiplier": 2,
        "size_factor": 1.0,
        "logging": False
    }

    def get_nucleus_maps(self) -> np.ndarray:
        """
        Method to create the nucleus map for the given channel

        Validates, then delegates to map_nuclei. Detector called map_nuclei directly until
        2026-09-20, which skipped both checks below.

        :return: The created nucleus map
        """
        # Check if channels were set
        if not self.channels:
            raise ValueError("No channel was set to map the nuclei on!")
        if len(self.channels) > 1:
            raise ValueError("Multiple channels given as nucleus channel!")
        # Check if settings contain anything
        if not self.settings:
            # Through set_settings, not by assigning self.settings: the assignment alone leaves
            # self.log on whatever it was, which is the binding defect QualityTester carried
            self.set_settings(self.STANDARD_SETTINGS)
            warnings.warn("No settings found, standard settings used for nucleus mapping")
        return self.map_nuclei()

    def map_nuclei(self) -> np.ndarray:
        """
        Function to map the nuclei on the given main channel

        Reports the first five sub-stages of NUCLEUS_BOUNDS; the sixth ("extract") belongs to
        Detector.nucleus_extraction. Nucleus extraction is the largest single block of a warm
        analysis -- 61 % of an image-processing run -- so without these emits the bar stands still
        for around seven seconds.

        :return: The map of detected nuclei
        """
        # Indexed rather than .get, unlike FocusMapper's preamble, and deliberately: threshold_map
        # and get_iterative_max_map below read these same three keys with [], so a dict missing one
        # fails this run either way and reporting it here adds no failure mode. Anything NOT already
        # required by this method must use .get -- see the note in FocusMapper.map_foci for what
        # reporting an optional key cost
        self.log("Nucleus Detection:")
        self.log(f"Threshold at {self.settings['percent_hmax']:.2%} of maximum intensity, "
                 f"mask size {self.settings['mask_size']}, "
                 f"{self.settings['iterations']} iterations")
        # Threshold channel
        self.progress.span("threshold", NUCLEUS_BOUNDS)(0.0, "Thresholding main channel")
        thresh = self.threshold_map()
        # The share of the channel that survived thresholding. This is the diagnostic that explains
        # the two failure modes a user actually meets: 0 % means the dynamic-range guard in
        # threshold_map returned an empty map and NOTHING will be found however the rest is tuned,
        # while a very high share means the threshold caught the background and the watershed is
        # about to be handed one connected blob
        self.log(f"Foreground after thresholding: {np.count_nonzero(thresh) / thresh.size:.2%} "
                 f"of the channel")
        # Calculate normalized euclidean distance map
        self.progress.span("edm", NUCLEUS_BOUNDS)(0.0, "Calculating distance map")
        edm = self.calculate_edm_and_normalize(thresh)
        # Create iterative maximum map
        it_max = self.get_iterative_max_map(edm, thresh)
        # TODO it_max anstelle von edm übergeben
        # Get the center mask based on it_max
        cmask = self.create_center_mask(it_max, edm,
                                        self.progress.span("centers", NUCLEUS_BOUNDS))
        # Seed count before segmentation, against nucleus count after it. The pair is what tells a
        # split from a merge: watershed cannot produce more regions than it was given seeds, so a
        # final count below this one is regions that were dropped rather than nuclei that were
        # missed by the detection
        # cmask.max(), not ndi.label(cmask): create_center_mask already writes an incrementing
        # label per centre, so the highest label IS the seed count and relabelling a full-size
        # array to rediscover it would be pure work
        self.log(f"Seeds found for segmentation: {int(cmask.max()) if cmask.size else 0}")
        # Perform watershed segmentation and return
        self.progress.span("watershed", NUCLEUS_BOUNDS)(0.0, "Segmenting nuclei")
        nuclei = self.perform_watershed_segmentation(edm, cmask, thresh, True)
        # Distinct non-zero labels, NOT nuclei.max(). Watershed carries its labels over from the
        # seeds, so a seed whose region ends up empty leaves a gap in the numbering while the
        # highest label is unchanged -- max() would report the seed count back and the comparison
        # with the line above could never show anything
        self.log(f"Nuclei segmented: {np.unique(nuclei[nuclei > 0]).size}")
        return nuclei

    def threshold_map(self) -> np.ndarray:
        """
        Method to threshold the given main channel

        :return: The created binary map
        """
        # Get needed variables
        percent_hmax = self.settings["percent_hmax"]
        # Calculate the threshold to use
        threshold = np.amin(self.channels[0]) + round(percent_hmax * np.amax(self.channels[0]))
        # Check for sufficient dynamic range
        # TODO begründete Lösung finden
        if np.amax(self.channels[0]) - np.amin(self.channels[0]) < 30:
            return np.zeros(shape=self.channels[0].shape, dtype=bool)
        return ndi.binary_fill_holes(self.channels[0] > threshold)

    @staticmethod
    def calculate_edm_and_normalize(bin_map: np.ndarray) -> np.ndarray:
        """
        Method to calculate the Euclidean distance map (EDM) of the given binary map and normalize it

        :param bin_map: The binary map to calculate the EDM from
        :return: The EDM
        """
        edm = ndi.distance_transform_edt(bin_map)
        # Normalize edm
        xmax, xmin = edm.max(), edm.min()
        span = xmax - xmin
        # A constant distance map has no range to stretch, and the caller reaches this on purpose:
        # threshold_map deliberately returns an all-zero binary map for a channel whose dynamic
        # range is under 30, which makes the whole EDM zero and the division 0/0. Unguarded it
        # produced an array of NaN and then cast it to uint8 -- which is UNDEFINED in C. It
        # happens to yield the all-zero map that is in fact correct here, but only by accident of
        # this platform; nothing promises the NaN will not land on 255 and hand the watershed a
        # uniformly white distance map. Say the intended answer instead of relying on the cast.
        # Note a single-pixel nucleus is NOT degenerate: it gives xmin 0, xmax 1 and normalises
        if not span:
            return np.zeros(edm.shape, np.uint8)
        return img_as_ubyte((edm - xmin) / span)

    def get_iterative_max_map(self, edm: np.ndarray, binary_map: np.ndarray) -> np.ndarray:
        """
        Calculates the iterative maximum map of the given image

        This method is the single most expensive thing the application does: measured at 76 % of
        nucleus extraction and 46 % of a whole warm image-processing analysis, of which the
        `maximum` calls below are the great majority. Each costs about the same, so the loop is the
        one place in the analysis that can report smooth, evenly spaced progress -- which is why it
        emits per iteration rather than only at its boundaries.

        :param edm: The euclidean distance map to calculate the iterative maximum map for
        :param binary_map: The original binary map
        :return: The max map
        """
        progress = self.progress.span("itermax", NUCLEUS_BOUNDS)
        mask_size = self.settings["mask_size"]
        size_factor = self.settings["size_factor"]
        iterations = self.settings["iterations"]
        maximum_size_multiplier = self.settings["maximum_size_multiplier"]
        local_threshold_multiplier = self.settings["local_threshold_multiplier"]
        mask = create_circular_mask(mask_size * size_factor, mask_size * size_factor)
        progress.span("seed", ITERMAX_BOUNDS)(0.0, "Calculating maximum map")
        # ndi.grey_dilation, NOT skimage.filters.rank.maximum. Both compute the maximum over a flat
        # footprint, and their outputs are BIT-IDENTICAL -- verified with np.array_equal over the
        # whole map, on synthetic and real images, rather than assumed. The rank filter is
        # histogram-based and was measured at 2.135 s for the eleven calls this method makes against
        # 0.211 s here, on a 1024x1024 map with the shipped 7x7 footprint: a 10x difference in the
        # single most expensive operation in the application.
        #
        # It also lifts a constraint. rank.maximum accepts only uint8/uint16, which is why
        # calculate_edm_and_normalize ends in img_as_ubyte and quantises the distance map to 256
        # levels. grey_dilation has no such limit, so that quantisation is now a choice rather than
        # a requirement -- see the EDM item on the 2026-08-06 NucleusMapper checklist. Changing it
        # alters segmentation output, so it was NOT done with this change.
        maxi = ndi.grey_dilation(edm, footprint=mask)
        # The loop's share is divided by the configured iteration count rather than a fixed number:
        # `iterations` is a user setting, and every pass costs the same
        loop = progress.span("loop", ITERMAX_BOUNDS)
        ind = 0
        while ind < iterations:
            loop(ind / iterations, f"Calculating maximum map ({ind + 1}/{iterations})")
            maxi = ndi.grey_dilation(maxi, footprint=mask)
            ind += 1
        progress.span("threshold_local", ITERMAX_BOUNDS)(0.0, "Applying local threshold")
        # Scale first, then force the result odd. threshold_local requires an odd integer block
        # size, and the +1 that supplied it used to sit INSIDE the parenthesis, so the scaling
        # applied afterwards undid the property it was there to guarantee. Measured with the
        # default mask_size 7 and multiplier 8: size_factor 2.0 gave 114.0 and raised "block_size
        # must be odd!", while 1.5 gave 85.5 and was accepted silently -- the check is
        # `block_size % 2 == 0`, which a non-integer never satisfies, so a fractional window walks
        # straight past it. `| 1` rounds up to the next odd integer and cannot produce an even or
        # fractional value for any positive factor. At the default size_factor of 1.0 this is 57,
        # exactly what the old expression produced
        block_size = int(mask_size * local_threshold_multiplier * size_factor) | 1
        thresh = threshold_local(maxi, block_size=block_size)
        progress.span("fill", ITERMAX_BOUNDS)(0.0, "Filling holes")
        maxi = ndi.binary_fill_holes(maxi > thresh)
        maxi = np.logical_and(maxi, binary_map)
        progress.span("opening", ITERMAX_BOUNDS)(0.0, "Removing artefacts")
        maxi = opening(maxi, footprint=create_circular_mask(mask_size * maximum_size_multiplier * size_factor,
                                                            mask_size * maximum_size_multiplier * size_factor))
        return maxi

    @staticmethod
    def create_center_mask(max_it: np.ndarray, edm: np.ndarray,
                           progress=NO_PROGRESS) -> np.ndarray:
        """
        Method to create a center mask for watershed segmentation

        :param max_it: The iterative maximum map
        :param edm: The distance map the watershed will flood. The seed is placed at its maximum
            within each component -- see below for why that is not the centre of mass
        :param progress: Reporter owning the "centers" sub-stage. Defaults to a no-op so existing
            callers keep working unchanged
        :return: The nucleus extraction map
        """
        # Label individual areas of max_it
        area_map, labels = ndi.label(max_it)
        progress(0.0, "Locating nucleus centres")
        # ndi.maximum_position over the DISTANCE MAP, not ndi.center_of_mass over the component.
        #
        # The centre of mass of a non-convex region need not lie inside it, and a seed off the
        # distance ridge is dominated by its neighbours the moment the watershed floods -- it yields
        # a region a few pixels across. Measured on real data 2026-09-11: 3 of 166 seeds (1.8%) fell
        # outside their own component, and the nuclei they produced were 1, 4 and 28 px against a
        # median of 6188. Across all seeds the median distance value AT the seed was 31.4 where 35.9
        # was available inside the component.
        #
        # Measured again on deliberately non-convex shapes 2026-09-13 -- crescents, which is what a
        # merged nucleus looks like and the worst case for this: 18 of 30 centres of mass landed
        # outside, at a median distance value of 0.00, against 0 of 30 for the maximum. The cost is
        # +19.7% on this call, which is a couple of milliseconds.
        #
        # Note the edm here is the normalised, byte-quantised one -- 256 levels, which is an open
        # concern of its own -- so ties on a plateau are common and the first maximum is taken. That
        # is still a point on the ridge, which the centre of mass was not.
        centers = ndi.maximum_position(edm, area_map, range(1, labels + 1))
        progress(1.0, "Locating nucleus centres")
        # Create center map as starting point for watershed segmentation.
        #
        # The loop below was measured 2026-09-13 and is NOT worth vectorising: it runs once per
        # detected centre, a few dozen iterations, and costs 0.0001 s -- 0.2% of this method against
        # 90.6% for the call above and 9.2% for ndi.label. A numpy replacement was written and
        # timed; it reproduces the output exactly and saves 0.0000 s. The profiler label
        # "per-pixel python loop" is left over from a genuine per-pixel pass that was replaced
        # earlier, and it is what made this look like the expensive step.
        cmask = np.zeros(shape=max_it.shape, dtype=np.uint32)
        ind = 1
        for c in centers:
            cmask[int(c[0])][int(c[1])] = ind
            ind += 1
        return cmask

    @staticmethod
    def perform_watershed_segmentation(edm: np.ndarray, cmask: np.ndarray,
                                       mask: np.ndarray, line: bool) -> np.ndarray:
        """
        Method to perform watershed segmentation on the given mask
        :param edm: The Euclidean distance map of the map
        :param cmask: A map marking all centers
        :param mask: The binary map to segment
        :param line: Toggle to draw a line between segmented areas
        :return: The segmented binary map
        """
        # Create watershed segmentation based on centers.
        #
        # NEGATED AS FLOAT, since 2026-09-24. The map arrives as uint8, and `-edm` on an unsigned
        # array wraps modulo 256: 1..255 become 255..1, which keeps their order, but 0 stays 0 --
        # the LOWEST value where a true negation makes it the highest. A foreground pixel quantises
        # to 0 once the distance range exceeds ~383 px (a threshold that caught the whole frame),
        # and those pixels were flooded first. The upcast costs nothing: watershed converts its
        # input to float64 anyway, but only AFTER the minus had wrapped.
        #
        # Output-identical on every image where no foreground pixel quantises to 0, which is every
        # real image measured -- the flood order depends only on the ordering of the values, and
        # 256 - x orders 1..255 exactly as -x does
        return watershed(-edm.astype(np.float64), cmask, mask=mask, watershed_line=line)


"""
What the settings dictionaries of an analysis hold.

Annotations only: nothing here runs. Two dictionaries are passed around under similar names, and
they are different things -- ``RunSettings`` is what the analysis dialog returns, and the
``AnalysisSettings`` inside it are the parameters of the detection.
"""
from typing import Callable, Dict, List, TypedDict

ExperimentDetails = TypedDict("ExperimentDetails", {"name": str, "details": str, "notes": str})


class AnalysisSettings(TypedDict, total=False):
    """
    The parameters one analysis runs with

    ``total=False`` because it is filled in three places: the analysis dialog, the settings table of
    the database, and ``Detector.analyse_image``, which adds what it works out for the image. Lengths
    are in micrometres and areas in square micrometres unless noted.
    """
    # --- from the analysis dialog
    method: str
    #: Pixels per micrometre
    dots_per_micron: float
    #: Pixels per micrometre by image id, when the run does not use one factor for all
    per_image_scale: Dict[str, float]
    use_smoothing: bool
    smoothing_method: str
    use_background_reduction: bool
    background_reduction_method: str
    # --- added by Detector.analyse_image
    log: Callable[[str], None]
    #: The ACTIVE channels. The settings table holds one text under this key, which this replaces
    names: List[str]
    main_channel_name: str
    foci_channel_names: List[str]
    #: Pairs of channel names
    colocalization_pairs: List[List[str]]
    # --- from the settings table; types as create_settings.sql declares them
    logging: bool
    quality_check: bool
    ml_analysis: bool
    track_mouse: bool
    exp_std_name: str
    main_channel: int
    num_threads: int
    size_factor: float
    filter_radius: int
    gaussian_sigma: float
    denoising_weight: float
    sigma_color: float
    sigma_spatial: float
    bckg_subtr_order: int
    bckg_subtr_diameter: int
    bckg_subtr_feature_min: float
    bckg_subtr_feature_max: float
    min_sigma: float
    max_sigma: float
    num_sigma: int
    acc_thresh: float
    overlap: float
    percent_hmax: float
    iterations: int
    mask_size: int
    local_threshold_multiplier: int
    maximum_size_multiplier: int
    fcn_certainty_nuclei: float
    fcn_certainty_foci: float
    min_main_area: float
    max_main_area: float
    min_foc_area: float
    max_foc_area: float
    max_foc_overlap: float
    min_foc_int: float
    min_foc_cont: float
    colocalization_distance: float
    merge_distance: float


#: What AnalysisSettingsDialog.get_data returns. The functional form because of "re-analyse", which
#: is no identifier. The lists have one entry per channel of the dialog, active or not, and `main`
#: and the pairs index them
RunSettings = TypedDict("RunSettings", {
    "re-analyse": bool,
    "uniform_scale": bool,
    "add_to_experiment": bool,
    "experiment_details": ExperimentDetails,
    "names": List[str],
    "activated": List[bool],
    "main": int,
    "colocalization_pairs": List[List[int]],
    "analysis_settings": AnalysisSettings,
})

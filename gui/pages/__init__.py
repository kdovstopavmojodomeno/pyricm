__version__ = "0.1.0"
from ricm.processing.background import (
    parabolic_background_substraction,
    normalize,
    normalize_,
    image_processing,
)
from ricm.processing.signal import normalize_signal, process_signal_auto
from ricm.processing.profile import profile_with_line, azimuthal_average
from ricm.alignment.sift import alignment, prepare_inputs, warp_from_text
from ricm.optics.intensity import I_func_basic, I_func_corrected
from ricm.optics.residuals import (
    residual_for_leastsq_2wavelengths_basic,
    residual_for_least_squares_2wavelengths_basic,
    residual_for_leastsq_2wavelengths_corrected,
    residual_for_least_squares_2wavelengths_corrected,
    residual_for_leastsq_3wavelengths_basic,
    residual_for_least_squares_3wavelengths_basic,
    residual_for_leastsq_3wavelengths_corrected,
    residual_for_least_squares_3wavelengths_corrected,
)
from ricm.optics.geometry import lense_height, lense_height_px
from ricm.detection.hough import find_fringe_center_hough, select_center, annulus_mask
from ricm.utils import wavelength_meters, wavelength_from_name, index_wavelength, change_analysis_scale_value

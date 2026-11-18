from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.optimize import least_squares, OptimizeResult

from pyricm.ricm.optics.intensity import I_func_basic, I_func_corrected
from pyricm.ricm.utils.validation import check_array, check_choice, check_real


def fit_height(I1: float, I2: float, w1: float, w2: float, n: float = 1.4, phi: float = np.pi,
               INA: float = 0.4, model: str = "basic", h0: float = 50e-9,
               bounds: Tuple[float, float] = (0.0, np.inf)) -> Tuple[float, OptimizeResult]:
    """
    Calculate film height from measured intensities at two wavelengths.

    Parameters
    ----------
    I1, I2: float
        Normalized experimental intensities at wavelengths w1 and w2.
    w1, w2: float
        Wavelengths in meters.
    n: float, optional
        Refractive index of the film (default is 1.4 for silicone oil)
    phi: float, optional
        Phase shift, default is pi
    INA: float, optional
        Illumination numerical aperture (default is 0.4); only used by the "corrected" model.
    model: {"basic", "corrected"}, optional
        "basic" - standard RICM intensity model.
        "corrected" - model with INA correction.
    h0: float, optional
        Initial guess of the height in meters (default is 50 nm).
    bounds: tuple of float, optional
        (lower, upper) limits of the height in meters. Default is (0, inf).
        Use the previous height as lower bound to get a monotonic profile.

    Returns
    -------
    h: float
        Reconstructed height in meters.
    result: scipy.optimize.OptimizeResult
        Full result of scipy.optimize.least_squares, for diagnostics.

    Raises
    ------
    TypeError
        If a numeric argument is not a number.
    ValueError
        If model is not "basic" or "corrected", a wavelength or n is not positive,
        INA is outside [0, n], or bounds are not an ordered (lower, upper) pair.
    """
    check_choice(model, "model", ("basic", "corrected"))
    I1 = check_real(I1, "I1")
    I2 = check_real(I2, "I2")
    w1 = check_real(w1, "w1", positive=True)
    w2 = check_real(w2, "w2", positive=True)
    n = check_real(n, "n", positive=True)
    phi = check_real(phi, "phi")
    h0 = check_real(h0, "h0")
    if model == "corrected":
        INA = check_real(INA, "INA", nonnegative=True, maximum=n)
    bounds_arr = check_array(bounds, "bounds", ndim=1)
    if bounds_arr.shape != (2,) or np.any(np.isnan(bounds_arr)) or bounds_arr[0] >= bounds_arr[1]:
        raise ValueError(f"bounds must satisfy lower < upper, got {bounds!r}.")
    bounds = (float(bounds_arr[0]), float(bounds_arr[1]))

    if model == "basic":
        def intensity(h, wavelength):
            return I_func_basic(h, wavelength, n=n, phi=phi)
    else:
        def intensity(h, wavelength):
            return I_func_corrected(h, wavelength, n=n, phi=phi, INA=INA)

    lower, upper = bounds
    h0 = min(max(h0, lower), upper)

    def residuals(h):
        return [intensity(h[0], w1) - I1, intensity(h[0], w2) - I2]

    result = least_squares(
        residuals,
        x0=[h0],
        bounds=([lower], [upper]),
        xtol=1e-12,
        ftol=1e-12,
    )
    return float(result.x[0]), result

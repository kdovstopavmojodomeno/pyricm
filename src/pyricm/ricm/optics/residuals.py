from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from pyricm.ricm.optics.intensity import I_func_basic, I_func_corrected
from pyricm.ricm.utils.validation import check_array


def _height(h: ArrayLike) -> float:
    """First element of the optimization variable as float."""
    arr = check_array(h, "h", min_size=1, finite=True)
    return float(arr.flat[0])


def residual_for_leastsq_2wavelengths_basic(h: ArrayLike, I1_exp: ArrayLike, I2_exp: ArrayLike,
                                            w1: float, w2: float) -> list[np.ndarray]:
    """
    Residuals for lest-squares fit of height using two wavelength for basic model.
    Computes residuals between experimental intensities and modeled intensities
    from basic intensity function at two wavelengths.

    Parameters
    ----------
    h: array_like
        Optimization variabe. Only the first element is used as scalar height.
    I1_exp, I2_exp: float or array_like
        Experimental intensity at wavelngths w1 and w2
    w1, w2: float
        Wavelengths

    Returns
    -------
    residuals: list
        List of residuals for the two wavelengths
    """
    h0 = _height(h)
    return [
        I_func_basic(h0, w1) - check_array(I1_exp, "I1_exp", finite=True),
        I_func_basic(h0, w2) - check_array(I2_exp, "I2_exp", finite=True),
    ]
def residual_for_least_squares_2wavelengths_basic(h: ArrayLike, I1_exp: ArrayLike, I2_exp: ArrayLike,
                                                  w1: float, w2: float) -> list[np.ndarray]:
    """
    Alias for residual_for_leastsq_2wavelengths_basic.

    Parameters
    ----------
    h: array_like
        Optimization variabe. Only the first element is used as scalar height.
    I1_exp, I2_exp: float or array_like
        Experimental intensity at wavelngths w1 and w2
    w1, w2: float
        Wavelengths
    
    Returns
    -------
    residuals: list
        List of residuals for the two wavelengths
    """
    return residual_for_leastsq_2wavelengths_basic(h, I1_exp, I2_exp, w1, w2)

def residual_for_leastsq_2wavelengths_corrected(h: ArrayLike, I1_exp: ArrayLike, I2_exp: ArrayLike,
                                                w1: float, w2: float) -> list[np.ndarray]:
    """
    Residuals for least squares fit of height using two wavelength for INA corrected model.
    Computes residuals between experimental intesnities and modeled intensities from
    corrected intensity function at two wavelengths.

    Parameters
    ----------
    h: array_like
        Optimization variabe. Only the first element is used as scalar height.
    I1_exp, I2_exp: float or array_like
        Experimental intensity at wavelngths w1 and w2
    w1, w2: float
        Wavelengths
    
    Returns
    -------
    residuals: list
        List of residuals for the two wavelengths
    """
    h0 = _height(h)
    return [
        I_func_corrected(h0, w1) - check_array(I1_exp, "I1_exp", finite=True),
        I_func_corrected(h0, w2) - check_array(I2_exp, "I2_exp", finite=True),
    ]
def residual_for_least_squares_2wavelengths_corrected(h: ArrayLike, I1_exp: ArrayLike, I2_exp: ArrayLike,
                                                      w1: float, w2: float) -> list[np.ndarray]:
    """
    Alias for residual_for_leastsq_2wavelengths_corrected.

    Parameters
    ----------
    h: array_like
        Optimization variabe. Only the first element is used as scalar height.
    I1_exp, I2_exp: float or array_like
        Experimental intensity at wavelngths w1 and w2
    w1, w2: float
        Wavelengths
    
    Returns
    -------
    residuals: list
        List of residuals for the two wavelengths
    """
    return residual_for_leastsq_2wavelengths_corrected(h, I1_exp, I2_exp, w1, w2)


def residual_for_leastsq_3wavelengths_basic(h: ArrayLike, I1_exp: ArrayLike, I2_exp: ArrayLike, I3_exp: ArrayLike,
                                            w1: float, w2: float, w3: float) -> list[np.ndarray]:
    """
    Residuals for least squares fit of height using three wavelength for basic model.
    Computes residuals between experimental intensities and modeled intensities
    from basic intensity function at three wavelengths.

    Parameters
    ----------
    h: array_like
        Optimization variabe. Only the first element is used as scalar height.
    I1_exp, I2_exp,I3_exp: float or array_like
        Experimental intensity at wavelngths w1, w2 and w3
    w1, w2,w3: float
        Wavelengths

    Returns
    -------
    residuals: list
        List of residuals for the three wavelengths
    """

    h0 = _height(h)
    return [
        I_func_basic(h0, w1) - check_array(I1_exp, "I1_exp", finite=True),
        I_func_basic(h0, w2) - check_array(I2_exp, "I2_exp", finite=True),
        I_func_basic(h0, w3) - check_array(I3_exp, "I3_exp", finite=True)
    ]
def residual_for_least_squares_3wavelengths_basic(h: ArrayLike, I1_exp: ArrayLike, I2_exp: ArrayLike,
                                                  I3_exp: ArrayLike, w1: float, w2: float,
                                                  w3: float) -> list[np.ndarray]:
    """
    Alias for residual_for_leastsq_3wavelengths_basic.

    Parameters
    ----------
    h: array_like
        Optimization variabe. Only the first element is used as scalar height.
    I1_exp, I2_exp,I3_exp: float or array_like
        Experimental intensity at wavelngths w1, w2 and w3
    w1, w2,w3: float
        Wavelengths

    Returns
    -------
    residuals: list
        List of residuals for the three wavelengths

    """
    return residual_for_leastsq_3wavelengths_basic(h, I1_exp, I2_exp,I3_exp, w1, w2,w3)


def residual_for_leastsq_3wavelengths_corrected(h: ArrayLike, I1_exp: ArrayLike, I2_exp: ArrayLike,
                                                I3_exp: ArrayLike, w1: float, w2: float,
                                                w3: float) -> list[np.ndarray]:
    """
    Residuals for least squares fit of height using three wavelength for INA corrected model.
    Computes residuals between experimental intensities and modeled intensities
    from INA corrected intensity function at three wavelengths.

    Parameters
    ----------
    h: array_like
        Optimization variabe. Only the first element is used as scalar height.
    I1_exp, I2_exp,I3_exp: float or array_like
        Experimental intensity at wavelngths w1, w2 and w3
    w1, w2,w3: float
        Wavelengths

    Returns
    -------
    residuals: list
        List of residuals for the three wavelengths
    """
    h0 = _height(h)
    return [
        I_func_corrected(h0, w1) - check_array(I1_exp, "I1_exp", finite=True),
        I_func_corrected(h0, w2) - check_array(I2_exp, "I2_exp", finite=True),
        I_func_corrected(h0, w3) - check_array(I3_exp, "I3_exp", finite=True)
    ]
def residual_for_least_squares_3wavelengths_corrected(h: ArrayLike, I1_exp: ArrayLike, I2_exp: ArrayLike,
                                                      I3_exp: ArrayLike, w1: float, w2: float,
                                                      w3: float) -> list[np.ndarray]:
    """
    Alias for residual_for_leastsq_3wavelengths_corrected.

    Parameters
    ----------
    h: array_like
        Optimization variabe. Only the first element is used as scalar height.
    I1_exp, I2_exp,I3_exp: float or array_like
        Experimental intensity at wavelngths w1, w2 and w3
    w1, w2,w3: float
        Wavelengths

    Returns
    -------
    residuals: list
        List of residuals for the three wavelengths

    """
    return residual_for_leastsq_3wavelengths_corrected(h, I1_exp, I2_exp,I3_exp, w1, w2,w3)

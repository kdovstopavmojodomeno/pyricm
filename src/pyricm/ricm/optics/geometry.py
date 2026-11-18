from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from pyricm.ricm.utils.validation import check_array, check_real


def lense_height(r: ArrayLike, R: float, h0: float) -> np.ndarray:
    """
    Height of a spherical cap with radius of curvature R at distance r from its apex.
    Values with |r| > R are NaN.

    Parameters
    ----------
    r: array_like
        Radial distance from the apex in meters.
    R: float
        Radius of curvature in meters.
    h0: float
        Height of the apex in meters.

    Raises
    ------
    TypeError
        If an argument is not numeric.
    ValueError
        If R is not positive or an argument is not finite.
    """
    r_arr=check_array(r,"r",min_size=0,finite=True)
    R=check_real(R,"R",positive=True)
    h0=check_real(h0,"h0")
    with np.errstate(invalid="ignore"):
        return h0+R-np.sqrt(R**2-r_arr**2)

def lense_height_px(r_px: ArrayLike, R: float, h0: float, scale_um_per_px: float) -> np.ndarray:
    """
    Same as lense_height but with the radial distance r_px in pixels and the pixel size in um/px.

    Raises
    ------
    TypeError
        If an argument is not numeric.
    ValueError
        If scale_um_per_px or R is not positive.
    """
    scale_m_per_px=check_real(scale_um_per_px,"scale_um_per_px",positive=True)*1e-6
    r_m=check_array(r_px,"r_px",min_size=0,finite=True)*scale_m_per_px
    return lense_height(r_m,R,h0)

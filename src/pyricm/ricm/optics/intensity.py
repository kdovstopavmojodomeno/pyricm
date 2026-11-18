from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from pyricm.ricm.utils.validation import check_array, check_real


def _as_wavelength(wavelength: ArrayLike) -> np.ndarray:
    arr = check_array(wavelength, "wavelength", finite=True)
    if np.any(arr <= 0):
        raise ValueError("wavelength must be > 0 (in meters).")
    return arr


def _as_height(h: ArrayLike) -> np.ndarray:
    return check_array(h, "h", finite=True)


def I_func_basic(h: ArrayLike, wavelength: ArrayLike, n: float = 1.4, phi: float = np.pi) -> np.ndarray:
    """
    Compute an idealized normalized interference intensity for a thin film.
    
    Parameters
    ----------
    h: array_like
        Film thickness
    wavelength: float or array_like
    n: float, optional
        Refractive index of the film (default is 1.4 for silicone oil)
    phi: float, optional
        Phase shift, default is pi
    
    Returns
    -------
    I: array_like
        Normalized interference intensity in the range [0,1]

    Notes
    -----
    Simplest form of hte interference intensity for quasi-normal incidence.

    Raises
    ------
    TypeError
        If an argument is not numeric.
    ValueError
        If wavelength or n is not positive, or an argument is empty or not finite.
    """
    wl = _as_wavelength(wavelength)
    h_arr = _as_height(h)
    n = check_real(n, "n", positive=True)
    phi = check_real(phi, "phi")
    return (np.cos(4*np.pi*n*h_arr/wl + phi) + 1)/2 

def I_func_corrected(h: ArrayLike, wavelength: ArrayLike, n: float = 1.4, phi: float = np.pi,
                     INA: float = 0.4) -> np.ndarray:
    """
    INA corrected normalized interference intensity model.
    
    Parameters
    ----------
    h: array_like
        Film thickness
    wavelength: float or array_like
    n: float, optional
        Refractive index of the film (default is 1.4 for silicone oil)
    phi: float, optional
        Phase shift, default is pi
    INA: float, optional
        Illumination numerical aperture (default is set to 0.4)
    
    Returns
    -------
    I: array_like
        Normalized interference intensity in the range [0,1]

    Raises
    ------
    TypeError
        If an argument is not numeric.
    ValueError
        If wavelength or n is not positive, INA is outside [0, n],
        or an argument is empty or not finite.
    """
    wl = _as_wavelength(wavelength)
    h_arr = _as_height(h)
    n=check_real(n, "n", positive=True)
    phi = check_real(phi, "phi")
    INA = check_real(INA, "INA", nonnegative=True, maximum=n)
    #INA=0.4#0.8#0.8#0.4
    k=2*np.pi/wl
    alfa=np.arcsin(INA/n)
    yval=2*k*h_arr*np.sin(alfa/2)**2
      
    # np.sinc(x) = sin(pi*x)/(pi*x), including the continuous limit at zero.
    envelope = np.sinc(yval / np.pi)
    return 0.5 * (1 + envelope*np.cos((4 * np.pi * n * h_arr*(1-np.sin(alfa/2)**2)) / wl+phi))


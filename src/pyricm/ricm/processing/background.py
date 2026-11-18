from __future__ import annotations

import numpy as np
import cv2
from numpy.typing import ArrayLike

from pyricm.ricm.utils.validation import check_array, check_image

def parabolic_background_substraction(gray: ArrayLike) -> np.ndarray:
    """
    Substract a fitted 2D parabolic background froma grayscale image.

    Paramteres
    ----------
    gray: array_like
        2D grayscale image. The input is converted to a NumPy array of type float64.

    Returns
    -------
    corrected: ndarray
        2D array respresenting the background-substratced image with non-negative values

    Notes
    -----
    The background is modeled as a 2D paraboloid of the form:
        f(x,y)=a0 + a1*x + a2*y + a3*x^2 + a4*x*y + a5*y^2
    The coefficients are estimated using a least-squares solution.

    Raises
    ------
    TypeError
        If gray cannot be converted to an array of numbers.
    ValueError
        If gray is None, empty or not 2D.
    """
    img=check_array(gray,"gray",ndim=2,finite=True)
    nrows,ncols=img.shape
    y,x=np.mgrid[0:nrows,0:ncols]  
    X=np.column_stack([np.ones(img.size),x.ravel(),y.ravel(),x.ravel()**2,x.ravel()*y.ravel(),y.ravel()**2])
    z=img.ravel()
    coeffs,*_=np.linalg.lstsq(X,z,rcond=None)
    bg=coeffs[0]+coeffs[1]*x+coeffs[2]*y+coeffs[3]*x**2+coeffs[4]*x*y+coeffs[5]*y**2
    corrected=img-bg
    corrected =corrected-corrected.min()
    return corrected

def normalize(image: np.ndarray) -> np.ndarray:
    """
    Normalize image intensities to the range [0,1], ignoring zero-valued pixels;
    useful when parts of the image are black due to warping

    Parameters
    ----------
    image: array_like

    Returns
    -------
    normalized_image: ndarray
        Normalized image with values in the range [0,1] only using  non-zero pixels.

    Raises
    ------
    TypeError
        If image is not a numpy array.
    ValueError
        If image is None, empty, non-finite, has no positive pixels,
        or all positive pixels have the same intensity.
    """
    image=check_image(image,"image",ndim=(2,3))
    mask = image > 0
    if not np.any(mask):
        raise ValueError("image has no positive pixels to normalize.")
    non_zero_pixels = image[mask]
    minimum, maximum = np.min(non_zero_pixels), np.max(non_zero_pixels)
    if maximum == minimum:
        raise ValueError("image has constant positive intensities and cannot be normalized.")
    normalized_image = np.zeros_like(image, dtype=np.float32) 
    normalized_image[mask] = (non_zero_pixels - minimum) / (maximum - minimum)
   
    return normalized_image

def normalize_(a: ArrayLike) -> np.ndarray:
    """
    Helper function; normalize array to the range [0,1] using min-max scaling.

    Parameters
    ----------
    a: array_like

    Returns
    -------
    normalized_a: ndarray
        Normalized array with values in the range [0,1]

    Raises
    ------
    ValueError
        If a is empty.
    """
    values=check_array(a,"a",finite=True)
    amin,amax=np.nanmin(values),np.nanmax(values)
    return (values-amin)/(amax-amin+1e-12)

def image_processing(img: np.ndarray) -> np.ndarray:
    """
    Background substraction and normalization of an image.

    Returns
    -------
    processed: ndarray
        Background-subtracted and normalized image with values in the range [0,1]

    Raises
    ------
    TypeError
        If img is not a numpy array.
    ValueError
        If img is None, empty or not a 2D or 3-channel image.
    """
    img=check_image(img,"img",ndim=(2,3))
    if img.ndim==3 and img.shape[2]!=3:
        raise ValueError(f"img must have 3 channels when it is a color image, got shape {img.shape}.")
    if img.ndim==3:
        if img.dtype not in (np.dtype(np.uint8), np.dtype(np.uint16), np.dtype(np.float32)):
            raise ValueError("img must have dtype uint8, uint16 or float32 for color conversion.")
        gray=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray=img
    corrected=parabolic_background_substraction(gray)
    normalized=normalize(corrected)
    return normalized

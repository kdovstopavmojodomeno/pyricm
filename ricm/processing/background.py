import numpy as np
import cv2

def parabolic_background_substraction(gray):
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
    """
    img=np.asarray(gray,np.float64)
    nrows,ncols=img.shape
    y,x=np.mgrid[0:nrows,0:ncols]  
    X=np.column_stack([np.ones(img.size),x.ravel(),y.ravel(),x.ravel()**2,x.ravel()*y.ravel(),y.ravel()**2])
    z=img.ravel()
    coeffs,*_=np.linalg.lstsq(X,z,rcond=None)
    bg=coeffs[0]+coeffs[1]*x+coeffs[2]*y+coeffs[3]*x**2+coeffs[4]*x*y+coeffs[5]*y**2
    corrected=img-bg
    corrected =corrected-corrected.min()
    return corrected

def normalize(image):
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

    """
    mask = image > 0
    non_zero_pixels = image[mask]
    normalized_image = np.zeros_like(image, dtype=np.float32) 
    normalized_image[mask] = (non_zero_pixels - np.min(non_zero_pixels)) / (np.max(non_zero_pixels) - np.min(non_zero_pixels))
   
    return normalized_image

def normalize_(a):
    """
    Helper function; normalize array to the range [0,1] using min-max scaling.

    Parameters
    ----------
    a: array_like

    Returns
    -------
    normalized_a: ndarray
        Normalized array with values in the range [0,1]
    """
    a=np.asarray(a)
    amin,amax=np.nanmin(a),np.nanmax(a)
    return (a-amin)/(amax-amin+1e-12)

def image_processing(img):
    """
    Background substraction and normalization of an image.

    Returns
    -------
    processed: ndarray
        Background-subtracted and normalized image with values in the range [0,1]
    """
    if img.ndim==3:
        gray=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray=img
    corrected=parabolic_background_substraction(gray)
    normalized=normalize(corrected)
    return normalized

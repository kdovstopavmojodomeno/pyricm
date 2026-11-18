from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import cv2

from pyricm.ricm.utils.validation import check_bool, check_image, check_int, check_real, check_array


def alignment(image1: np.ndarray, image2: np.ndarray,
              sift_nfeatures: int = 8000,#0
              sift_nOctaveLayers: int = 5,#3
              sift_contrastThreshold: float = 0.02,#0.04
              sfit_edgeThreshold: float = 10,
              sift_sigma: float = 1.6,
              matcher_crossCheck: bool = True,
              match_sort: bool = True,
              ransac_reprojThreshold: float = 3.0,#4.0
              ransac_confidence: float = 0.999,#0.995
              clahe_clip: float = 2.0,
              clahe_grid: Tuple[int, int] = (8,8),
              warp_flags: int = cv2.INTER_CUBIC
              ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Align one image to another using SIFT feature matching and homography estimation. 
    Function detecht SIFT keypoints in both images, mathces them using a brute force matches,
    estimates a homography matrix using RANSAC and warps the first image to align with the second image.

    Parameters
    ----------
    image1: array_like
        First input image (to be aligned)
    image2: array_like
        Second input image (reference)
    sift_nfeatures: int, optional
        Max. number of SIFT features to retain (default is 8000).
    sift_nOctaveLayers: int, optional
        Number of octave layers used by SIFT detector
    sift_contrastThreshold: float, optional
        Contrast threshold used to filter out weak SIFT features
    sfit_edgeThreshold: float, optional 
    sift_sigma: float, optional
        Sigma of the Gaussian applied to the input image at the octave #0
    matcher_crossCheck: bool, optional
        If Ture, enables cross-checking
    match_sort: bool, optional
        If True, mathces are sorted by ascending descriptor distance
    ransac_reprojThreshold: float, optional
        Max. allowed reprojection error to trat a point aire as an inlier in RANSAC H est.
    ransac_confidence: float, optional
        Confidence level for RANSAC H estimation
    clahe_clip: float, optional
        Clip limit for CLAHE contrast enhancement
    clahe_grid: tuple, optional
        Tile grid size for CLAHE
    warp_flags: int, optional
        Interpolation flags

    Returns 
    -------
    aligned_image: ndarray
        Image obtained by warping "image1" to "image2"
        Shape mathces spatial dimensions of reference image
    homography: ndarray
        3x3 homography matrix used for warping

    Notes
    -----
    If not enough keypoints are detected adding custom points to images in photoshop or similar
    may help imporve alignment. Alternatively adjusting SIFT parameters may help. 

    Raises
    ------
    TypeError
        If an image is not a numpy array or a parameter has the wrong type.
    ValueError
        If an image is missing (None), empty, not 2D/3D uint8/uint16, a parameter is out of range,
        or too few matching features are found to estimate the homography.
    """
    image1=check_image(image1,"image1",dtypes=(np.uint8,np.uint16))
    image2=check_image(image2,"image2",dtypes=(np.uint8,np.uint16))
    check_int(sift_nfeatures,"sift_nfeatures",minimum=0)
    check_int(sift_nOctaveLayers,"sift_nOctaveLayers",minimum=1)
    check_real(sift_contrastThreshold,"sift_contrastThreshold",positive=True)
    check_real(sfit_edgeThreshold,"sfit_edgeThreshold",positive=True)
    check_real(sift_sigma,"sift_sigma",positive=True)
    check_real(ransac_reprojThreshold,"ransac_reprojThreshold",positive=True)
    confidence=check_real(ransac_confidence,"ransac_confidence")
    if not 0.0<confidence<1.0:
        raise ValueError(f"ransac_confidence must be in the open interval (0, 1), got {confidence}.")
    check_real(clahe_clip,"clahe_clip",positive=True)
    matcher_crossCheck = check_bool(matcher_crossCheck, "matcher_crossCheck")
    match_sort = check_bool(match_sort, "match_sort")
    check_int(warp_flags, "warp_flags", minimum=0)
    grid=check_array(clahe_grid,"clahe_grid",ndim=1,finite=True)
    if grid.shape!=(2,) or np.any(grid<1) or np.any(grid != np.floor(grid)):
        raise ValueError(f"clahe_grid must be two positive integers, got {clahe_grid!r}.")
    clahe_grid=(int(grid[0]),int(grid[1]))


    def conv_gray(img):
        if img is None:
            raise ValueError("Image for alignment is missing (not loaded). Load all images before running the alignment.")
        if img.ndim==2:
            return img
        if img.ndim ==3:
            ch=img.shape[2]
            if ch==3:
                return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if ch==4:
                return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        raise ValueError(f"Unsupported image shape for alignment: {img.shape}")
        
    gray1=conv_gray(image1)
    gray2=conv_gray(image2)
    #gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
    #gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
    gray1=cv2.medianBlur(gray1,3)
    gray2=cv2.medianBlur(gray2,3)
    clahe=cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=clahe_grid)
    gray1=clahe.apply(gray1)
    gray2=clahe.apply(gray2)
    #SIFT only accepts 8-bit images
    if gray1.dtype!=np.uint8:
        gray1=(gray1>>8).astype(np.uint8)
    if gray2.dtype!=np.uint8:
        gray2=(gray2>>8).astype(np.uint8)

    sift = cv2.SIFT_create(
        nfeatures=sift_nfeatures,
        nOctaveLayers=sift_nOctaveLayers,
        contrastThreshold=sift_contrastThreshold,
        edgeThreshold=sfit_edgeThreshold,
        sigma=sift_sigma       
        )
    keypoints1, descriptors1 = sift.detectAndCompute(gray1, None)
    keypoints2, descriptors2 = sift.detectAndCompute(gray2, None)
    if descriptors1 is None or descriptors2 is None:
        raise ValueError("No SIFT features found in one of the images; adjust the SIFT/preprocessing parameters.")
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=matcher_crossCheck)
    matches = bf.match(descriptors1, descriptors2)
    if len(matches)<4:
        raise ValueError(f"Only {len(matches)} matching features found; at least 4 are needed to estimate the homography.")
    if match_sort:
        matches = sorted(matches, key=lambda x: x.distance)
    points1 = np.zeros((len(matches), 2), dtype=np.float32)
    points2 = np.zeros((len(matches), 2), dtype=np.float32)
    for i, match in enumerate(matches):
        points1[i, :] = keypoints1[match.queryIdx].pt
        points2[i, :] = keypoints2[match.trainIdx].pt
    homography, mask = cv2.findHomography(points1, points2, cv2.RANSAC,ransac_reprojThreshold, confidence=ransac_confidence)
    if homography is None:
        raise ValueError("Could not estimate a homography from the matches; adjust the SIFT or RANSAC parameters.")
    """This could potentially cause issues if images have different number of channels"""
    #height, width,channels = image2.shape
    height, width = image2.shape[:2]

    #aligned_image = cv2.warpPerspective(image1, homography, (width, height))
    aligned_image = cv2.warpPerspective(image1, homography, (width, height), flags=warp_flags)

    return aligned_image, homography

def prepare_inputs(image1: Optional[np.ndarray], image2: Optional[np.ndarray], image3: Optional[np.ndarray],
                   from_index: int, to_index: int
                   ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str, str]:
    """
    Select the source and target image for alignment by index.

    Parameters
    ----------
    image1, image2, image3: array_like or None
        Input images (image3 may be None in dual wavelength mode).
    from_index, to_index: int
        Zero-based indices (0=image1, 1=image2, 2=image3) of the image to align
        and of the reference image.

    Returns
    -------
    image_from, image_to: array_like or None
        Selected images.
    name_from, name_to: str
        One-based image names ("1", "2" or "3") of the selected images.
    """
    #image 1 = index 0, image 2 = index 1, image 3 = index 2
    check_int(from_index,"from_index",minimum=0,maximum=2)
    check_int(to_index,"to_index",minimum=0,maximum=2)
    images = {0: image1, 1: image2, 2: image3}
    image_from=images.get(from_index)
    image_to=images.get(to_index)

    name_from=str(from_index + 1)
    name_to=str(to_index + 1)
    return image_from, image_to, name_from, name_to

  
def warp_from_text(text: str) -> int:
        """
        Convert an interpolation name to the matching OpenCV constant.

        Parameters
        ----------
        text: str
            One of "INTER_NEAREST", "INTER_LINEAR", "INTER_CUBIC", "INTER_LANCZOS4".

        Returns
        -------
        int
            OpenCV interpolation flag; cv2.INTER_CUBIC for unknown names.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be a string, got {type(text).__name__}.")
        if text == "INTER_NEAREST":
            return cv2.INTER_NEAREST
        if text == "INTER_LINEAR":
            return cv2.INTER_LINEAR
        if text == "INTER_CUBIC":
            return cv2.INTER_CUBIC
        if text == "INTER_LANCZOS4":
            return cv2.INTER_LANCZOS4
        return cv2.INTER_CUBIC  #default

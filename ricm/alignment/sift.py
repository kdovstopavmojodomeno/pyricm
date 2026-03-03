import numpy as np
import cv2


def alignment(image1, image2,
              sift_nfeatures=8000,#0
              sift_nOctaveLayers=5,#3
              sift_contrastThreshold=0.02,#0.04
              sfit_edgeThreshold=10,
              sift_sigma=1.6,
              matcher_crossCheck=True,
              match_sort=True,
              ransac_reprojThreshold=3.0,#4.0
              ransac_confidence=0.999,#0.995
              clahe_clip=2.0,
              clahe_grid=(8,8),
              warp_flags=cv2.INTER_CUBIC             
              ):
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
    
    """


    def conv_gray(img):
        if img.ndim==2:
            return img
        if img.ndim ==3:
            ch=img.shape[2]
            if ch==3:
                return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if ch==4:
                return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        
    gray1=conv_gray(image1)
    gray2=conv_gray(image2)
    #gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
    #gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)
    gray1=cv2.medianBlur(gray1,3)
    gray2=cv2.medianBlur(gray2,3)
    clahe=cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=clahe_grid)
    gray1=clahe.apply(gray1)
    gray2=clahe.apply(gray2)

    sift = cv2.SIFT_create(
        nfeatures=sift_nfeatures,
        nOctaveLayers=sift_nOctaveLayers,
        contrastThreshold=sift_contrastThreshold,
        edgeThreshold=sfit_edgeThreshold,
        sigma=sift_sigma       
        )
    keypoints1, descriptors1 = sift.detectAndCompute(gray1, None)
    keypoints2, descriptors2 = sift.detectAndCompute(gray2, None)
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=matcher_crossCheck)
    matches = bf.match(descriptors1, descriptors2)
    if match_sort:
        matches = sorted(matches, key=lambda x: x.distance)
    points1 = np.zeros((len(matches), 2), dtype=np.float32)
    points2 = np.zeros((len(matches), 2), dtype=np.float32)
    for i, match in enumerate(matches):
        points1[i, :] = keypoints1[match.queryIdx].pt
        points2[i, :] = keypoints2[match.trainIdx].pt
    homography, mask = cv2.findHomography(points1, points2, cv2.RANSAC,ransac_reprojThreshold, confidence=ransac_confidence)
    """This could potentially cause issues if images have different number of channels"""
    #height, width,channels = image2.shape
    height, width = image2.shape[:2]

    #aligned_image = cv2.warpPerspective(image1, homography, (width, height))
    aligned_image = cv2.warpPerspective(image1, homography, (width, height), flags=warp_flags)

    return aligned_image, homography

def prepare_inputs(image1,image2,image3, from_index, to_index):
    #image 1 = index 0, image 2 = index 1, image 3 = index 2
    images = {0: image1, 1: image2, 2: image3}
    image_from=images.get(from_index)
    image_to=images.get(to_index)

    name_from=str(from_index + 1)
    name_to=str(to_index + 1)
    return image_from, image_to, name_from, name_to

  
def warp_from_text(text):
        if text == "INTER_NEAREST":
            return cv2.INTER_NEAREST
        if text == "INTER_LINEAR":
            return cv2.INTER_LINEAR
        if text == "INTER_CUBIC":
            return cv2.INTER_CUBIC
        if text == "INTER_LANCZOS4":
            return cv2.INTER_LANCZOS4
        return cv2.INTER_CUBIC  #default
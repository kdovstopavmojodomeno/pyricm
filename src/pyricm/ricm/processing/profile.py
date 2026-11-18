from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates
from skimage.draw import line as bresenham_line

from pyricm.ricm.processing.background import normalize_
from pyricm.ricm.utils.validation import check_bool, check_choice, check_image, check_int, check_point

def profile_with_line(image1: np.ndarray, image2: np.ndarray, image3: Optional[np.ndarray] = None,
                      point1: Optional[Sequence[float]] = None, point2: Optional[Sequence[float]] = None,
                      normalize: bool = False, show: bool = True,
                      labels: Sequence[str] = ("image1","image2","image3"),
                      mode: str = "interpolated", n_samples: int = 48
                      ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """
    Samlpe intensity profile along a line in two or three images.
    Line is defined by two points in (x,y) pixel coordinate. Profiles are sampled from 
    image 1,2 and optionally 3. Sampling can be performed on discrete pixels using a Bresenham line or via
    interpilation.
    Optionally the sampled profiles can be normalized and plots of the line overlay and resulting profiles can be displayed.

    Parameters
    ----------
    image1, imaage2: array_like
        2D images from which profiles are xtracted
    image3: array_like, optional
        Optional image
    point1, point2: array_like of length 2
        Endpoints of the profile line given as (x,y) pixel coordinates
    normalize: bool, optional
        If Ture, nomalize each sampled prfile to [0,1]
    show: bool, optional
        If Ture, display images with the profile line overlay and plot extractd intesnity profiles
    labels: tuple of str, optional
        Labels used in plots and legends
    mode: {"bresenham","nearest","interpolated"}, optional
        Sampling mode:
        - "bresenham": sample discrete pixels along the line
        - "nearest": sample n_sample points using nearest neighbour interpolation
        - "interpolated": sample n_sample points using linear interpolation
    n_samples: int, optional
        Number of samples along the line when using interpolation

    Returns
    -------
    out: dict
        Dictionary containing sampled profiles with keys:
        - "p1": profile from image1
        - "p2": profile from image2
        - "p3": profile from image3 (if image3 is not None)
    x_pixels: ndarray
        Distance coordinates (in pixels) along the profile line

    Raises
    ------
    TypeError
        If an image is not a numpy array, mode is not a string or n_samples is not an integer.
    ValueError
        If an image is missing/empty/not 2D, point1 or point2 is missing or not an (x, y) pair,
        the two points coincide or lie outside an image, mode is unknown,
        labels do not cover all images, or n_samples is smaller than 2.
    """
    image1=check_image(image1,"image1",ndim=(2,))
    image2=check_image(image2,"image2",ndim=(2,))
    if image3 is not None:
        image3=check_image(image3,"image3",ndim=(2,))
    point1=check_point(point1,"point1")
    point2=check_point(point2,"point2")
    if point1==point2:
        raise ValueError("point1 and point2 must be different.")
    if not isinstance(mode,str):
        raise TypeError(f"mode must be a string, got {type(mode).__name__}.")
    mode = check_choice(mode.lower(), "mode", ("bresenham", "nearest", "interpolated"))
    normalize = check_bool(normalize, "normalize")
    show = check_bool(show, "show")
    check_int(n_samples,"n_samples",minimum=2)
    images = [("image1", image1), ("image2", image2)]
    if image3 is not None:
        images.append(("image3", image3))
    for image_name, image in images:
        height, width = image.shape
        for point_name, point in (("point1", point1), ("point2", point2)):
            if not (0 <= point[0] <= width - 1 and 0 <= point[1] <= height - 1):
                raise ValueError(f"{point_name} must lie inside {image_name} with shape {image.shape}, got {point}.")
    if show:
        if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
            raise TypeError("labels must be a sequence of strings.")
        if len(labels) < len(images) or any(not isinstance(label, str) for label in labels):
            raise ValueError("labels must contain one string for each image.")
    r0=int(round(point1[1]))
    c0=int(round(point1[0]))
    r1=int(round(point2[1]))
    c1=int(round(point2[0]))
    x0,y0=float(point1[0]),float(point1[1])
    x1,y1=float(point2[0]),float(point2[1])
    dx,dy=x1-x0,y1-y0
    L=np.hypot(dx,dy)
    ux,uy=dx/L,dy/L
    p1=p2=p3=None

    if mode=="bresenham":
        rr,cc=bresenham_line(r0,c0,r1,c1)
        p1=image1[rr,cc]
        p2=image2[rr,cc]
        if image3 is not None:
            p3=image3[rr,cc]
        step_lengths=np.hypot(np.diff(rr), np.diff(cc))
        x_pixels = np.concatenate([[0.0],np.cumsum(step_lengths)])
    else:
        radii=np.linspace(0.0,L,n_samples)
        xs=x0+radii*ux
        ys=y0+radii*uy
        coords=[ys,xs]
        order =0 if mode== "nearest" else 1
        p1=map_coordinates(image1,coords,order=order,mode="reflect")
        p2=map_coordinates(image2,coords,order=order,mode="reflect")
        if image3 is not None:
            p3=map_coordinates(image3,coords,order=order,mode="reflect")
        x_pixels=radii
        
    if normalize:
        p1_plot,p2_plot=normalize_(p1),normalize_(p2)
        if p3 is not None:
            p3_plot=normalize_(p3)
        else :
            p3_plot=None
        y_label="Intensity (norm)"
        p1,p2,p3=p1_plot,p2_plot,p3_plot
    else:
        p1_plot,p2_plot,p3_plot=p1,p2,p3
        y_label="Intensity (a.u.)"
    if show: 
        if image3 is None:               
            fig,axs=plt.subplots(1,2,figsize=(10,5))
            axs[0].imshow(image1,cmap="gray")
            axs[0].plot([point1[0],point2[0]],[point1[1],point2[1]],"r-")
            axs[0].set_title(f"{labels[0]} with profile")
            axs[0].axis("off")
            
            axs[1].imshow(image2,cmap="gray")
            axs[1].plot([point1[0],point2[0]],[point1[1],point2[1]],"r-")
            axs[1].set_title(f"{labels[1]} with profile")
            axs[1].axis("off")
            plt.tight_layout()

            plt.figure(figsize=(10,6))
            if p1_plot is not None:
                plt.plot(x_pixels,p1_plot,label=labels[0])
            if p2_plot is not None:
                plt.plot(x_pixels,p2_plot,label=labels[1])
        
        else: 
            fig,axs=plt.subplots(1,3,figsize=(15,5))
            axs[0].imshow(image1,cmap="gray")
            axs[0].plot([point1[0],point2[0]],[point1[1],point2[1]],"r-")
            axs[0].set_title(f"{labels[0]} with profile")
            axs[0].axis("off")

            axs[1].imshow(image2,cmap="gray")
            axs[1].plot([point1[0],point2[0]],[point1[1],point2[1]],"r-")
            axs[1].set_title(f"{labels[1]} with profile")
            axs[1].axis("off")

            axs[2].imshow(image3,cmap="gray")
            axs[2].plot([point1[0],point2[0]],[point1[1],point2[1]],"r-")
            axs[2].set_title(f"{labels[2]} with profile")
            axs[2].axis("off")

            plt.tight_layout
            plt.figure(figsize=(10,6))
            if p1_plot is not None:
                plt.plot(x_pixels,p1_plot,label=labels[0])
            if p2_plot is not None:
                plt.plot(x_pixels,p2_plot,label=labels[1])
            if p3_plot is not None:
                plt.plot(x_pixels,p3_plot,label=labels[2])
        plt.xlabel("Distance along profile (pixels)")
        plt.ylabel(y_label)
        plt.legend()
        plt.grid()
        plt.tight_layout()
    

    out={"p1":p1,"p2":p2}
    if p3 is not None:
        out["p3"]=p3
    return out,x_pixels

def azimuthal_average(image: np.ndarray, center: Optional[Sequence[float]] = None,
                      max_radius: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate the average intensity of pixels at each integer radius around a center.

    Parameters
    ----------
    image: array_like
        2D grayscale image.
    center: array_like, optional
        (x, y) center in pixels. Defaults to the image center.
    max_radius: int, optional
        Number of radii (in pixels) to compute. Defaults to the largest radius that
        stays inside the image.

    Returns
    -------
    radial_profile: ndarray
        Average intensity at each radius; radii without pixels are 0.
    radii: ndarray
        Radii in pixels, 0 to max_radius-1.

    Notes
    -----
    Based on https://github.com/ddaniel331/Calib_RICM/blob/main/Analyze_lens.ipynb

    Raises
    ------
    TypeError
        If image is not a numpy array or max_radius is not an integer.
    ValueError
        If image is missing/empty/not 2D, center is not an (x, y) pair or max_radius is smaller than 1.
    """
    image=check_image(image,"image",ndim=(2,))
    if center is not None:
        center=check_point(center,"center")
    if max_radius is not None:
        check_int(max_radius,"max_radius",minimum=1)
    y, x = np.indices(image.shape)
    if center is None:
        center = ((x.max() - x.min()) / 2.0, (y.max() - y.min()) / 2.0)   
    # radialne razdalje
    r = np.hypot(x - center[0], y - center[1])   
    if max_radius is None:
        max_radius = int(np.min([center[0], center[1], image.shape[1] - center[0], image.shape[0] - center[1]]))    
        if max_radius < 1:
            raise ValueError("center lies on or outside the image border; pass max_radius explicitly.")
    r_int = r.astype(int)
    radial_sum = np.zeros(max_radius)
    radial_count = np.zeros(max_radius)
    
    for rad in range(max_radius):
        mask = r_int == rad
        if np.any(mask):
            radial_sum[rad] = np.sum(image[mask])
            radial_count[rad] = np.sum(mask)
    
    # average intensity per radius
    radial_profile = np.zeros(max_radius)
    valid = radial_count > 0
    radial_profile[valid] = radial_sum[valid] / radial_count[valid]
    
    radii = np.arange(max_radius)
    return radial_profile, radii    

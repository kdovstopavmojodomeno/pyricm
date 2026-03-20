import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates
from skimage.draw import line as bresenham_line

from ricm.processing.background import normalize_

def profile_with_line(image1,image2,image3=None,point1=None,point2=None,
                      normalize=False,show=True,
                      labels=("image1","image2","image3"),
                      mode="interpolated",n_samples=48):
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
    """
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

    if mode.lower()=="bresenham":                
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
        order =0 if mode.lower()== "nearest" else 1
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

def azimuthal_average(image, center=None, max_radius=None):
#Function from https://github.com/ddaniel331/Calib_RICM/blob/main/Analyze_lens.ipynb
#Caclculate average intensity of pixels at each radius; Function output is 1d array of average intensities and 1d array of length in pixels 
    y, x = np.indices(image.shape)
    if center is None:
        center = np.array([(x.max() - x.min()) / 2.0, (y.max() - y.min()) / 2.0])   
    # radialne razdalje
    r = np.hypot(x - center[0], y - center[1])   
    if max_radius is None:
        max_radius = int(np.min([center[0], center[1], image.shape[1] - center[0], image.shape[0] - center[1]]))    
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

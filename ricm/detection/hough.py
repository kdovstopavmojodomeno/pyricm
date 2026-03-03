import numpy as np
import cv2
from PyQt6 import QtWidgets, QtCore
import pyqtgraph as pg


def find_fringe_center_hough(
        img8u,
        min_radius,
        max_radius,
        approx_center=None,
        search_center_radius=60,
        use_annulus_mask=True,
        dp=1.0,
        canny_high=20,
        acc_thresh=4,
        min_dist_frac=0.08,
        blur_ksize=5,
        mask=None,
        return_overlay=False):
    """
    Estimate the center of a concentric fringe patter using a Hough cicle search (OpenCV's Hough circle detector).
    The search is restricted to an annulus around an approximate center.

    Parameters
    ----------
    img8u: array_like
        2D uint8 grayscale image
    min_radius: int or float 
        Minimum circle radius in px
    max_radius: int or float
        Maximum circle radius in px
    approx_center: tuple of float, optional
        Aproximate center (x,y) 
    search_center_radius: int or float, optional, default=60
        Acceptance radisu in px around the approximate center. Circles with centers within this radius are accepted
    use_annulus_mask: bool, optional, default=True
        If true an annulus mask is applied to the image before circle detection
        to restrict the search to an annulus around the approximate center.
        The inner and outer radius of the annulus are defined by min_radius and max_radius plus/minus search_center_radius
    dp: float, optional, default=1.0
        Inverse ratio of the accumulator resolution to image resolution
    canny_high: int, optional, default=20
        High threshold for internal Canny edge detector
    acc_thresh: int, optional, default=4
        Accumulator threshold for circle centers. Lower valu yields more detections
    min_dist_frac: float, optional, default=0.08
        Min. distance between detected circle centers
    blur_ksize: int, optional, default=5
        Gassuan blur with kernel size (k,k)
    return_overlay: bool, optional, default=False
        If True return a visualization image showing search region in detected circles

    Returns
    -------
    center: tuple of float
        Estimated center (cx,cy) in px coordinates
    circles: ndarray or None
        Array of accepted circles with shape (N,3) and columns (x,y,radius)
    overlay: ndarray or None
        If return_overlay=True visualize image with search region and detected circles

    """
    
    gray=img8u
    if blur_ksize and blur_ksize>0:
        k=int(blur_ksize)|1
        gray=cv2.GaussianBlur(gray,(k,k),0)

    if approx_center is None:
        approx_center=select_center(img8u)

    ax,ay=approx_center    

    h,w=gray.shape
    min_dist=max(1,int(min(h,w)*float(min_dist_frac)))
    
    masked=gray
    if use_annulus_mask:
        inner_r=max(0,float(min_radius)-float(search_center_radius))
        outer_r=float(max_radius)+float(search_center_radius)
        m=annulus_mask(gray.shape,(ax,ay),inner_r, outer_r)
        masked=(gray*m).astype(np.uint8)
   
    circles=cv2.HoughCircles(
        masked, cv2.HOUGH_GRADIENT,dp=dp,minDist=min_dist,param1=canny_high,param2=acc_thresh,minRadius=int(min_radius),maxRadius=int(max_radius))
    overlay = None
    accepted=[]
    rejected=[]
    if circles is not None:
        circles=np.squeeze(circles,axis=0)
        circles=np.atleast_2d(circles).astype(np.float32)
        for (x,y,r) in circles:
            if np.hypot(x-ax,y-ay)<= float(search_center_radius):
                accepted.append((x,y,r))
            else:
                rejected.append((x,y,r))
    if accepted:
        xs=np.array([c[0]for c in accepted],dtype=np.float64)
        ys=np.array([c[1]for c in accepted],dtype=np.float64)
        cx=float(np.median(xs))
        cy=float(np.median(ys))
    else:
        cx,cy=float(ax),float(ay)
    if return_overlay:
        overlay=cv2.cvtColor(img8u,cv2.COLOR_GRAY2BGR)
        if use_annulus_mask:
            inner_r=max(0,float(min_radius)-float(search_center_radius))
            outer_r=float(max_radius)+float(search_center_radius)
            cv2.circle(overlay, (int(round(ax)),int(round(ay))),int(round(inner_r)),(80,80,80),1,lineType=cv2.LINE_AA)
            cv2.circle(overlay, (int(round(ax)),int(round(ay))),int(round(outer_r)),(80,80,80),1,lineType=cv2.LINE_AA)
        cv2.circle(overlay,(int(round(ax)),int(round(ay))),int(round(search_center_radius)),(0,255,255),1,lineType=cv2.LINE_AA)
        cv2.drawMarker(overlay,(int(round(ax)),int(round(ay))),(0,255,255),cv2.MARKER_CROSS,15,2)
        
        for (x,y,r) in rejected:
            cv2.circle(overlay,(int(round(x)),int(round(y))),int(round(r)),(120,120,120),1)
        for (x,y,r) in accepted:
            cv2.circle(overlay,(int(round(x)),int(round(y))),int(round(r)),(0,180,0),1)
            cv2.circle(overlay,(int(round(x)),int(round(y))),2,(0,180,0),-1)

        cv2.circle(overlay,(int(round(cx)),int(round(cy))),4,(0,0,255),-1)
    return (cx,cy),(np.array(accepted) if accepted else None), overlay

def select_center(img8u,win_name="Click approx center; 'c' to confirm, 'r' reset, ESC cancel", scale_to=900):

    """
    Interactively select an approximate center point used for fringe center estimation.
    A Qt dialog displayed showin image. User left-clicks to place a marker, confirms with "c",
    clears selection with "R" and can cancel with "ESC".

    Parameters
    ----------
    img8u: array_like
        2D imagearray in uint8 format
    win_name: str, optional
        Window title for selection dialog
    scale_to: int, optional
        Max size in px of the displayed image

    Returns
    -------
    center: tuple of float or None
        Selected point (cx,cy) in px coordinates

    """

    app = QtWidgets.QApplication.instance()
    if app is None:
        app=QtWidgets.QApplication([])

    h,w = img8u.shape[:2]
    scale=min(1.0, float(scale_to)/max(h,w))
    disp=cv2.resize(img8u,(int(round(w*scale)),int(round(h*scale)))) if scale != 1.0 else img8u.copy()
    dialog = QtWidgets.QDialog()
    dialog.setWindowTitle(win_name)
    layout=QtWidgets.QVBoxLayout(dialog)

    label=QtWidgets.QLabel("Left-click to choose center, press 'c' to confirm or ESC to cancel")
    layout.addWidget(label)

    view=pg.GraphicsLayoutWidget()
    layout.addWidget(view)
    vb=view.addViewBox()
    vb.setAspectLocked(True)

    image_item=pg.ImageItem(disp.T)
    vb.addItem(image_item)

    picked={"point":None}
    markers=[]

    
    def mouse_clicked(event):
        if not event.double():
            position=event.scenePos()
            vert_position=vb.mapSceneToView(position)
            x,y=vert_position.x(), vert_position.y()
            if 0<=x<disp.shape[1] and 0<=y<disp.shape[0]:
                picked["point"]=(x,y)
                for m in markers:
                    vb.removeItem(m)
                markers.clear()
                marker=pg.ScatterPlotItem([x],[y],symbol='x',size=15,pen="k",brush="y")
                vb.addItem(marker)
                markers.append(marker)
    view.scene().sigMouseClicked.connect(mouse_clicked)
    confirmed={"OK": False}

    def key_pressed(event):
        if event.key()==QtCore.Qt.Key.Key_Escape:
            dialog.reject()
        elif event.key()==QtCore.Qt.Key.Key_C:
            if picked["point"] is not None:
                confirmed["OK"]=True
                dialog.accept()
        elif event.key()==QtCore.Qt.Key.Key_R:
            picked["point"]=None
            for m in markers:
                vb.removeItem(m)
            markers.clear()
    
    dialog.keyPressEvent=key_pressed
    dialog.resize(900,900)
    result=dialog.exec()
    if result != QtWidgets.QDialog.DialogCode.Accepted or not confirmed["OK"] or picked["point"] is None:
        return None
    cx_display,cy_display=picked["point"]
    cx=cx_display/scale
    cy=cy_display/scale
    return float(cx),float(cy)

def annulus_mask(shape,center, inner_r,outer_r):
    h,w=shape[:2]
    Y,X=np.ogrid[:h,:w]
    cx,cy=center
    dist2=(X-cx)**2+(Y-cy)**2
    mask=(dist2>= inner_r**2)&(dist2<=outer_r**2)
    return mask.astype(np.uint8)


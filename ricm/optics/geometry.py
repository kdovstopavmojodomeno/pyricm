import numpy as np

def lense_height(r,R,h0):
    r=np.asarray(r,dtype=float)
    return h0+R-np.sqrt(R**2-r**2)

def lense_height_px(r_px,R,h0,scale_um_per_px):
    scale_m_per_px=float(scale_um_per_px)*1e-6
    r_m=r_px*scale_m_per_px
    return lense_height(r_m,R,h0)
import numpy as np

def I_func_basic(h, wavelength, n=1.4,phi=np.pi):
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
    """
    return (np.cos(4*np.pi*n*h/wavelength + phi) + 1)/2 

def I_func_corrected(h, wavelength, n=1.4,phi=np.pi,INA=0.4):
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
    """
    #INA=0.4#0.8#0.8#0.4
    k=2*np.pi/wavelength
    alfa=np.arcsin(INA/n)
    yval=2*k*h*np.sin(alfa/2)**2
      
    return 0.5 * (1 +  np.sin(yval)/yval*np.cos((4 * np.pi * n * h*(1-np.sin(alfa/2)**2)) / wavelength+phi))


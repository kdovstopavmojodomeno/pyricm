from ricm.optics.intensity import I_func_basic, I_func_corrected


def residual_for_leastsq_2wavelengths_basic(h, I1_exp, I2_exp, w1, w2):
    """
    Residuals for lest-squares fit of height using two wavelength for basic model.
    Computes residuals between experimental intensities and modeled intensities
    from basic intensity function at two wavelengths.

    Parameters
    ----------
    h: array_like
        Optimization variabe. Only the first element is used as scalar height.
    I1_exp, I2_exp: float or array_like
        Experimental intensity at wavelngths w1 and w2
    w1, w2: float
        Wavelengths

    Returns
    -------
    residuals: list
        List of residuals for the two wavelengths
    """
    h0 = h[0]
    return [
        I_func_basic(h0, w1) - I1_exp,
        I_func_basic(h0, w2) - I2_exp,
    ]
def residual_for_least_squares_2wavelengths_basic(h, I1_exp, I2_exp,w1, w2):   
    """
    Alias for residual_for_leastsq_2wavelengths_basic.

    Parameters
    ----------
    h: array_like
        Optimization variabe. Only the first element is used as scalar height.
    I1_exp, I2_exp: float or array_like
        Experimental intensity at wavelngths w1 and w2
    w1, w2: float
        Wavelengths
    
    Returns
    -------
    residuals: list
        List of residuals for the two wavelengths
    """
    return residual_for_leastsq_2wavelengths_basic(h, I1_exp, I2_exp, w1, w2)

def residual_for_leastsq_2wavelengths_corrected(h, I1_exp, I2_exp, w1, w2):
    """
    Residuals for least squares fit of height using two wavelength for INA corrected model.
    Computes residuals between experimental intesnities and modeled intensities from
    corrected intensity function at two wavelengths.

    Parameters
    ----------
    h: array_like
        Optimization variabe. Only the first element is used as scalar height.
    I1_exp, I2_exp: float or array_like
        Experimental intensity at wavelngths w1 and w2
    w1, w2: float
        Wavelengths
    
    Returns
    -------
    residuals: list
        List of residuals for the two wavelengths
    """
    h0 = h[0]
    return [
        I_func_corrected(h0, w1) - I1_exp,
        I_func_corrected(h0, w2) - I2_exp,
    ]
def residual_for_least_squares_2wavelengths_corrected(h, I1_exp, I2_exp, w1, w2):
    """
    Alias for residual_for_leastsq_2wavelengths_corrected.

    Parameters
    ----------
    h: array_like
        Optimization variabe. Only the first element is used as scalar height.
    I1_exp, I2_exp: float or array_like
        Experimental intensity at wavelngths w1 and w2
    w1, w2: float
        Wavelengths
    
    Returns
    -------
    residuals: list
        List of residuals for the two wavelengths
    """
    return residual_for_leastsq_2wavelengths_corrected(h, I1_exp, I2_exp, w1, w2)


def residual_for_leastsq_3wavelengths_basic(h, I1_exp, I2_exp,I3_exp, w1, w2,w3):
    """
    Residuals for least squares fit of height using three wavelength for basic model.
    Computes residuals between experimental intensities and modeled intensities
    from basic intensity function at three wavelengths.

    Parameters
    ----------
    h: array_like
        Optimization variabe. Only the first element is used as scalar height.
    I1_exp, I2_exp,I3_exp: float or array_like
        Experimental intensity at wavelngths w1, w2 and w3
    w1, w2,w3: float
        Wavelengths

    Returns
    -------
    residuals: list
        List of residuals for the three wavelengths
    """

    h0 = h[0]
    return [
        I_func_basic(h0, w1) - I1_exp,
        I_func_basic(h0, w2) - I2_exp,
        I_func_basic(h0, w3) - I3_exp
    ]
def residual_for_least_squares_3wavelengths_basic(h, I1_exp, I2_exp,I3_exp, w1, w2,w3):
    """
    Alias for residual_for_leastsq_3wavelengths_basic.

    Parameters
    ----------
    h: array_like
        Optimization variabe. Only the first element is used as scalar height.
    I1_exp, I2_exp,I3_exp: float or array_like
        Experimental intensity at wavelngths w1, w2 and w3
    w1, w2,w3: float
        Wavelengths

    Returns
    -------
    residuals: list
        List of residuals for the three wavelengths

    """
    return residual_for_leastsq_3wavelengths_basic(h, I1_exp, I2_exp,I3_exp, w1, w2,w3)


def residual_for_leastsq_3wavelengths_corrected(h, I1_exp, I2_exp,I3_exp, w1, w2,w3):
    """
    Residuals for least squares fit of height using three wavelength for INA corrected model.
    Computes residuals between experimental intensities and modeled intensities
    from INA corrected intensity function at three wavelengths.

    Parameters
    ----------
    h: array_like
        Optimization variabe. Only the first element is used as scalar height.
    I1_exp, I2_exp,I3_exp: float or array_like
        Experimental intensity at wavelngths w1, w2 and w3
    w1, w2,w3: float
        Wavelengths

    Returns
    -------
    residuals: list
        List of residuals for the three wavelengths
    """
    h0 = h[0]
    return [
        I_func_corrected(h0, w1) - I1_exp,
        I_func_corrected(h0, w2) - I2_exp,
        I_func_corrected(h0, w3) - I3_exp
    ]
def residual_for_least_squares_3wavelengths_corrected(h, I1_exp, I2_exp,I3_exp, w1, w2,w3):
    """
    Alias for residual_for_leastsq_3wavelengths_corrected.

    Parameters
    ----------
    h: array_like
        Optimization variabe. Only the first element is used as scalar height.
    I1_exp, I2_exp,I3_exp: float or array_like
        Experimental intensity at wavelngths w1, w2 and w3
    w1, w2,w3: float
        Wavelengths

    Returns
    -------
    residuals: list
        List of residuals for the three wavelengths

    """
    return residual_for_leastsq_3wavelengths_corrected(h, I1_exp, I2_exp,I3_exp, w1, w2,w3)

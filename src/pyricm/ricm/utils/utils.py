from __future__ import annotations

from typing import Any, Optional

from pyricm.ricm.utils.validation import check_int, check_real


#wavelength in nm to meters
def wavelength_meters(text: str) -> Optional[float]:
    """
    Convert a wavelength typed in nm to meters.

    Returns
    -------
    float or None
        Positive finite wavelength in meters; None if text is empty,
        nonnumeric, non-finite or non-positive.

    Raises
    ------
    TypeError
        If text is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}.")
    text=text.strip()
    if not text:
        return None 
    try:
        nm=check_real(float(text), "wavelength", positive=True)
        return nm*1e-9
    except ValueError:
        return None

    
def wavelength_from_name(name_string: str, wavelength1: Optional[float], wavelength2: Optional[float],
                         wavelength3: Optional[float]) -> Optional[float]:
    """
    Wavelength of the image with the given one-based name ("1", "2" or "3"); None for unknown names.

    Raises
    ------
    TypeError
        If name_string is not a string.
    """
    if not isinstance(name_string, str):
        raise TypeError(f"name_string must be a string, got {type(name_string).__name__}.")
    wavelength = {"1": wavelength1, "2": wavelength2, "3": wavelength3}.get(name_string)
    return None if wavelength is None else check_real(wavelength, "wavelength", positive=True)

def index_wavelength(ui: Any, idx: int) -> str:
    """
    Text of the wavelength line edit (lineEdit4-6) belonging to the zero-based image index idx.

    Raises
    ------
    TypeError
        If idx is not an integer.
    """
    check_int(idx, "idx")
    names={0: "lineEdit4", 1: "lineEdit5", 2: "lineEdit6"}
    widget=getattr(ui,names.get(idx,""),None)
    return widget.text().strip() if widget else ""

def change_analysis_scale_value(value: float) -> float:
    """
    Convert a scale from um/px to m/px.

    Raises
    ------
    TypeError
        If value is not a number.
    ValueError
        If value is not finite or is not positive.
    """
    return check_real(value, "value", positive=True)*1e-6 #um to m

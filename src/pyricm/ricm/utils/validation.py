"""Input checks shared by the public functions; they raise TypeError or ValueError with a readable message."""
from __future__ import annotations

from typing import Any, Iterable, Optional, Tuple

import numpy as np


def check_image(img: Any, name: str, *, ndim: Tuple[int, ...] = (2, 3),
                dtypes: Optional[Iterable[Any]] = None) -> np.ndarray:
    """
    Check that img is a non-empty NumPy image array.

    Raises
    ------
    ValueError
        If img is None, empty, has an unsupported number of dimensions or dtype, or contains NaN/inf.
    TypeError
        If img is not a NumPy array of real numeric or boolean values.
    """
    if img is None:
        raise ValueError(f"{name} is missing (None); make sure the image was loaded.")
    if not isinstance(img, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(img).__name__}.")
    if img.size == 0:
        raise ValueError(f"{name} is empty.")
    if img.ndim not in ndim:
        raise ValueError(f"{name} must have {' or '.join(map(str, ndim))} dimensions, got shape {img.shape}.")
    if img.dtype.kind not in "buif":
        raise TypeError(f"{name} must contain real numeric values, got dtype {img.dtype}.")
    if not np.all(np.isfinite(img)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    if dtypes is not None:
        allowed = [np.dtype(d) for d in dtypes]
        if img.dtype not in allowed:
            names = ", ".join(str(d) for d in allowed)
            raise ValueError(f"{name} must have dtype {names}, got {img.dtype}.")
    return img


def check_array(value: Any, name: str, *, ndim: Optional[int] = None, min_size: int = 1,
                finite: bool = False) -> np.ndarray:
    """
    Convert value to a float array and check its shape.

    Raises
    ------
    ValueError
        If value is None, too small, has the wrong number of dimensions or contains NaN/inf (when finite=True).
    TypeError
        If value cannot be converted to an array of numbers.
    """
    if value is None:
        raise ValueError(f"{name} is missing (None).")
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be array_like of numbers, got {type(value).__name__}.") from exc
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional, got shape {arr.shape}.")
    if arr.size < min_size:
        raise ValueError(f"{name} must contain at least {min_size} value(s), got {arr.size}.")
    if finite and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    return arr


def check_real(value: Any, name: str, *, positive: bool = False, nonnegative: bool = False,
               minimum: Optional[float] = None, maximum: Optional[float] = None) -> float:
    """
    Check that value is a finite real number and return it as float.

    Raises
    ------
    TypeError
        If value is not a number.
    ValueError
        If value is NaN/inf or violates the requested limits.
    """
    if isinstance(value, (bool, str, bytes)) or value is None:
        raise TypeError(f"{name} must be a number, got {type(value).__name__}.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a number, got {type(value).__name__}.") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number}.")
    if positive and number <= 0:
        raise ValueError(f"{name} must be > 0, got {number}.")
    if nonnegative and number < 0:
        raise ValueError(f"{name} must be >= 0, got {number}.")
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {number}.")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {number}.")
    return number


def check_int(value: Any, name: str, *, minimum: Optional[int] = None, maximum: Optional[int] = None) -> int:
    """
    Check that value is an integer (bool is rejected) and return it as int.

    Raises
    ------
    TypeError
        If value is not an integer.
    ValueError
        If value violates the requested limits.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    number = int(value)
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {number}.")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {number}.")
    return number


def check_bool(value: Any, name: str) -> bool:
    """Return a boolean flag, rejecting non-boolean values with TypeError."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a boolean, got {type(value).__name__}.")
    return bool(value)


def check_choice(value: Any, name: str, choices: Iterable[str]) -> str:
    """
    Check that value is one of the allowed strings.

    Raises
    ------
    TypeError
        If value is not a string.
    ValueError
        If value is not in choices.
    """
    options = tuple(choices)
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string, got {type(value).__name__}.")
    if value not in options:
        raise ValueError(f"{name} must be one of {', '.join(repr(c) for c in options)}, got {value!r}.")
    return value


def check_point(value: Any, name: str) -> Tuple[float, float]:
    """
    Check that value is an (x, y) pair of finite numbers.

    Raises
    ------
    ValueError
        If value is None, does not have two elements or is not finite.
    TypeError
        If value cannot be converted to numbers.
    """
    arr = check_array(value, name, finite=True)
    if arr.shape != (2,):
        raise ValueError(f"{name} must be an (x, y) pair, got shape {arr.shape}.")
    return float(arr[0]), float(arr[1])

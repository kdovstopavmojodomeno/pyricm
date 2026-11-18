import pytest

from pyricm.ricm.fitting.height import fit_height
from pyricm.ricm.optics.intensity import I_func_basic, I_func_corrected

W1, W2 = 530e-9, 617e-9


def test_basic_model_recovers_height():
    h_true = 120e-9
    I1 = I_func_basic(h_true, W1)
    I2 = I_func_basic(h_true, W2)
    h, result = fit_height(I1, I2, W1, W2, model="basic", h0=100e-9)
    assert h == pytest.approx(h_true, rel=1e-3)
    assert result.success


def test_corrected_model_uses_ina():
    h_true = 150e-9
    I1 = I_func_corrected(h_true, W1, INA=0.8)
    I2 = I_func_corrected(h_true, W2, INA=0.8)
    h, _ = fit_height(I1, I2, W1, W2, INA=0.8, model="corrected", h0=140e-9)
    assert h == pytest.approx(h_true, rel=1e-3)


def test_phase_shift_is_forwarded():
    h_true = 80e-9
    I1 = I_func_basic(h_true, W1, phi=0.0)
    I2 = I_func_basic(h_true, W2, phi=0.0)
    h, _ = fit_height(I1, I2, W1, W2, phi=0.0, h0=70e-9)
    assert h == pytest.approx(h_true, rel=1e-3)


def test_start_outside_bounds_is_clipped():
    h, _ = fit_height(0.5, 0.5, W1, W2, h0=0.0, bounds=(10e-9, 1e-6))
    assert 10e-9 <= h <= 1e-6


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        fit_height(0.5, 0.5, W1, W2, model="other")

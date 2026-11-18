import numpy as np
import pytest

from pyricm.ricm.fitting.height import fit_height
from pyricm.ricm.optics.geometry import lense_height, lense_height_px
from pyricm.ricm.optics.intensity import I_func_basic, I_func_corrected
from pyricm.ricm.optics.residuals import (
    residual_for_least_squares_2wavelengths_basic,
    residual_for_leastsq_2wavelengths_basic,
    residual_for_leastsq_2wavelengths_corrected,
    residual_for_leastsq_3wavelengths_basic,
)

W1, W2, W3 = 530e-9, 617e-9, 455e-9


class TestIntensity:
    def test_basic_is_normalized(self):
        h = np.linspace(0, 1e-6, 200)
        intensity = I_func_basic(h, W1)
        assert intensity.min() >= 0.0 and intensity.max() <= 1.0

    def test_basic_is_periodic_in_half_wavelength_in_medium(self):
        n = 1.4
        period = W1 / (2 * n)
        assert I_func_basic(100e-9, W1, n=n) == pytest.approx(I_func_basic(100e-9 + period, W1, n=n))

    def test_basic_phase_pi_gives_dark_at_zero_height(self):
        assert I_func_basic(0.0, W1, phi=np.pi) == pytest.approx(0.0, abs=1e-12)

    def test_corrected_reduces_to_basic_for_small_ina(self):
        h = 100e-9
        assert I_func_corrected(h, W1, INA=1e-6) == pytest.approx(I_func_basic(h, W1), rel=1e-6)

    @pytest.mark.parametrize("phi", [0.0, np.pi, 0.7])
    def test_corrected_zero_height_has_continuous_limit(self, phi):
        with np.errstate(all="raise"):
            assert I_func_corrected(0.0, W1, phi=phi) == pytest.approx(I_func_basic(0.0, W1, phi=phi))

    def test_corrected_zero_ina_matches_basic_including_zero_height(self):
        heights = np.array([0.0, 1e-12, 100e-9, 1e-6])
        with np.errstate(all="raise"):
            assert I_func_corrected(heights, W1, INA=0.0) == pytest.approx(I_func_basic(heights, W1))

    def test_corrected_preserves_formula_away_from_zero(self):
        heights = np.array([10e-9, 100e-9, 1e-6])
        n, ina, phi = 1.4, 0.4, np.pi
        alpha = np.arcsin(ina / n)
        y = 4 * np.pi * heights / W1 * np.sin(alpha / 2)**2
        expected = 0.5 * (1 + np.sin(y) / y * np.cos(4 * np.pi * n * heights *
                                                    (1 - np.sin(alpha / 2)**2) / W1 + phi))
        assert I_func_corrected(heights, W1, n=n, INA=ina, phi=phi) == pytest.approx(expected)

    @pytest.mark.parametrize("model", [I_func_basic, I_func_corrected])
    @pytest.mark.parametrize("name", ["h", "wavelength", "phi"])
    @pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
    def test_nonfinite_optical_arguments_raise(self, model, name, bad_value):
        args = {"h": 1e-7, "wavelength": W1, "phi": np.pi}
        args[name] = bad_value
        with pytest.raises(ValueError, match=name):
            model(**args)

    @pytest.mark.parametrize("model", [I_func_basic, I_func_corrected])
    def test_nonnumeric_phase_raises_readable_error(self, model):
        with pytest.raises(TypeError, match="phi"):
            model(1e-7, W1, phi="bad")

    @pytest.mark.parametrize("wavelength", [0.0, -1e-9])
    def test_non_positive_wavelength_raises(self, wavelength):
        with pytest.raises(ValueError, match="wavelength"):
            I_func_basic(1e-7, wavelength)

    def test_non_numeric_wavelength_raises(self):
        with pytest.raises(TypeError):
            I_func_basic(1e-7, "green")

    def test_ina_larger_than_n_raises(self):
        with pytest.raises(ValueError, match="INA"):
            I_func_corrected(1e-7, W1, n=1.4, INA=2.0)


class TestFitHeight:
    def test_recovers_height_basic(self):
        h_true = 120e-9
        h, result = fit_height(I_func_basic(h_true, W1), I_func_basic(h_true, W2), W1, W2, h0=100e-9)
        assert h == pytest.approx(h_true, rel=1e-3)
        assert result.success

    def test_lower_bound_gives_monotonic_branch(self):
        h_true = 300e-9
        I1, I2 = I_func_basic(h_true, W1), I_func_basic(h_true, W2)
        h, _ = fit_height(I1, I2, W1, W2, h0=h_true * 0.9, bounds=(250e-9, 1e-6))
        assert h >= 250e-9

    @pytest.mark.parametrize("kwargs, error", [
        ({"model": "other"}, ValueError),
        ({"w1": -1.0}, ValueError),
        ({"n": 0.0}, ValueError),
        ({"bounds": (1.0, 0.0)}, ValueError),
        ({"bounds": (0.0,)}, ValueError),
        ({"bounds": (1e-7, 1e-7)}, ValueError),
        ({"bounds": (np.inf, np.inf)}, ValueError),
        ({"model": "corrected", "INA": 5.0}, ValueError),
        ({"I1": "dark"}, TypeError),
        ({"h0": None}, TypeError),
        ({"I2": float("nan")}, ValueError),
    ])
    def test_invalid_input_raises_readable_error(self, kwargs, error):
        args = {"I1": 0.5, "I2": 0.5, "w1": W1, "w2": W2}
        args.update(kwargs)
        with pytest.raises(error):
            fit_height(**args)


class TestResiduals:
    def test_zero_at_true_height(self):
        h = 150e-9
        res = residual_for_leastsq_2wavelengths_basic([h], I_func_basic(h, W1), I_func_basic(h, W2), W1, W2)
        assert res == pytest.approx([0.0, 0.0], abs=1e-12)

    def test_corrected_zero_at_true_height(self):
        h = 150e-9
        res = residual_for_leastsq_2wavelengths_corrected(
            [h], I_func_corrected(h, W1), I_func_corrected(h, W2), W1, W2)
        assert res == pytest.approx([0.0, 0.0], abs=1e-12)

    def test_three_wavelengths(self):
        h = 90e-9
        intensities = [I_func_basic(h, w) for w in (W1, W2, W3)]
        res = residual_for_leastsq_3wavelengths_basic([h], *intensities, W1, W2, W3)
        assert len(res) == 3
        assert res == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)

    def test_alias_matches(self):
        args = ([1e-7], 0.3, 0.6, W1, W2)
        assert (residual_for_least_squares_2wavelengths_basic(*args)
                == residual_for_leastsq_2wavelengths_basic(*args))

    def test_empty_height_raises(self):
        with pytest.raises(ValueError, match="h"):
            residual_for_leastsq_2wavelengths_basic([], 0.3, 0.6, W1, W2)

    def test_nonfinite_measured_intensity_raises(self):
        with pytest.raises(ValueError, match="I1_exp"):
            residual_for_leastsq_2wavelengths_basic([1e-7], np.nan, 0.6, W1, W2)


class TestGeometry:
    def test_apex_height(self):
        assert lense_height(0.0, 0.01, 5e-9) == pytest.approx(5e-9)

    def test_sag_matches_parabolic_approximation(self):
        R, r = 0.0129, 1e-4
        assert lense_height(r, R, 0.0) == pytest.approx(r**2 / (2 * R), rel=1e-4)

    def test_outside_sphere_is_nan(self):
        assert np.isnan(lense_height(0.02, 0.01, 0.0))

    def test_px_version_converts_units(self):
        r_px, scale = 100, 0.5
        assert lense_height_px(r_px, 0.01, 0.0, scale) == pytest.approx(lense_height(r_px * scale * 1e-6, 0.01, 0.0))

    @pytest.mark.parametrize("radius", [0.0, -0.01])
    def test_non_positive_radius_raises(self, radius):
        with pytest.raises(ValueError, match="R"):
            lense_height(1e-4, radius, 0.0)

    def test_non_positive_scale_raises(self):
        with pytest.raises(ValueError, match="scale"):
            lense_height_px(10, 0.01, 0.0, 0.0)

    @pytest.mark.parametrize("radius", [np.nan, np.inf])
    def test_nonfinite_radial_position_raises(self, radius):
        with pytest.raises(ValueError, match="r"):
            lense_height(radius, 0.01, 0.0)

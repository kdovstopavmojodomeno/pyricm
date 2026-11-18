import numpy as np
import pytest

from pyricm.ricm.detection.hough import annulus_mask, find_fringe_center_hough
from pyricm.ricm.processing.background import (
    image_processing,
    normalize,
    parabolic_background_substraction,
)
from pyricm.ricm.processing.profile import azimuthal_average, profile_with_line
from pyricm.ricm.processing.signal import normalize_signal, process_signal_auto
from pyricm.ricm.utils.utils import wavelength_from_name, wavelength_meters


class TestBackground:
    def test_removes_parabolic_background(self):
        y, x = np.mgrid[0:60, 0:80]
        background = 1e-3 * x**2 + 2e-3 * y**2 + 0.1 * x
        corrected = parabolic_background_substraction(background)
        assert np.ptp(corrected) < 1e-6

    def test_normalize_ignores_zero_pixels(self):
        img = np.array([[0, 2], [4, 6]], dtype=float)
        out = normalize(img)
        assert out[0, 0] == 0 and out[1, 1] == 1 and out[0, 1] == 0

    def test_normalize_all_zero_raises(self):
        with pytest.raises(ValueError, match="positive"):
            normalize(np.zeros((3, 3)))

    @pytest.mark.parametrize("image", [np.ones((2, 2)), np.array([[0.0, 2.0], [2.0, 0.0]])])
    def test_normalize_constant_positive_pixels_raises(self, image):
        with pytest.raises(ValueError, match="constant positive"):
            normalize(image)

    @pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
    def test_background_rejects_nonfinite_pixels(self, bad_value):
        image = np.ones((3, 3))
        image[1, 1] = bad_value
        with pytest.raises(ValueError, match="gray.*NaN or infinite"):
            parabolic_background_substraction(image)
        with pytest.raises(ValueError, match="image.*NaN or infinite"):
            normalize(image)

    def test_image_processing_rejects_unsupported_color_dtype(self):
        with pytest.raises(ValueError, match="dtype"):
            image_processing(np.ones((3, 3, 3), dtype=np.float64))

    def test_normalize_rejects_nonnumeric_pixels(self):
        with pytest.raises(TypeError, match="real numeric"):
            normalize(np.array([["bright", "dark"]]))

    def test_image_processing_range(self):
        rng = np.random.default_rng(1)
        out = image_processing(rng.random((40, 40)) + 1)
        assert out.max() <= 1.0 and out.min() >= 0.0

    @pytest.mark.parametrize("bad, error", [(None, ValueError), ([[1, 2], [3, 4]], TypeError),
                                            (np.zeros((4, 4, 2)), ValueError)])
    def test_image_processing_invalid(self, bad, error):
        with pytest.raises(error):
            image_processing(bad)


class TestSignal:
    def test_normalize_signal(self):
        out = normalize_signal([2.0, 4.0, 6.0])
        assert out == pytest.approx([0.0, 0.5, 1.0])

    def test_constant_signal_raises(self):
        with pytest.raises(ValueError, match="constant"):
            normalize_signal([1.0, 1.0, 1.0])

    def test_process_signal_auto_finds_extrema(self):
        x = np.linspace(0, 4 * np.pi, 400)
        out, peaks, valleys = process_signal_auto(0.3 + 0.2 * np.sin(x))
        assert len(peaks) >= 2 and len(valleys) >= 2
        assert out.min() >= 0.0 and out.max() <= 1.0

    @pytest.mark.parametrize("bad", [None, [1.0], np.zeros((3, 3)), [1.0, np.nan, 2.0]])
    def test_process_signal_auto_invalid(self, bad):
        with pytest.raises(ValueError):
            process_signal_auto(bad)


class TestProfiles:
    @pytest.fixture()
    def ramp(self):
        return np.tile(np.arange(50, dtype=float), (50, 1))

    def test_horizontal_line_follows_ramp(self, ramp):
        out, x = profile_with_line(ramp, ramp, point1=(0, 10), point2=(49, 10), show=False, n_samples=50)
        assert out["p1"] == pytest.approx(np.arange(50), abs=1e-6)
        assert x[-1] == pytest.approx(49)
        assert "p3" not in out

    def test_three_images_and_bresenham(self, ramp):
        out, _ = profile_with_line(ramp, ramp, ramp, point1=(0, 5), point2=(40, 5), show=False, mode="bresenham")
        assert set(out) == {"p1", "p2", "p3"}

    @pytest.mark.parametrize("kwargs, error", [
        ({"point1": None}, ValueError),
        ({"point2": (1,)}, ValueError),
        ({"point2": (0, 10)}, ValueError),
        ({"n_samples": 1}, ValueError),
        ({"n_samples": 2.5}, TypeError),
        ({"mode": None}, TypeError),
        ({"mode": "typo"}, ValueError),
        ({"show": "yes"}, TypeError),
        ({"normalize": 1}, TypeError),
    ])
    def test_invalid_arguments(self, ramp, kwargs, error):
        args = {"point1": (0, 10), "point2": (49, 10), "show": False}
        args.update(kwargs)
        with pytest.raises(error):
            profile_with_line(ramp, ramp, **args)

    def test_missing_image_raises(self, ramp):
        with pytest.raises(ValueError, match="image2"):
            profile_with_line(ramp, None, point1=(0, 0), point2=(5, 5), show=False)

    @pytest.mark.parametrize("mode", ["bresenham", "nearest", "interpolated"])
    @pytest.mark.parametrize("endpoint", [(-1, 10), (50, 10), (10, -1), (10, 50)])
    def test_outside_endpoint_raises(self, ramp, mode, endpoint):
        with pytest.raises(ValueError, match="point2.*inside image1"):
            profile_with_line(ramp, ramp, point1=(0, 0), point2=endpoint, mode=mode, show=False)

    def test_endpoint_must_fit_every_image(self, ramp):
        with pytest.raises(ValueError, match="point2.*inside image2"):
            profile_with_line(ramp, ramp[:10, :10], point1=(0, 0), point2=(20, 20), show=False)

    def test_profile_mode_is_case_insensitive(self, ramp):
        out, _ = profile_with_line(ramp, ramp, point1=(0, 0), point2=(49, 0),
                                   mode="BRESENHAM", show=False)
        assert out["p1"] == pytest.approx(np.arange(50))

    def test_plot_labels_must_cover_images(self, ramp):
        with pytest.raises(ValueError, match="labels"):
            profile_with_line(ramp, ramp, point1=(0, 0), point2=(5, 5), labels=("one",))

    def test_azimuthal_average_of_radial_image(self):
        y, x = np.indices((101, 101))
        r = np.hypot(x - 50, y - 50)
        profile, radii = azimuthal_average(r, center=(50, 50), max_radius=40)
        assert len(profile) == len(radii) == 40
        assert profile[10] == pytest.approx(10.5, abs=0.5)

    @pytest.mark.parametrize("kwargs", [{"max_radius": 0}, {"center": (1, 2, 3)}])
    def test_azimuthal_average_invalid(self, kwargs):
        with pytest.raises(ValueError):
            azimuthal_average(np.zeros((10, 10)), **kwargs)


class TestDetection:
    def test_annulus_mask(self):
        mask = annulus_mask((21, 21), (10, 10), 3, 6)
        assert mask[10, 10] == 0 and mask[10, 15] == 1 and mask[0, 0] == 0

    def test_annulus_mask_radii_order(self):
        with pytest.raises(ValueError):
            annulus_mask((20, 20), (10, 10), 6, 3)

    def test_annulus_mask_rejects_fractional_shape(self):
        with pytest.raises(ValueError, match="positive integer"):
            annulus_mask((20.5, 20), (10, 10), 3, 6)

    def test_hough_rejects_bad_input(self):
        img = np.zeros((50, 50), dtype=np.uint8)
        with pytest.raises(ValueError, match="uint8"):
            find_fringe_center_hough(img.astype(float), 5, 20, approx_center=(25, 25))
        with pytest.raises(ValueError, match="min_radius"):
            find_fringe_center_hough(img, 30, 20, approx_center=(25, 25))
        with pytest.raises(ValueError, match="missing"):
            find_fringe_center_hough(None, 5, 20, approx_center=(25, 25))

    def test_hough_falls_back_to_approx_center_on_blank_image(self):
        img = np.zeros((60, 60), dtype=np.uint8)
        center, circles, overlay = find_fringe_center_hough(img, 5, 20, approx_center=(30, 31))
        assert center == (30.0, 31.0) and circles is None and overlay is None


class TestUtils:
    @pytest.mark.parametrize("text, expected", [("532", 532e-9), (" 455 ", 455e-9), ("", None), ("abc", None),
                                                ("nan", None), ("inf", None), ("-1", None), ("0", None)])
    def test_wavelength_meters(self, text, expected):
        assert wavelength_meters(text) == pytest.approx(expected) if expected else wavelength_meters(text) is None

    def test_wavelength_meters_type(self):
        with pytest.raises(TypeError):
            wavelength_meters(532)

    def test_wavelength_from_name(self):
        assert wavelength_from_name("2", 1.0, 2.0, 3.0) == 2.0
        assert wavelength_from_name("9", 1.0, 2.0, 3.0) is None

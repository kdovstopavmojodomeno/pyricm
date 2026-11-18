import cv2
import numpy as np
import pytest

from pyricm.ricm.alignment.sift import alignment, prepare_inputs, warp_from_text


@pytest.fixture(scope="module")
def texture():
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 256, (400, 400), dtype=np.uint8)
    return cv2.GaussianBlur(noise, (0, 0), 3)


def _shift(img, dx, dy):
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, matrix, (img.shape[1], img.shape[0]))


class TestAlignment:
    def test_recovers_translation(self, texture):
        shifted = _shift(texture, 12, -7)
        aligned, homography = alignment(shifted, texture)
        assert aligned.shape == texture.shape
        assert homography.shape == (3, 3)
        # undoing the shift (+12, -7 -> -12, +7) maps content back; compare the interior
        assert homography[0, 2] == pytest.approx(-12, abs=1.0)
        assert homography[1, 2] == pytest.approx(7, abs=1.0)
        inner = (slice(30, -30), slice(30, -30))
        error = np.abs(aligned[inner].astype(float) - texture[inner].astype(float)).mean()
        assert error < 10

    def test_accepts_color_and_uint16(self, texture):
        color = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
        aligned, _ = alignment(_shift(color, 5, 5), color)
        assert aligned.shape == color.shape
        wide = texture.astype(np.uint16) * 256
        aligned16, _ = alignment(_shift(wide, 5, 5), wide)
        assert aligned16.dtype == np.uint16

    def test_missing_image_raises_value_error(self, texture):
        with pytest.raises(ValueError, match="image1"):
            alignment(None, texture)
        with pytest.raises(ValueError, match="image2"):
            alignment(texture, None)

    def test_wrong_type_raises_type_error(self, texture):
        with pytest.raises(TypeError, match="numpy"):
            alignment("image.tif", texture)

    def test_float_image_raises(self, texture):
        with pytest.raises(ValueError, match="dtype"):
            alignment(texture.astype(np.float32), texture)

    def test_empty_image_raises(self, texture):
        with pytest.raises(ValueError, match="empty"):
            alignment(np.empty((0, 0), dtype=np.uint8), texture)

    def test_featureless_image_raises(self, texture):
        flat = np.full_like(texture, 128)
        with pytest.raises(ValueError):
            alignment(flat, texture)

    @pytest.mark.parametrize("kwargs", [
        {"ransac_confidence": 1.5},
        {"ransac_reprojThreshold": 0.0},
        {"clahe_grid": (0, 8)},
        {"clahe_grid": (4.5, 8)},
        {"sift_nOctaveLayers": 0},
        {"sift_sigma": -1.0},
    ])
    def test_bad_parameters_raise(self, texture, kwargs):
        with pytest.raises(ValueError):
            alignment(texture, texture, **kwargs)

    def test_non_integer_feature_count_raises(self, texture):
        with pytest.raises(TypeError):
            alignment(texture, texture, sift_nfeatures=10.5)

    @pytest.mark.parametrize("kwargs", [{"matcher_crossCheck": "yes"}, {"match_sort": 1}, {"warp_flags": None}])
    def test_invalid_flag_type_raises(self, texture, kwargs):
        with pytest.raises(TypeError):
            alignment(texture, texture, **kwargs)


class TestPrepareInputs:
    def test_selects_by_index(self):
        a, b, c = np.zeros((2, 2)), np.ones((2, 2)), np.full((2, 2), 2.0)
        img_from, img_to, name_from, name_to = prepare_inputs(a, b, c, 0, 2)
        assert img_from is a and img_to is c
        assert (name_from, name_to) == ("1", "3")

    def test_missing_third_image_is_returned_as_none(self):
        _, img_to, _, name_to = prepare_inputs(np.zeros((2, 2)), np.ones((2, 2)), None, 0, 2)
        assert img_to is None and name_to == "3"

    @pytest.mark.parametrize("from_index, to_index", [(3, 0), (0, -1)])
    def test_index_out_of_range_raises(self, from_index, to_index):
        with pytest.raises(ValueError):
            prepare_inputs(None, None, None, from_index, to_index)

    def test_non_integer_index_raises(self):
        with pytest.raises(TypeError):
            prepare_inputs(None, None, None, "1", 0)


class TestWarpFromText:
    @pytest.mark.parametrize("text, flag", [
        ("INTER_NEAREST", cv2.INTER_NEAREST),
        ("INTER_LINEAR", cv2.INTER_LINEAR),
        ("INTER_CUBIC", cv2.INTER_CUBIC),
        ("INTER_LANCZOS4", cv2.INTER_LANCZOS4),
        ("unknown", cv2.INTER_CUBIC),
    ])
    def test_mapping(self, text, flag):
        assert warp_from_text(text) == flag

    def test_non_string_raises(self):
        with pytest.raises(TypeError):
            warp_from_text(None)

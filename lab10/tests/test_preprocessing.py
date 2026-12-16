import numpy as np
import pytest

from src.preprocessing import validate_and_preprocess


def test_valid_uint8_scale():
    img = np.full((28, 28), 255.0).tolist()
    out = validate_and_preprocess(img)
    assert out.shape == (1, 1, 28, 28)
    assert out.dtype == np.float32
    expected = (1.0 - 0.2860) / 0.3530
    assert np.allclose(out, expected, atol=1e-4)


def test_invalid_shape_raises():
    img = np.zeros((14, 14)).tolist()
    with pytest.raises(ValueError, match="Expected shape"):
        validate_and_preprocess(img)


def test_out_of_range_raises():
    img = np.full((28, 28), 300.0).tolist()
    with pytest.raises(ValueError, match="out of valid range"):
        validate_and_preprocess(img)
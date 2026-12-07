"""Test đọc ảnh PNG/JPG và DICOM, cùng chuyển sang tensor."""
import io

import numpy as np
import pytest
from PIL import Image

from core import preprocessing as pp


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def test_load_png_returns_grayscale():
    arr = (np.random.rand(64, 48, 3) * 255).astype(np.uint8)
    img = pp.load_image(_png_bytes(arr), "x.png")
    assert img.mode == "L"
    assert img.size == (48, 64)  # PIL size = (width, height)


def test_load_raster_bad_bytes_raises():
    with pytest.raises(pp.ImageLoadError):
        pp.load_image(b"not an image", "broken.png")


def test_normalize_dicom_min_max_and_slope():
    """RescaleSlope/Intercept phải được áp trước min-max."""
    class FakeDS(dict):
        def __init__(self, arr, **tags):
            super().__init__(**tags)
            self._arr = arr

        @property
        def pixel_array(self):
            return self._arr

    arr = np.array([[0, 50], [100, 200]], dtype=np.uint16)
    ds = FakeDS(arr, RescaleSlope=2, RescaleIntercept=10,
                PhotometricInterpretation="MONOCHROME2")
    out = pp.normalize_dicom_pixels(ds)
    assert out.dtype == np.uint8
    assert out.min() == 0 and out.max() == 255
    # pixel nhỏ nhất -> 0, lớn nhất -> 255 sau min-max (slope không đổi thứ tự)
    assert out[0, 0] == 0 and out[1, 1] == 255


def test_normalize_dicom_monochrome1_inverts():
    class FakeDS(dict):
        def __init__(self, arr, **tags):
            super().__init__(**tags)
            self._arr = arr

        @property
        def pixel_array(self):
            return self._arr

    arr = np.array([[0, 255]], dtype=np.uint16)
    mono2 = pp.normalize_dicom_pixels(FakeDS(arr, PhotometricInterpretation="MONOCHROME2"))
    mono1 = pp.normalize_dicom_pixels(FakeDS(arr, PhotometricInterpretation="MONOCHROME1"))
    # MONOCHROME1 đảo sáng/tối so với MONOCHROME2
    assert mono2[0, 0] == 0 and mono2[0, 1] == 255
    assert mono1[0, 0] == 255 and mono1[0, 1] == 0


def test_normalize_dicom_flat_image():
    class FakeDS(dict):
        @property
        def pixel_array(self):
            return np.full((4, 4), 7, dtype=np.uint16)

    out = pp.normalize_dicom_pixels(FakeDS())
    assert out.shape == (4, 4)
    assert (out == 0).all()


def test_to_tensor_shape_and_values():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    arr = (np.random.rand(100, 120) * 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L")
    t = pp.to_tensor(img)
    assert tuple(t.shape) == (1, 3, 224, 224)
    assert not torch.isnan(t).any()
    # sau Normalize, giá trị không bị kẹt ở 0
    assert float(t.std()) > 0

"""Tiền xử lý ảnh đầu vào cho web app.

Hỗ trợ PNG/JPG và DICOM. Với DICOM, tái lập CHÍNH XÁC hàm `normalize_pixels`
trong `preprocessing/preprocess_rsna_kaggle.py` (bước tạo PNG lúc train) để
ảnh upload có cùng phân phối pixel như dữ liệu huấn luyện.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image

from . import config


class ImageLoadError(Exception):
    """Lỗi khi đọc/giải mã ảnh đầu vào."""


def normalize_dicom_pixels(ds) -> np.ndarray:
    """Chuyển pixel DICOM -> ảnh grayscale uint8 [0,255].

    Tái lập CHÍNH XÁC `normalize_pixels()` trong
    preprocessing/preprocess_rsna_kaggle.py (hàm tạo ra processed_rsna_kaggle):
    1. pixel_array -> float32
    2. áp RescaleSlope / RescaleIntercept: arr = arr * slope + intercept
    3. min-max về [0,255]: (arr-min)/(max-min)*255; nếu phẳng -> zeros
    4. MONOCHROME1 -> đảo màu: arr = 255.0 - arr
    5. clip [0,255] + uint8

    Lưu ý: KHÔNG resize ở đây (resize xảy ra trong to_tensor qua
    transforms.Resize). File PNG trong processed_rsna_kaggle đã được
    resize 224x224 bằng Image.BILINEAR trước khi lưu; torchvision
    Resize cũng dùng BILINEAR nên hai pipeline nhất quán.
    """
    arr = ds.pixel_array.astype(np.float32)

    slope = float(ds.get("RescaleSlope", 1) or 1)
    intercept = float(ds.get("RescaleIntercept", 0) or 0)
    arr = arr * slope + intercept

    min_value = float(np.min(arr))
    max_value = float(np.max(arr))
    if max_value > min_value:
        arr = (arr - min_value) / (max_value - min_value) * 255.0
    else:
        arr = np.zeros_like(arr)

    if str(ds.get("PhotometricInterpretation", "")) == "MONOCHROME1":
        arr = 255.0 - arr

    arr = np.clip(arr, 0, 255)
    return arr.astype(np.uint8)


def _load_dicom(data: bytes) -> Image.Image:
    try:
        import pydicom
    except ImportError as exc:  # pragma: no cover - môi trường luôn có pydicom
        raise ImageLoadError("Thiếu thư viện pydicom để đọc file DICOM.") from exc
    try:
        ds = pydicom.dcmread(io.BytesIO(data), force=True)
        pixels = normalize_dicom_pixels(ds)
    except Exception as exc:
        raise ImageLoadError(
            "Không đọc được file DICOM (thiếu PixelData hoặc định dạng không hỗ trợ)."
        ) from exc
    # Trả về mode "L" (grayscale 1 kênh). to_tensor() sẽ chạy Grayscale(3)
    # để ra 3 kênh giống nhau — nhất quán với PNG RGB được lưu lúc train
    # (R=G=B nên convert("L") trong notebook cũng ra đúng giá trị pixel gốc).
    return Image.fromarray(pixels, mode="L")


def _load_raster(data: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(data)) as img:
            return img.convert("L")
    except Exception as exc:
        raise ImageLoadError("Không đọc được ảnh PNG/JPG.") from exc


def load_image(data: bytes, filename: str) -> Image.Image:
    """Đọc bytes ảnh -> PIL.Image mode 'L'. Phân loại theo đuôi file.

    Args:
        data: nội dung file dạng bytes.
        filename: tên file (để lấy đuôi .png/.jpg/.dcm...).
    """
    ext = Path(filename).suffix.lower()
    if ext in config.DICOM_EXTENSIONS:
        return _load_dicom(data)
    if ext in config.IMAGE_EXTENSIONS:
        return _load_raster(data)
    # Không rõ đuôi: thử DICOM trước (một số .dcm không có đuôi), rồi tới raster.
    try:
        return _load_dicom(data)
    except ImageLoadError:
        return _load_raster(data)


def load_image_path(path: str | Path) -> Image.Image:
    """Tiện ích đọc ảnh từ đường dẫn (dùng cho test/demo)."""
    path = Path(path)
    return load_image(path.read_bytes(), path.name)


def to_tensor(pil_image: Image.Image):
    """PIL.Image -> tensor (1,3,224,224) đã chuẩn hóa ImageNet.

    Dùng đúng eval_transform của notebook:
    Grayscale(3) -> Resize(224) -> ToTensor -> Normalize(mean,std).
    Import torch/torchvision cục bộ để module này import được cả khi chưa cài torch
    (cho phép test nhánh đọc ảnh độc lập).
    """
    from torchvision import transforms

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.NORM_MEAN, std=config.NORM_STD),
    ])
    return transform(pil_image).unsqueeze(0)

"""Test sinh CAM: shape, khoảng giá trị, target cố định lớp 1."""
import numpy as np
import pytest

from core import config
from core import cam as cam_module
from core import model_loader as ml


@pytest.fixture(scope="module")
def model():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    if not config.MODEL_PATH.exists():
        pytest.skip("Chưa có checkpoint trong webapp/model/")
    m, _ = ml.load_model(config.MODEL_PATH, device="cpu")
    return m


def test_compute_cams_shape_range(model):
    import torch
    x = torch.rand(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    cams = cam_module.compute_cams(model, x)
    assert set(cams) == set(config.CAM_METHODS)
    for name, cam in cams.items():
        assert cam.shape == (config.IMAGE_SIZE, config.IMAGE_SIZE), name
        assert np.isfinite(cam).all(), name
        assert cam.min() >= 0.0 and cam.max() <= 1.0 + 1e-6, name


def test_hottest_point_in_bounds(model):
    import torch
    x = torch.rand(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    cams = cam_module.compute_cams(model, x, names=["LayerCAM_L4"])
    px, py = cam_module.hottest_point(cams["LayerCAM_L4"])
    assert 0 <= px < config.IMAGE_SIZE
    assert 0 <= py < config.IMAGE_SIZE


def test_cam_default_target_is_positive_class(model):
    """Mặc định compute_cams dùng POSITIVE_CLASS (lớp 1 = Pneumonia).

    Kiểm tra:
    - Gọi không truyền target_class cho ra kết quả giống target_class=POSITIVE_CLASS.
    - CAM cho lớp 1 khác CAM cho lớp 0 (hai lớp cho gradient khác nhau).

    Lưu ý: hàm compute_cams vẫn nhận target_class tuỳ ý qua tham số;
    inference.py luôn gọi với mặc định (POSITIVE_CLASS) để đảm bảo
    heatmap luôn giải thích cho lớp Pneumonia bất kể dự đoán.
    """
    import torch
    x = torch.rand(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    cam_default = cam_module.compute_cams(model, x, names=["GradCAM_L4"])["GradCAM_L4"]
    cam_pos = cam_module.compute_cams(model, x, names=["GradCAM_L4"],
                                      target_class=config.POSITIVE_CLASS)["GradCAM_L4"]
    cam_neg = cam_module.compute_cams(model, x, names=["GradCAM_L4"],
                                      target_class=0)["GradCAM_L4"]
    # Mặc định phải cho kết quả giống POSITIVE_CLASS.
    assert np.allclose(cam_default, cam_pos), \
        "Mặc định compute_cams phải tính cho POSITIVE_CLASS"
    # CAM lớp 1 và lớp 0 phải khác nhau (gradient khác nhau).
    assert not np.allclose(cam_pos, cam_neg), \
        "CAM cho lớp 1 và lớp 0 phải khác nhau"


def test_overlay_cam_output(model):
    from PIL import Image
    cam = np.zeros((config.IMAGE_SIZE, config.IMAGE_SIZE), dtype=np.float32)
    cam[100:120, 100:120] = 1.0
    gray = Image.fromarray((np.random.rand(256, 256) * 255).astype(np.uint8), mode="L")
    out = cam_module.overlay_cam(gray, cam)
    assert out.mode == "RGB"
    assert out.size == (config.IMAGE_SIZE, config.IMAGE_SIZE)

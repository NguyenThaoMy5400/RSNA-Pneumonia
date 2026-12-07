"""Test nạp mô hình từ checkpoint thật."""
import pytest

from core import config
from core import model_loader as ml


def test_build_model_fc_two_outputs():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    model = ml.build_model()
    assert model.fc[1].out_features == 2


def test_load_real_checkpoint_forward():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    if not config.MODEL_PATH.exists():
        pytest.skip("Chưa có checkpoint trong webapp/model/")
    model, info = ml.load_model(config.MODEL_PATH, device="cpu")
    x = torch.zeros(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    with torch.no_grad():
        logits = model(x)
    assert tuple(logits.shape) == (1, 2)
    assert "class_names" in info

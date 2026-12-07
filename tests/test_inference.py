"""Test hàm predict: xác suất hợp lệ và nhãn đổi theo ngưỡng."""
import numpy as np
import pytest
from PIL import Image

from core import config
from core import inference
from core import model_loader as ml


@pytest.fixture(scope="module")
def model():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    if not config.MODEL_PATH.exists():
        pytest.skip("Chưa có checkpoint trong webapp/model/")
    m, _ = ml.load_model(config.MODEL_PATH, device="cpu")
    return m


def test_predict_probs_sum_to_one(model, sample_image):
    res = inference.predict(model, sample_image, threshold=0.5)
    assert abs(res["prob_pneumonia"] + res["prob_normal"] - 1.0) < 1e-4
    assert set(res["cams"]) == set(config.CAM_METHODS)


def test_label_follows_threshold(model):
    """Nhãn phải khớp chính xác với so sánh prob >= threshold.

    Kiểm tra:
    1. Ảnh mẫu thật (sample_pneumonia.png) có P(Pneumonia) cao -> Pneumonia ở ngưỡng 0.5.
    2. Ảnh mẫu thật (sample_normal.png) có P(Pneumonia) thấp -> Normal ở ngưỡng 0.5.
    3. Với ảnh Pneumonia, hạ ngưỡng xuống THRESHOLD_MIN không đổi nhãn (vẫn Pneumonia).
    4. Tính đúng đắn boundary: nhãn đổi chính xác tại ngưỡng bằng prob
       (prob >= thr -> Pneumonia; prob > thr nhưng dùng > thay >= sẽ fail ở case này).
    """
    pytest.importorskip("torch")
    # Dùng ảnh mẫu thật thay vì ảnh ngẫu nhiên để prob nằm ở vùng ý nghĩa.
    sample_pneu = config.SAMPLE_DIR / "sample_pneumonia.png"
    sample_norm = config.SAMPLE_DIR / "sample_normal.png"
    if not sample_pneu.exists() or not sample_norm.exists():
        pytest.skip("Chưa có ảnh mẫu trong webapp/assets/sample/")

    from core.preprocessing import load_image_path
    img_pneu = load_image_path(sample_pneu)
    img_norm = load_image_path(sample_norm)

    res_pneu = inference.predict(model, img_pneu, threshold=0.5)
    res_norm = inference.predict(model, img_norm, threshold=0.5)

    # Xác nhận ảnh mẫu cho xác suất đúng hướng.
    assert res_pneu["prob_pneumonia"] > res_norm["prob_pneumonia"], \
        "Ảnh Pneumonia phải có P(Pneumonia) cao hơn ảnh Normal"
    assert res_pneu["prob_pneumonia"] > 0.5, \
        "sample_pneumonia.png phải cho P(Pneumonia) > 0.5"
    assert res_norm["prob_pneumonia"] < 0.5, \
        "sample_normal.png phải cho P(Pneumonia) < 0.5"

    # Kiểm tra nhãn khớp dự đoán.
    assert res_pneu["label_id"] == 1, "Ảnh Pneumonia phải dự đoán lớp 1 ở ngưỡng 0.5"
    assert res_norm["label_id"] == 0, "Ảnh Normal phải dự đoán lớp 0 ở ngưỡng 0.5"

    # Tổng xác suất = 1.
    assert abs(res_pneu["prob_pneumonia"] + res_pneu["prob_normal"] - 1.0) < 1e-4
    assert abs(res_norm["prob_pneumonia"] + res_norm["prob_normal"] - 1.0) < 1e-4

    # Hạ ngưỡng xuống THRESHOLD_MIN không đổi nhãn Pneumonia thành Normal.
    res_low = inference.predict(model, img_pneu, threshold=config.THRESHOLD_MIN)
    assert res_low["label_id"] == 1, \
        "Pneumonia vẫn là Pneumonia khi hạ ngưỡng xuống THRESHOLD_MIN"

    # Kiểm tra boundary chính xác: đặt ngưỡng = prob, phải cho nhãn Pneumonia (>=).
    # Nếu code dùng > thay vì >=, test này sẽ fail.
    exact_thr = res_pneu["prob_pneumonia"]
    res_exact = inference.predict(model, img_pneu, threshold=exact_thr)
    assert res_exact["label_id"] == 1, \
        "prob_pneumonia >= threshold phải cho nhãn Pneumonia (kiểm tra dấu >=, không phải >)"

    # Đặt ngưỡng vừa trên prob một chút -> Normal.
    over_thr = min(res_pneu["prob_pneumonia"] + 1e-4, 1.0)
    res_over = inference.predict(model, img_pneu, threshold=over_thr)
    assert res_over["label_id"] == 0, \
        "prob_pneumonia < threshold phải cho nhãn Normal"

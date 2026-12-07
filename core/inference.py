"""Suy luận tổng hợp: xác suất + nhãn theo ngưỡng + bản đồ CAM."""
from __future__ import annotations

from PIL import Image

from . import config
from . import cam as cam_module
from .preprocessing import to_tensor


def predict(model, pil_image: Image.Image, threshold: float = config.DEFAULT_THRESHOLD,
            cam_names=None, device: str = "cpu") -> dict:
    """Chạy phân loại + sinh CAM cho một ảnh.

    Args:
        model: ResNet18 đã eval.
        pil_image: ảnh PIL (mode bất kỳ, sẽ được chuyển trong to_tensor).
        threshold: ngưỡng quyết định cho P(Pneumonia). Nhãn = Pneumonia nếu >= threshold.
        cam_names: danh sách CAM cần tính; None = tất cả trong config.CAM_METHODS.

    Returns:
        dict gồm prob_pneumonia, prob_normal, label, label_id, threshold,
        cams {name: ndarray}, hottest {name: (x,y)}.
    """
    import torch

    dev = torch.device(device)
    x = to_tensor(pil_image).to(dev)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()

    prob_normal = float(probs[0])
    prob_pneumonia = float(probs[config.POSITIVE_CLASS])
    label_id = config.POSITIVE_CLASS if prob_pneumonia >= threshold else 0

    cams = cam_module.compute_cams(model, x, names=cam_names)
    hottest = {name: cam_module.hottest_point(c) for name, c in cams.items()}

    return {
        "prob_pneumonia": prob_pneumonia,
        "prob_normal": prob_normal,
        "label_id": label_id,
        "label": config.CLASS_NAMES[label_id],
        "threshold": float(threshold),
        "cams": cams,
        "hottest": hottest,
    }

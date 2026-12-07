"""Sinh bản đồ CAM (LayerCAM_L4, GradCAM_L4) và tiện ích overlay.

CAM LUÔN được tính cho lớp POSITIVE_CLASS (Pneumonia / Lung Opacity),
bất kể mô hình dự đoán lớp nào. Công thức port từ notebook v5.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from . import config


def _raw_cam(method: str, act, grad):
    """act, grad: (B,C,h,w) -> CAM thô sau ReLU, shape (B,1,h,w)."""
    import torch.nn.functional as F

    if method == "gradcam":
        w = grad.mean(dim=(2, 3), keepdim=True)
        cam = (w * act).sum(dim=1, keepdim=True)
    elif method == "layercam":
        cam = (F.relu(grad) * act).sum(dim=1, keepdim=True)
    else:
        raise ValueError(f"Phương pháp CAM không hỗ trợ: {method}")
    return F.relu(cam)


def _upsample_minmax(cam, size):
    """Interpolate về `size` rồi min-max [0,1] theo từng ảnh."""
    import torch
    import torch.nn.functional as F

    cam = F.interpolate(cam, size=size, mode="bilinear", align_corners=False)[:, 0]
    flat = cam.flatten(1)
    mn = flat.min(1)[0].view(-1, 1, 1)
    mx = flat.max(1)[0].view(-1, 1, 1)
    rng = mx - mn
    return torch.where(rng > 1e-8, (cam - mn) / rng.clamp(min=1e-8), torch.zeros_like(cam))


def compute_cams(model, x, names=None, target_class: int = config.POSITIVE_CLASS):
    """Tính các CAM trong `names` bằng MỘT forward + MỘT autograd.grad.

    Args:
        model: ResNet18 đã eval.
        x: tensor (1,3,H,W) đã chuẩn hóa, cùng device với model.
        names: danh sách khóa trong config.CAM_METHODS; None = tất cả.
        target_class: lớp cần giải thích. MẶC ĐỊNH = POSITIVE_CLASS (Pneumonia),
            KHÔNG dùng argmax — heatmap luôn trả lời "vùng nào giống Pneumonia".

    Returns:
        dict {name: ndarray (H,W) float32 trong [0,1]}.
    """
    import torch

    names = list(names) if names is not None else list(config.CAM_METHODS)
    layers = sorted({config.CAM_METHODS[n]["layer"] for n in names})

    model.eval()
    store, handles = {}, []
    for ln in layers:
        handles.append(
            model.get_submodule(ln).register_forward_hook(
                lambda m, i, o, ln=ln: store.__setitem__(ln, o)
            )
        )
    try:
        with torch.enable_grad():
            logits = model(x.detach())
            score = logits[:, target_class].sum()
            grads = torch.autograd.grad(score, [store[ln] for ln in layers])
    finally:
        for h in handles:
            h.remove()

    acts = {ln: store[ln].detach() for ln in layers}
    grads = {ln: g.detach() for ln, g in zip(layers, grads)}

    out = {}
    for n in names:
        spec = config.CAM_METHODS[n]
        raw = _raw_cam(spec["method"], acts[spec["layer"]], grads[spec["layer"]])
        cam = _upsample_minmax(raw, x.shape[-2:])
        out[n] = cam[0].cpu().numpy().astype(np.float32)
    return out


def hottest_point(cam: np.ndarray):
    """Trả về (x, y) của pixel CAM lớn nhất."""
    y, x = np.unravel_index(int(np.argmax(cam)), cam.shape)
    return int(x), int(y)


def _jet(cam: np.ndarray) -> np.ndarray:
    """Áp colormap 'jet' thủ công (không phụ thuộc matplotlib) -> RGB float [0,1]."""
    c = np.clip(cam, 0.0, 1.0)
    # Xấp xỉ jet: 4 đoạn tuyến tính.
    r = np.clip(1.5 - np.abs(4.0 * c - 3.0), 0, 1)
    g = np.clip(1.5 - np.abs(4.0 * c - 2.0), 0, 1)
    b = np.clip(1.5 - np.abs(4.0 * c - 1.0), 0, 1)
    return np.stack([r, g, b], axis=-1)


def overlay_cam(pil_image: Image.Image, cam: np.ndarray, alpha: float = 0.4) -> Image.Image:
    """Overlay heatmap lên ảnh xám. Trả về PIL RGB cùng kích thước CAM.

    gray resize về kích thước cam; blend = (1-alpha)*gray + alpha*jet(cam).
    """
    h, w = cam.shape
    gray = pil_image.convert("L").resize((w, h))
    gray_arr = np.asarray(gray, dtype=np.float32) / 255.0
    gray_rgb = np.stack([gray_arr] * 3, axis=-1)
    heat = _jet(cam)
    blended = np.clip((1.0 - alpha) * gray_rgb + alpha * heat, 0, 1)
    return Image.fromarray((blended * 255).astype(np.uint8), mode="RGB")

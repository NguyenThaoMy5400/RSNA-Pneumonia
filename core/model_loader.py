"""Nạp mô hình ResNet18 đã huấn luyện (khớp kiến trúc checkpoint v5)."""
from __future__ import annotations

from pathlib import Path

from . import config


def build_model(num_classes: int = config.NUM_CLASSES, pretrained: bool = False):
    """ResNet18 với FC = Sequential(Dropout(0.3), Linear(512, num_classes)).

    Khớp đúng kiến trúc trong notebook để nạp được state_dict.
    pretrained=False vì ta nạp trọng số từ checkpoint, không cần tải ImageNet.
    """
    import torch.nn as nn
    from torchvision import models

    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Sequential(nn.Dropout(p=0.3),
                             nn.Linear(model.fc.in_features, num_classes))
    return model


def load_checkpoint(path, device):
    """torch.load tương thích nhiều phiên bản (weights_only khi có)."""
    import torch
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def load_model(path: str | Path = config.MODEL_PATH, device: str = "cpu"):
    """Nạp mô hình sẵn sàng suy luận (eval mode).

    Returns:
        (model, info) với info gồm epoch, class_names đọc từ checkpoint.
    """
    import torch

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {path}")

    dev = torch.device(device)
    ckpt = load_checkpoint(path, dev)
    model = build_model()
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(dev).eval()

    info = {
        "epoch": ckpt.get("epoch"),
        "class_names": ckpt.get("class_names", config.CLASS_NAMES),
        "device": str(dev),
    }
    return model, info

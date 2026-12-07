"""Hằng số cấu hình cho web app, khớp chính xác với notebook huấn luyện (v5).

Mọi giá trị ở đây phải trùng với cấu hình lúc train để suy luận và heatmap
khớp với kết quả đã phân tích trong xai_v5.
"""
from pathlib import Path

# ---- Tiền xử lý (giống eval_transform của notebook) ----
IMAGE_SIZE = 224
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

# ---- Nhãn ----
CLASS_NAMES = {0: "Normal", 1: "Pneumonia"}
NUM_CLASSES = 2
POSITIVE_CLASS = 1  # Lung Opacity / Pneumonia. CAM luôn giải thích cho lớp này.

# ---- Ngưỡng quyết định ----
# Mặc định 0.5; cho phép hạ xuống 0.14 (sens_target trên Validation) để giảm bỏ sót.
DEFAULT_THRESHOLD = 0.50
THRESHOLD_MIN = 0.14
THRESHOLD_MAX = 0.50
THRESHOLD_STEP = 0.01

# ---- CAM ----
CAM_TARGET_LAYER = "layer4.1"
CAM_METHODS = {
    "LayerCAM_L4": {"method": "layercam", "layer": "layer4.1",
                    "label": "LayerCAM (layer4) — khuyến nghị"},
    "GradCAM_L4": {"method": "gradcam", "layer": "layer4.1",
                   "label": "Grad-CAM (layer4) — đối chiếu"},
}
DEFAULT_CAM = "LayerCAM_L4"

# ---- Đường dẫn ----
WEBAPP_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = WEBAPP_DIR / "model" / "resnet18_improved_best.pth"
ASSETS_DIR = WEBAPP_DIR / "assets"
SAMPLE_DIR = ASSETS_DIR / "sample"

# ---- Định dạng ảnh chấp nhận ----
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
DICOM_EXTENSIONS = {".dcm", ".dicom"}

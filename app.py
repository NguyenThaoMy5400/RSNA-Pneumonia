"""Web app Streamlit: phân loại Normal/Pneumonia + giải thích bằng CAM.

Chạy:  streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

# Cho phép import package `core` khi chạy `streamlit run app.py`.
WEBAPP_DIR = Path(__file__).resolve().parent
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from core import config
from core import inference
from core import model_loader
from core.preprocessing import ImageLoadError, load_image

st.set_page_config(page_title="Chẩn đoán viêm phổi X-quang + XAI",
                   page_icon="🫁", layout="wide")


@st.cache_resource(show_spinner="Đang nạp mô hình...")
def get_model():
    model, info = model_loader.load_model(config.MODEL_PATH, device="cpu")
    return model, info


def mark_hottest(img: Image.Image, point, radius: int = 7) -> Image.Image:
    """Vẽ ngôi sao/điểm trắng viền đen tại pixel CAM lớn nhất."""
    out = img.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    x, y = point
    draw.ellipse([x - radius, y - radius, x + radius, y + radius],
                 fill=(255, 255, 255), outline=(0, 0, 0), width=2)
    draw.line([x - radius, y, x + radius, y], fill=(0, 0, 0), width=1)
    draw.line([x, y - radius, x, y + radius], fill=(0, 0, 0), width=1)
    return out


def cam_panel(col, name: str, pil_gray: Image.Image, cam: np.ndarray, point):
    from core.cam import overlay_cam
    overlay = overlay_cam(pil_gray, cam)
    overlay = mark_hottest(overlay, point)
    col.image(overlay, caption=config.CAM_METHODS[name]["label"], use_container_width=True)


# ----------------------------------------------------------------- Sidebar
st.sidebar.title("⚙️ Tùy chọn")
threshold = st.sidebar.slider(
    "Ngưỡng quyết định P(Pneumonia)",
    min_value=config.THRESHOLD_MIN, max_value=config.THRESHOLD_MAX,
    value=config.DEFAULT_THRESHOLD, step=config.THRESHOLD_STEP,
    help=("Nhãn = Pneumonia nếu P(Pneumonia) ≥ ngưỡng. "
          "Hạ ngưỡng (vd 0.14) để tăng độ nhạy, giảm bỏ sót bệnh (đổi lại tăng báo nhầm)."),
)
show_gradcam = st.sidebar.toggle(
    "So sánh thêm Grad-CAM (layer4)", value=True,
    help="Hiển thị Grad-CAM cạnh LayerCAM để đối chiếu.",
)
st.sidebar.markdown("---")
try:
    _, info = get_model()
    st.sidebar.caption(f"Mô hình: ResNet18 • epoch {info['epoch']} • CPU")
except Exception as exc:  # pragma: no cover
    st.sidebar.error(f"Không nạp được mô hình: {exc}")

# ----------------------------------------------------------------- Header
st.title("🫁 Hỗ trợ chẩn đoán viêm phổi trên X-quang")
st.caption("ResNet18 (nhị phân: Normal / Pneumonia) kèm bản đồ giải thích LayerCAM / Grad-CAM. "
           "Heatmap luôn giải thích cho lớp **Pneumonia** bất kể dự đoán.")

uploaded = st.file_uploader(
    "Tải lên ảnh X-quang ngực (PNG, JPG hoặc DICOM .dcm)",
    type=["png", "jpg", "jpeg", "dcm", "dicom"],
)

# Ảnh mẫu sẵn có để demo nhanh.
samples = {}
if config.SAMPLE_DIR.exists():
    for p in sorted(config.SAMPLE_DIR.glob("*.png")):
        samples[p.name] = p
sample_choice = None
if samples:
    cols_s = st.columns([2, 1])
    sample_choice = cols_s[0].selectbox(
        "…hoặc dùng ảnh mẫu", ["(không dùng)"] + list(samples), index=0)
    if sample_choice == "(không dùng)":
        sample_choice = None

if uploaded is None and sample_choice is None:
    st.info("Hãy tải lên một ảnh hoặc chọn ảnh mẫu để bắt đầu. "
            "Ảnh DICOM sẽ được chuẩn hóa pixel giống dữ liệu huấn luyện.")
    st.stop()

# ----------------------------------------------------------------- Đọc ảnh
try:
    if uploaded is not None:
        pil_gray = load_image(uploaded.getvalue(), uploaded.name)
        display_name = uploaded.name
    else:
        p = samples[sample_choice]
        pil_gray = load_image(p.read_bytes(), p.name)
        display_name = p.name
except ImageLoadError as exc:
    st.error(f"Lỗi đọc ảnh: {exc}")
    st.stop()

model, _ = get_model()

with st.spinner("Đang phân tích ảnh..."):
    result = inference.predict(model, pil_gray, threshold=threshold, device="cpu")

p_pneu = result["prob_pneumonia"]
is_pneu = result["label_id"] == config.POSITIVE_CLASS

# ----------------------------------------------------------------- Kết quả
left, right = st.columns([1, 1])
with left:
    st.subheader("Ảnh đầu vào")
    st.image(pil_gray, use_container_width=True, caption=display_name)

with right:
    st.subheader("Kết quả phân loại")
    if is_pneu:
        st.markdown(f"### :red[● PNEUMONIA]")
    else:
        st.markdown(f"### :green[● NORMAL]")
    st.metric("P(Pneumonia)", f"{p_pneu*100:.1f}%")
    st.progress(min(max(p_pneu, 0.0), 1.0))
    st.caption(f"Ngưỡng hiện tại: {threshold:.2f}  •  P(Normal): {result['prob_normal']*100:.1f}%")
    if is_pneu:
        st.caption("Nhãn **Pneumonia** vì P(Pneumonia) ≥ ngưỡng.")
    else:
        st.caption("Nhãn **Normal** vì P(Pneumonia) < ngưỡng.")

st.markdown("---")

# ----------------------------------------------------------------- Heatmap
st.subheader("🔍 Giải thích (XAI) — vùng nghi ngờ Pneumonia")
st.caption("Chấm trắng = điểm mô hình chú ý nhất. Màu nóng (đỏ/vàng) = vùng ảnh hưởng mạnh tới điểm số Pneumonia.")

methods = ["LayerCAM_L4"] + (["GradCAM_L4"] if show_gradcam else [])
cols = st.columns(len(methods))
for col, name in zip(cols, methods):
    cam_panel(col, name, pil_gray, result["cams"][name], result["hottest"][name])

if p_pneu < 0.2:
    st.info("Xác suất Pneumonia thấp — heatmap chỉ cho biết vùng nghi ngờ nhất nếu xét theo "
            "hướng Pneumonia; độ tin cậy thấp, nên đọc kèm xác suất.")

# ----------------------------------------------------------------- Cảnh báo
st.markdown("---")
with st.expander("⚠️ Giới hạn & miễn trừ", expanded=False):
    st.markdown(
        "- Công cụ **hỗ trợ tham khảo**, không thay thế chẩn đoán của bác sĩ.\n"
        "- Mô hình được huấn luyện trên tập RSNA đã tiền xử lý.\n"
        "- Mô hình có thể đưa ra các dự đoán thiếu chính xác khi xử lý dữ liệu ngoài phân phối (Out-of-Distribution), "
        "bao gồm các hình ảnh khác biệt về thiết bị thu nhận, tư thế bệnh nhân hoặc không thuộc loại X-quang lồng ngực.\n"
        "- Heatmap định vị ở mức tham khảo (độ phân giải 224×224), không phải ranh giới tổn thương chính xác."
    )

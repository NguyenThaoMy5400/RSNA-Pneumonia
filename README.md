# Web App — Chẩn đoán viêm phổi X-quang + XAI (Streamlit)

Demo chạy local cho đồ án: tải lên ảnh X-quang ngực (PNG/JPG hoặc DICOM),
mô hình **ResNet18** phân loại **Normal / Pneumonia** kèm xác suất, và hiển thị
bản đồ giải thích **LayerCAM (layer4)** (mặc định) có thể so sánh với **Grad-CAM (layer4)**.

## Tính năng
- Upload **PNG / JPG / DICOM (.dcm)**. DICOM được chuẩn hóa pixel giống hệt lúc huấn luyện
  (RescaleSlope/Intercept → min-max [0,255] → xử lý MONOCHROME1).
- **Thanh trượt ngưỡng** quyết định P(Pneumonia) từ 0.14 đến 0.50 (mặc định 0.50).
  Hạ ngưỡng để tăng độ nhạy (giảm bỏ sót bệnh), đổi lại tăng báo nhầm.
- **So sánh 2 heatmap** LayerCAM_L4 và GradCAM_L4 cạnh nhau, có **đánh dấu điểm nóng nhất**.
- Heatmap **luôn giải thích cho lớp Pneumonia** bất kể mô hình dự đoán lớp nào
  (vùng nào khiến ảnh trông giống viêm phổi).
- Ảnh mẫu sẵn có để demo nhanh.

## Vì sao LayerCAM_L4 là mặc định
Theo đánh giá XAI trên tập Test (1178 ca Pneumonia, xem `../Project/improved_resnet18/xai_v5/`):
LayerCAM_L4 ổn định hơn Grad-CAM_L4 rõ rệt (Stability-SSIM 0.849 vs 0.786) và mIoU nhỉnh hơn
(0.240 vs 0.234), cùng ở `layer4.1` nên chi phí tính như nhau. Grad-CAM_L4 giữ lại để đối chiếu.

## Cài đặt
Dùng chung virtualenv `.venv` ở thư mục gốc dự án (đã cài sẵn torch CPU, torchvision, streamlit).
Nếu tạo môi trường mới:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r webapp/requirements.txt
# torch bản CPU (nếu cần): pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## Chạy app

```powershell
# từ thư mục webapp/
streamlit run app.py
```

Mở trình duyệt ở địa chỉ Streamlit in ra (mặc định http://localhost:8501).

## Chạy test

```powershell
# từ thư mục webapp/
python -m pytest -q
```

## Cấu trúc

```
webapp/
├── app.py               # giao diện Streamlit
├── requirements.txt
├── model/
│   └── resnet18_improved_best.pth   # checkpoint (copy từ Project/improved_resnet18/)
├── core/
│   ├── config.py        # hằng số khớp notebook (norm, ngưỡng, CAM, đường dẫn)
│   ├── preprocessing.py # đọc PNG/JPG/DICOM -> PIL grayscale -> tensor 224
│   ├── model_loader.py  # dựng ResNet18 + nạp checkpoint
│   ├── cam.py           # LayerCAM_L4 / GradCAM_L4 (target cố định lớp Pneumonia) + overlay
│   └── inference.py     # predict(): xác suất + nhãn theo ngưỡng + CAM
├── tests/               # pytest cho core/
└── assets/sample/       # ảnh mẫu demo
```

## Giới hạn & miễn trừ y khoa
- Công cụ **hỗ trợ tham khảo**, không thay thế chẩn đoán của bác sĩ.
- Mô hình huấn luyện trên tập RSNA đã tiền xử lý và **đã loại nhóm
  "No Lung Opacity / Not Normal"**, nên bài toán dễ hơn thực tế lâm sàng.
- Ảnh ngoài phân phối (thiết bị/tư thế khác, không phải X-quang ngực) có thể cho kết quả không đáng tin.
- Heatmap định vị ở mức tham khảo (độ phân giải 224×224), không phải ranh giới tổn thương chính xác.

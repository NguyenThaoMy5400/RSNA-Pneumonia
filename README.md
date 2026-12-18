# 🫁 Hỗ trợ Chẩn đoán Viêm phổi trên Ảnh X-quang (ResNet18 + XAI)

Ứng dụng web xây dựng bằng **Streamlit** giúp phân loại ảnh X-quang (**Normal / Pneumonia**) từ bộ dữ liệu **RSNA Pneumonia Detection Challenge**, đồng thời trực quan hóa vùng phổi mà mô hình AI tập trung bằng các phương pháp **XAI (Explainable AI)**.

🌐 **Demo trực tuyến:** [https://rsna-pneumonia-xai.streamlit.app/](https://rsna-pneumonia-xai.streamlit.app/)

---

## 🛠️ Công nghệ & Mô hình sử dụng

- **Mô hình học sâu:** **ResNet18** (PyTorch / Torchvision) — phân loại nhị phân `Normal` vs `Pneumonia`, đầu vào ảnh `224×224` chuẩn hóa theo ImageNet.
- **Giải thích mô hình (XAI):**
  - **LayerCAM** tại `layer4.1` (mặc định).
  - **Grad-CAM** tại `layer4.1` (tùy chọn bật/tắt để đối chiếu).
  - Bản đồ nhiệt luôn giải thích cho lớp **Pneumonia** bất kể kết quả dự đoán cuối cùng, giúp quan sát những vùng khiến ảnh giống viêm phổi.
- **Xử lý ảnh & Giao diện:** Streamlit, Pillow, NumPy, `pydicom` (hỗ trợ cả ảnh thường và ảnh y tế DICOM `.dcm`).
- **Kiểm thử:** `pytest`.

---

## ✨ Tính năng chính

- **Hỗ trợ đa định dạng ảnh:** Tải lên **PNG / JPG / DICOM (`.dcm`)**. Ảnh DICOM được chuẩn hóa pixel đồng nhất với lúc huấn luyện (`RescaleSlope/Intercept` → min-max `[0, 255]` → xử lý `MONOCHROME1`).
- **Tùy chỉnh ngưỡng quyết định:** Thanh trượt ngưỡng xác suất `P(Pneumonia)` từ `0.14` đến `0.50` (mặc định `0.50`), cho phép hạ ngưỡng để tăng độ nhạy (giảm bỏ sót ca bệnh).
- **Trực quan hóa XAI:** So sánh song song **LayerCAM** và **Grad-CAM** phủ lên ảnh X-quang gốc, có đánh dấu điểm kích hoạt mạnh nhất.
- **Ảnh mẫu sẵn có:** Tích hợp sẵn ảnh X-quang mẫu để trải nghiệm nhanh.

---

## 📊 Các chỉ số đánh giá XAI

Trong quá trình phát triển và lựa chọn phương pháp giải thích phù hợp cho ứng dụng, các bản đồ CAM được đánh giá theo 4 nhóm tiêu chí:

- **Độ chính xác định vị (*Localization*):** **Pointing Game** và **mIoU** — đo mức độ vùng CAM tập trung khớp với vùng tổn thương do bác sĩ gán nhãn.
- **Tính trung thực (*Faithfulness*):** **Insertion AUC** và **Deletion AUC** — đo mức độ thay đổi xác suất dự đoán khi lần lượt thêm vào hoặc xóa đi các pixel quan trọng nhất theo CAM.
- **Tính ổn định (*Stability*):** **Stability-SSIM** — đo độ nhất quán của bản đồ CAM khi ảnh đầu vào chịu các biến đổi nhẹ (nhiễu Gaussian, xoay nhẹ, thay đổi độ sáng/tương phản).
- **Kiểm tra độ tin cậy (*Sanity Check*) & Độ tập trung:** **Model Randomization** (tương quan khi ngẫu nhiên hóa trọng số mạng), **Sparsity** và **Entropy**.

---

## 💻 Cài đặt & Chạy trên máy cá nhân (Local)

### 1. Clone repo và tạo môi trường ảo
```powershell
git clone https://github.com/NguyenThaoMy5400/RSNA-Pneumonia.git
cd RSNA-Pneumonia

python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Cài đặt thư viện
```powershell
pip install -r requirements.txt
# Nếu chỉ dùng CPU và muốn bản PyTorch nhẹ hơn:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 3. Chạy ứng dụng Streamlit
```powershell
streamlit run app.py
```
Mở trình duyệt tại địa chỉ Streamlit hiển thị (mặc định: `http://localhost:8501`).

### 4. Chạy kiểm thử (Tests)
```powershell
python -m pytest -q
```

---

## 📁 Cấu trúc thư mục

```text
.
├── app.py                           # Giao diện web Streamlit
├── requirements.txt                 # Danh sách thư viện cần thiết
├── README.md
├── model/
│   └── resnet18_improved_best.pth   # Trọng số mô hình ResNet18 đã huấn luyện
├── core/
│   ├── config.py                    # Cấu hình hằng số (chuẩn hóa, ngưỡng, CAM, đường dẫn)
│   ├── preprocessing.py             # Đọc & tiền xử lý PNG/JPG/DICOM -> tensor 224×224
│   ├── model_loader.py              # Khởi tạo ResNet18 và nạp checkpoint
│   ├── cam.py                       # Tính LayerCAM / Grad-CAM và tạo ảnh overlay
│   └── inference.py                 # Hàm predict(): trả về xác suất, nhãn và bản đồ CAM
├── tests/                           # Unit tests cho module core/
└── assets/sample/                   # Ảnh X-quang mẫu để demo
```

---

## ⚠️ Giới hạn & Miễn trừ trách nhiệm y khoa

- Công cụ chỉ mang tính chất **hỗ trợ tham khảo** cho mục đích học tập/nghiên cứu, **không thay thế** chẩn đoán của bác sĩ chuyên khoa.
- Mô hình được huấn luyện trên tập dữ liệu RSNA đã tiền xử lý và **đã loại bỏ nhóm `"No Lung Opacity / Not Normal"`**, nên bài toán đơn giản hơn thực tế lâm sàng.
- Ảnh ngoài phân phối (thiết bị chụp/tư thế khác hoặc không phải X-quang ngực) có thể cho kết quả không đáng tin cậy.
- Bản đồ nhiệt chỉ định vị vùng nghi ngờ ở độ phân giải tham khảo (`224×224`), không phải ranh giới tổn thương chính xác tuyệt đối.

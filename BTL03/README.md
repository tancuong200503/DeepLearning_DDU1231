# BTL03 – Chuyển notebook Keras sang PyTorch

Nhóm thực hiện: Đinh Quang Minh (3123580024), Dương Tấn Cường (3123580004), Lê Thành Duy (3123580007) – lớp DDU1231.

Thư mục giữ nguyên các notebook Keras gốc và bổ sung các notebook PyTorch tương ứng. Riêng `MNIST_MLP_pytorch.ipynb` là file mẫu có sẵn trong đề, không chỉnh sửa. Kiến trúc, siêu tham số và số epoch của bản gốc được giữ nguyên. Báo cáo đầy đủ nằm tại `report/report.pdf`, kèm nguồn LaTeX `report/report.tex`.

## Danh sách notebook

| Thư mục | Bản Keras gốc | Bản PyTorch | Kiến trúc chính | Epoch |
|---|---|---|---|---|
| `1. MLP` | `MNIST_MLP.ipynb` | `MNIST_MLP_pytorch.ipynb` (mẫu có sẵn) | MLP 784–256–256–10 | 30 |
| `2. CNN + MLP` | `1_MNIST_CNN.ipynb` | `1_MNIST_CNN_pytorch.ipynb` | Conv 64–128–256, FC 512–512–10 | 30 |
| `2. CNN + MLP` | `2_Human_Gender_CNN.ipynb` | `2_Human_Gender_CNN_pytorch.ipynb` | Conv 16–32–64–128–256, FC 1024–1024–2 | 30 |
| `2. CNN + MLP` | `3_Emotion_Reg_CNN.ipynb` | `3_Emotion_Reg_CNN_pytorch.ipynb` | Conv 64–64–128–128–218–218, FC 1024–7 | 15 |
| `3. CNN + LSTM` | `MNIST_CNN_LSTM.ipynb` | `MNIST_CNN_LSTM_pytorch.ipynb` | Conv 64–128–256 → 2 LSTM 128 → Linear 1 | 30 |

Các notebook PyTorch không dùng Keras/TensorFlow. Bốn notebook chuyển đổi giữ nguyên cấu hình huấn luyện đầy đủ và không chứa output; báo cáo ghi lại kết quả smoke test trên bản thu nhỏ (1 epoch, giới hạn mẫu). File mẫu `MNIST_MLP_pytorch.ipynb` được giữ nguyên như trong đề.

## Kết quả kiểm tra trong báo cáo

| Notebook PyTorch | Dữ liệu smoke test | Loss | Metric | Cell lỗi |
|---|---|---|---|---|
| `1_MNIST_CNN_pytorch` | toàn bộ 60.000 ảnh train | 2,294 (val) | val acc 0,276 | 0 |
| `2_Human_Gender_CNN_pytorch` | 10 ảnh/lớp (70 ảnh) | 0,692 | acc 0,543 | 0 |
| `3_Emotion_Reg_CNN_pytorch` | 10 ảnh/lớp (70 ảnh) | 1,946 | acc 0,143 | 0 |
| `MNIST_CNN_LSTM_pytorch` | 1.000 train / 200 test | MAE 19,56 | dự đoán 0,11 / thật 16 | 0 |

Các số trên chỉ xác nhận pipeline chạy được, không phải chất lượng cuối của mô hình. Chi tiết cách chuyển đổi API và nhận xét xem trong `report/report.pdf`.

## Dữ liệu

File ZIP không kèm dữ liệu ảnh. Để chạy lại notebook, cần đặt dữ liệu ở các đường dẫn tương đối sau:

- **MNIST:** `1. MLP/data/MNIST/raw`. `MNIST_MLP_pytorch.ipynb` dùng `root="./data"` và `download=True` nên có thể tự tải nếu thiếu; hai notebook còn lại dùng `download=False` và tìm `../1. MLP/data` hoặc `BTL03/1. MLP/data`.
- **FER2013 cho Emotion và Gender:** `Emotion_Recognition/data/train/<cảm_xúc>/*.jpg` và `Emotion_Recognition/data/test/<cảm_xúc>/*.jpg` (các lớp `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`). Notebook tìm thư mục này theo các đường dẫn tương đối từ vị trí đang chạy.
- `2_Human_Gender_CNN_pytorch.ipynb` dùng nhãn nhị phân giả tạo từ độ sáng trung bình của ảnh FER2013 để minh hoạ pipeline, không phải nhãn giới tính thật.

## Môi trường và chạy notebook

Yêu cầu: Python 3.12, PyTorch, torchvision, NumPy, matplotlib, scikit-learn, Pillow; `visualtorch` là tuỳ chọn để vẽ sơ đồ kiến trúc.

```cmd
conda activate deep_learning
cd "BTL03"
jupyter lab
```

Mở notebook cần dùng và chọn kernel Python có cài PyTorch (trong môi trường hiện tại là `deep_learning`). Ví dụ chạy không giao diện từ thư mục `BTL03`:

```cmd
conda activate deep_learning
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=deep_learning "2. CNN + MLP/1_MNIST_CNN_pytorch.ipynb"
```

Huấn luyện đủ số epoch trên CPU mất khá lâu (báo cáo ước tính khoảng 46 phút cho MNIST CNN 30 epoch; Emotion CNN và CNN + LSTM lâu hơn).

## Cấu trúc thư mục

```
BTL03/
├── 1. MLP/
├── 2. CNN + MLP/
├── 3. CNN + LSTM/
├── report/
│   ├── report.pdf
│   └── report.tex
├── README.md
└── .gitignore
```

File ZIP gốc được giữ lại trong thư mục nhưng không đưa lên Git.

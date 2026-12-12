# FER2013 — [Thực hành] Làm quen với quy trình máy học (đã hoàn thành)

CNN nhỏ bằng PyTorch cho bài toán nhận diện 7 biểu cảm khuôn mặt, bám sát demo
FER2013 của giảng viên (`[Thực hành] Làm quen với quy trình máy học/fer13/Fer13/code`). Không dùng kết quả giả:
toàn bộ số liệu dưới đây lấy từ lần chạy thực tế trong `fer13.ipynb`.

## Kết quả thực tế

| Chỉ số | Giá trị |
|---|---|
| Train / Validation / Test | 28.709 / 3.589 / 3.589 ảnh |
| Số epoch đã chạy | 25 (early stopping không kích hoạt) |
| Best validation accuracy | **0.5913** (epoch 24) |
| Test accuracy (`PrivateTest`) | **0.6169 (61.69%)** |
| Thời gian huấn luyện CPU | khoảng 14 phút (16 thread) |
| Thiết bị | CPU, PyTorch 2.14.0 |

Classification report trên test:

| Lớp | Precision | Recall | F1 |
|---|---|---|---|
| Angry | 0.4991 | 0.5723 | 0.5332 |
| Disgust | 0.0000 | 0.0000 | 0.0000 |
| Fear | 0.4190 | 0.2841 | 0.3386 |
| Happy | 0.8254 | 0.8714 | 0.8478 |
| Sad | 0.4664 | 0.5606 | 0.5092 |
| Surprise | 0.7023 | 0.7428 | 0.7220 |
| Neutral | 0.6399 | 0.5990 | 0.6188 |

`Disgust` chỉ có 436 ảnh train nên mô hình không dự đoán được lớp này.
Đây là hạn chế đã biết của FER2013, không phải lỗi notebook.

## Nguồn dữ liệu

- Nguồn gốc: [Kaggle FER2013 Competition](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge).
  Tải chính thức cần tài khoản Kaggle và chấp nhận điều lệ cuộc thi.
- Bản đã dùng: mirror Hugging Face
  [`DerrickUnleashed/FER-2013`](https://huggingface.co/datasets/DerrickUnleashed/FER-2013),
  file `fer2013.tar.gz`.
- Sau khi giải nén, `fer2013.csv` có MD5
  `f8428a1edbd21e88f42c73edd2a14f95` — trùng MD5 mà
  `torchvision.datasets.FER2013` dùng để kiểm tra file chính thức.

### Cách tải chính thức từ Kaggle

1. Đăng nhập Kaggle, mở trang competition ở trên và bấm **Join Competition**
   (chấp nhận rules).
2. Vào tab **Data**, tải `fer2013.csv`.
3. Đặt file vào `[Thực hành] Làm quen với quy trình máy học/fer13/work/data/fer2013/fer2013.csv`.
4. Kiểm tra MD5:

```powershell
Get-FileHash "data\fer2013\fer2013.csv" -Algorithm MD5
# Kỳ vọng: F8428A1EDBD21E88F42C73EDD2A14F95
```

Hoặc dùng Kaggle API (sau khi đã join competition và có `~/.kaggle/kaggle.json`):

```powershell
pip install kaggle
kaggle competitions download -c challenges-in-representation-learning-facial-expression-recognition-challenge
```

## Cấu trúc

```
work/
├── fer13.ipynb                  # notebook chính, đã chạy đủ 15 code cell
├── data/fer2013/fer2013.csv     # dữ liệu (không commit)
├── outputs/
│   ├── best_cnn.pt              # checkpoint tốt nhất (epoch 24)
│   ├── training_history.csv
│   ├── test_classification_report.txt
│   └── metrics.json
├── figures/
│   ├── class_distribution.png
│   ├── samples.png
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── predictions.png
├── reports/fer13.html           # báo cáo HTML
└── README.md
```

## Notebook

1. **Define:** phân loại 7 cảm xúc, ảnh 48×48 grayscale.
2. **Summarize:** EDA phân bố lớp, mẫu ảnh, mean/std, kiểm tra split.
3. **Prepare:** `Dataset`, augmentation nhẹ cho train, normalize cho val/test.
4. **Model:** CNN 3 khối conv (32→64→128) + 2 lớp FC, ~1,27 triệu tham số.
5. **Train/Improve:** Adam, `ReduceLROnPlateau`, lưu checkpoint tốt nhất, early stopping.
6. **Evaluate:** accuracy, classification report, confusion matrix, learning curves,
   ảnh dự đoán mẫu.

Split dùng đúng chuẩn FER2013: `Training` → train, `PublicTest` → validation,
`PrivateTest` → test.

## Chạy lại

```powershell
$env:PYTHONIOENCODING = "utf-8"
cd "D:\workspace\DeepLearning_DDU1231\[Thực hành] Làm quen với quy trình máy học\fer13\work"
& "D:\anaconda3\envs\deep_learning\python.exe" -m nbconvert `
  --to notebook --execute --inplace `
  --ExecutePreprocessor.timeout=1500 `
  --ExecutePreprocessor.kernel_name=deep_learning fer13.ipynb
```

### Google Colab

CPU đã chạy đủ nên **không bắt buộc** dùng Colab. Notebook vẫn Colab-ready:
tự dùng CUDA nếu có. Khi chạy trên Colab:

1. Upload `fer2013.csv` hoặc mount Google Drive.
2. Sửa `DATA_PATH` trong cell khai báo đường dẫn.
3. Runtime → Change runtime type → GPU nếu muốn nhanh hơn.
4. Run All.

## Ghi chú

- Không commit `data/fer2013/` và `downloads/` (xem `.gitignore`).
- Kết quả 61,69% thấp hơn VGG16/ResNet trong demo gốc vì đây là CNN nhỏ,
  không dùng pretrained ImageNet và chỉ train 25 epoch trên CPU.
- Muốn cải thiện (ngoài phạm vi bài tối giản): transfer learning ResNet18/VGG16,
  class weight cho `Disgust`, hoặc train lâu hơn trên GPU.

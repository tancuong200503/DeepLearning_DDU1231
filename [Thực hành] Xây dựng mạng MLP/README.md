# Thực hành Xây dựng mạng MLP bằng PyTorch

Notebook bám sát tài liệu **DLPytorch - Chapter 5-11 - MLP Model.pdf** của giảng viên.
Chương 5 là lý thuyết; các chương 6–11 được triển khai và chạy thực tế.

## Nội dung đã thực hành

| Chương | Nội dung | Kết quả thực tế |
|---|---|---|
| 6 | Tạo MLP bằng `Sequential`, `OrderedDict`, `add_module` | In đúng cấu trúc 8→12→8→1 |
| 7 | Pima Indians Diabetes, `BCELoss`, Adam, 100 epoch | Train accuracy **0.7591** |
| 8 | Vòng lặp huấn luyện, thống kê loss/accuracy, `tqdm` | Test accuracy **0.6176** (68 mẫu) |
| 9 | Validation và 5-fold cross-validation trên Pima | **65.23% ± 1.58%** |
| 10 | Iris multiclass, one-hot, `CrossEntropyLoss`, 200 epoch | Test accuracy **1.0000** (45 mẫu) |
| 11 | Sonar Wide vs Deep, 5-fold CV, ROC | Wide **73.79% ± 4.68%**; Deep **78.62% ± 5.07%**; final **90.48%**, AUC **0.9378** |

Ghi chú:
- Đây là kết quả thực tế của lần chạy với `SEED=42`; sách dùng seed khác nên số liệu
  có thể lệch vài phần trăm.
- Pima Chương 8 đạt 61.76% (sách khoảng 67%) do giữ nguyên split 700/68 và seed khác;
  không tinh chỉnh thêm.
- Iris chỉ có 45 mẫu test nên 100% không nên hiểu là mô hình hoàn hảo.
- Sonar chỉ có 208 mẫu, độ lệch chuẩn giữa các fold khá cao. CV Deep 78.62% là ước lượng
  ổn định hơn; final 90.48% chỉ trên 63 mẫu test nên dễ lạc quan.
- Không tuning thêm ngoài cấu hình trong sách.

## Cấu trúc

```
[Thực hành] Xây dựng mạng MLP/
├── mlp_pytorch.ipynb          # notebook chính, đã chạy 11/11 code cell
├── data/
│   ├── pima-indians-diabetes.csv
│   ├── iris.csv
│   └── sonar.csv
├── outputs/
│   ├── results_summary.json
│   └── results_summary.csv
├── figures/
│   ├── pima_training_curves.png
│   ├── iris_training_curves.png
│   └── sonar_roc.png
├── reports/mlp_pytorch.html
└── README.md
```

## Nguồn dữ liệu

Cả 3 bộ dữ liệu đều là dữ liệu công khai, kích thước nhỏ, dùng cho mục đích học tập.

| Bộ dữ liệu | Kích thước | Nhãn | Nguồn gốc / bản dùng |
|---|---|---|---|
| Pima Indians Diabetes | 768 × 9 (8 đặc trưng) | 0/1 (268 ca dương) | UCI / National Institute of Diabetes and Digestive and Kidney Diseases; CSV theo liên kết trong sách: <https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv> |
| Iris | 150 × 5 (4 đặc trưng) | 3 lớp, 50 mẫu/lớp | UCI Iris: <https://archive.ics.uci.edu/dataset/53/iris>; bản CSV dùng trong bài lấy từ dữ liệu Iris có sẵn trong workspace |
| Sonar | 208 × 61 (60 đặc trưng) | M = 111, R = 97 | UCI Connectionist Bench: <https://archive.ics.uci.edu/dataset/151/connectionist+bench+sonar+mines+vs+rocks>; CSV theo liên kết trong sách: <https://raw.githubusercontent.com/jbrownlee/Datasets/master/sonar.csv> |

- Các file được tải/đặt trong `data/` ngày **12/12/2026** để notebook chạy offline.
- Kích thước file: Pima 23.278 bytes, Iris 4.549 bytes, Sonar 87.775 bytes.
- Không có dữ liệu cá nhân do người thực hiện tạo ra. Nếu dùng lại ngoài mục đích học tập,
  xem điều khoản sử dụng của UCI Machine Learning Repository cho từng bộ dữ liệu.
- Các file dữ liệu nhỏ này được phép đưa vào Git; tài liệu PDF gốc của giảng viên thì không.

## Môi trường

- Conda `deep_learning`: `D:\anaconda3\envs\deep_learning\python.exe`
- PyTorch 2.14.0 CPU, scikit-learn, pandas, numpy, matplotlib.
- Đã cài thêm `tqdm` để đúng ví dụ Chương 8.

## Chạy lại

```powershell
$env:PYTHONIOENCODING = "utf-8"
Set-Location -LiteralPath "D:\workspace\DeepLearning_DDU1231\[Thực hành] Xây dựng mạng MLP"
& "D:\anaconda3\envs\deep_learning\python.exe" -m nbconvert `
  --to notebook --execute --inplace `
  --ExecutePreprocessor.timeout=900 `
  --ExecutePreprocessor.kernel_name=deep_learning mlp_pytorch.ipynb
```

Chưa commit/push. Tài liệu gốc trong `05 - Perceptron và Mạng học sâu/` và các bài
đã hoàn thành khác không bị sửa.

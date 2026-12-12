# Thực hành CNN Models — Chapter 24–26

Notebook bám sát **DLPytorch - Chapter 24-26 - CNN Model.pdf**:

- **Chương 24:** lý thuyết CNN/RNN (không có code).
- **Chương 25:** CNN trên CIFAR-10 và trực quan feature maps.
- **Chương 26:** MNIST với MLP baseline, CNN đơn giản và LeNet5.

## Cấu hình rút gọn cho CPU laptop

| Phần | Trong sách | Trong notebook |
|---|---|---|
| CIFAR-10 | 50.000 train, 20 epoch | **20.000 train / 4.000 test, 10 epoch** |
| CIFAR-10 optimizer | SGD lr=0.001 | SGD **lr=0.01**, momentum=0.9 |
| MNIST MLP | 60.000 train, 10 epoch | Giữ nguyên |
| MNIST CNN | 60.000 train, 10 epoch | **5 epoch** |
| LeNet5 | 60.000 train, 10 epoch | **5 epoch** |

Lý do rút gọn: CPU laptop không có GPU; CIFAR-10/CNN đầy đủ sẽ mất hàng chục phút.
Ngoài ra PDF dùng `Normalize((0,), (128,))` cho MNIST (có vẻ lỗi đơn vị);
notebook dùng chuẩn hóa MNIST thông dụng `(0.1307,), (0.3081,)`.

## Kết quả thực tế

| Mô hình | Cấu hình | Test accuracy |
|---|---|---|
| CIFAR-10 CNN | 20k train / 4k test, 10 epoch | **62.05%** |
| MNIST MLP baseline | 60k train, 10 epoch | **92.36%** |
| MNIST Simple CNN | 60k train, 5 epoch | **98.80%** |
| MNIST LeNet5 | 60k train, 5 epoch | **98.60%** |

Nhận xét:
- CIFAR-10 thấp hơn mức >70% trong sách vì chỉ dùng 20k ảnh và 10 epoch (sách dùng 50k, 20 epoch).
- MNIST Simple CNN/LeNet5 cao hơn số liệu sách nhờ chuẩn hóa MNIST đúng; sách dùng giá trị `(0,), (128,)` bất thường.
- Feature maps của CIFAR-10 được trích từ model đã huấn luyện, lưu trong `figures/`.
- Đây là kết quả thực tế trên CPU, không phải số liệu mô phỏng.

## Cấu trúc

```
[Thực hành] CNN Models/
├── cnn_models.ipynb            # notebook chính, đã chạy 10/10 code cell
├── data/                       # MNIST + CIFAR-10 (không commit)
├── outputs/
│   ├── cifar10_model.pth       # checkpoint, không commit
│   ├── results_table.csv
│   └── results_summary.json
├── figures/
│   ├── cifar10_curves.png
│   ├── cifar_sample.png
│   ├── cifar_feature_conv1.png
│   ├── cifar_feature_conv2.png
│   ├── mnist_samples.png
│   └── mnist_accuracy_curves.png
├── reports/cnn_models.html
└── README.md
```

## Nguồn dữ liệu

- MNIST: tải qua `torchvision.datasets.MNIST`, nguồn gốc LeCun et al.
- CIFAR-10: tải qua `torchvision.datasets.CIFAR10`, nguồn gốc Krizhevsky et al.
- Dữ liệu được tải vào `data/`, **không đưa lên Git**; notebook tự tải lại nếu chưa có.

## Môi trường và chạy lại

- Conda `deep_learning`: `D:\anaconda3\envs\deep_learning\python.exe`
- PyTorch 2.14.0 CPU, torchvision 0.29.0, matplotlib, pandas.

```powershell
$env:PYTHONIOENCODING = "utf-8"
Set-Location -LiteralPath "D:\workspace\DeepLearning_DDU1231\[Thực hành] CNN Models"
& "D:\anaconda3\envs\deep_learning\python.exe" -m nbconvert `
  --to notebook --execute --inplace `
  --ExecutePreprocessor.timeout=1800 `
  --ExecutePreprocessor.kernel_name=deep_learning cnn_models.ipynb
```

Chưa commit/push. Tài liệu gốc trong `08 - Mô hình mạng CNN (12 tháng 11)/` và các bài
đã hoàn thành khác không bị sửa.

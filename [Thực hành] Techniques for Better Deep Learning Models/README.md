# Thực hành Techniques for Better Deep Learning Models

Notebook bám sát **DLPytorch - Chapter 13-23 - Techniques for Better Deep Learning Models.pdf**.
Chương 13–18 đã hoàn thành trong bài **MLP Param Finetune** nên được tái sử dụng, không chạy lại.
Bài này chỉ triển khai các chương còn thiếu 19–23.

## Đối chiếu Chapter 13–18 (đã làm trước đó)

| Chương | Kết quả cũ |
|---|---|
| 13 | Save/load Iris `state_dict`: **0.9778** |
| 14 | Sigmoid 0.500; Tanh 0.782; ReLU/ReLU6 0.979; LeakyReLU 0.983 |
| 15 | Custom MAPE California Housing: **19.12%** |
| 16 | Dropout Sonar: baseline 83.67%, input 81.76%, hidden 82.26% |
| 17 | LR schedule: fixed 90.57%, linear 89.62%, exponential 90.57%, lambda 72.64% |
| 18 | Dataset/DataLoader minh họa: 55.56% |

## Kết quả Chapter 19–23

| Chương | Nội dung | Kết quả thực tế |
|---|---|---|
| 19 | `skorch` + scikit-learn trên Sonar | 5-fold CV **75.51% ± 7.43%**; grid rút gọn best **62.53%** |
| 20 | Grid search hyperparameter trên Pima | batch/epoch **72.14%**; optimizer **69.66%**; activation **69.92%**; init **70.31%**; dropout+neurons **70.96%** |
| 21 | Checkpoint, resume, early stopping | Resume accuracy **65.37%**; early stop best **65.37%** (epoch 1) |
| 22 | Xuất ONNX cho Iris | Accuracy **97.78%**; graph nodes `Gemm → Relu → Gemm` |
| 23 | Metric California Housing | Test MSE **0.2931**, MAE **0.3624**, RMSE **0.5414**, R² **0.7767** |

Ghi chú:
- Grid Chương 19–20 được rút gọn so với sách để chạy CPU hợp lý; không tuning quá mức.
- Grid Chương 19 dùng 80 epoch và 3-fold nên điểm thấp hơn CV 120 epoch; chỉ nhằm minh họa quy trình.
- Chương 21 dùng Pima thay cho OpenML `electricity` để chạy offline/nhẹ; kỹ thuật checkpoint/resume/early stopping giữ nguyên.
- Early stopping đạt best rất sớm rồi không cải thiện; đây là kết quả thực tế trên Pima với LR 0.1, không phải lỗi code.
- Chương 22 chỉ xuất ONNX và kiểm tra bằng `onnx.checker`; để xem graph, mở `outputs/iris.onnx` bằng <https://netron.app/>.
- Chương 23 dùng đúng California Housing và log MSE/MAE/RMSE/R² theo epoch.

## Cấu trúc

```
[Thực hành] Techniques for Better Deep Learning Models/
├── better_deep_learning.ipynb   # notebook chính, đã chạy 10/10 code cell
├── data/
│   ├── pima-indians-diabetes.csv
│   ├── sonar.csv
│   └── california_housing.csv
├── outputs/
│   ├── ch19_grid_results.csv
│   ├── ch20_grid_summary.csv
│   ├── ch21_early_stopping.csv
│   ├── ch23_metrics.csv
│   ├── iris.onnx
│   ├── iris_onnx_graph.txt
│   └── results_summary.json
├── checkpoints/                 # epoch-4.pth, best_model.pth (không commit)
├── figures/training_metrics.png
├── reports/better_deep_learning.html
└── README.md
```

## Nguồn dữ liệu

- Pima Indians Diabetes: UCI/NIDDK; CSV theo sách.
- Sonar: UCI Connectionist Bench; CSV theo sách.
- California Housing: `sklearn.datasets.fetch_california_housing` (StatLib), lưu CSV để chạy offline.
- Iris: `sklearn.datasets.load_iris` (UCI).

Các dữ liệu công khai, kích thước nhỏ, dùng cho học tập.

## Môi trường và chạy lại

Đã bổ sung vào Conda `deep_learning`: `skorch 1.4.0`, `onnx 1.23.2` (PyTorch 2.14.0 CPU đã có).

```powershell
$env:PYTHONIOENCODING = "utf-8"
Set-Location -LiteralPath "D:\workspace\DeepLearning_DDU1231\[Thực hành] Techniques for Better Deep Learning Models"
& "D:\anaconda3\envs\deep_learning\python.exe" -m nbconvert `
  --to notebook --execute --inplace `
  --ExecutePreprocessor.timeout=1800 `
  --ExecutePreprocessor.kernel_name=deep_learning better_deep_learning.ipynb
```

Chưa commit/push. Tài liệu gốc trong `07 - Tối ưu hóa mạng học sâu/` và các bài đã
hoàn thành khác không bị sửa.

# Thực hành MLP Param Finetune

Notebook bám sát **DLPytorch - Chapter 13-18 - MLP Param Fintune.pdf**.
Các cấu hình giữ theo sách; không tuning thêm ngoài phạm vi.

## Nội dung và kết quả thực tế

| Chương | Nội dung | Kết quả |
|---|---|---|
| 13 | Save/load `state_dict` trên Iris (`LogSoftmax + NLLLoss`) | Accuracy gốc/copy/load: **0.9778** |
| 14 | So sánh activation trên `make_circles`, 300 epoch | Sigmoid **0.500**, Tanh **0.782**, ReLU **0.979**, ReLU6 **0.979**, LeakyReLU **0.983** |
| 15 | MAE/MSE/CE/NLL/BCE + custom MAPE trên California Housing | Best MAPE **0.1912 (19.12%)** |
| 16 | Dropout trên Sonar, 10-fold CV | Baseline **83.67%**, input dropout **81.76%**, hidden dropout **82.26%** |
| 17 | Learning rate schedule trên Ionosphere | Fixed **90.57%**, Linear **89.62%**, Exponential **90.57%**, Lambda **72.64%** |
| 18 | `Dataset` + `DataLoader`, `random_split` trên Sonar | Test accuracy **55.56%** |

Ghi chú:
- **Sigmoid** có gradient layer 0 gần 0 (`6e-06`) → minh họa vanishing gradient; ReLU/LeakyReLU học tốt hơn rõ rệt.
- Dropout không cải thiện trong lần chạy này (seed/split cụ thể); đây là dao động bình thường trên Sonar nhỏ.
- `LambdaLR` theo đúng Listing 17.5 bị nhân thêm LR gốc 0.1 nên LR hiệu dụng bắt đầu 0.01, vì vậy accuracy thấp hơn.
- Chương 18 chỉ nhằm minh họa `DataLoader`; split ngẫu nhiên 145/63, LR 0.1 nên accuracy thấp, không phải kết quả tối ưu.
- Số liệu có thể lệch khi đổi seed.

## Cấu trúc

```
[Thực hành] MLP Param Finetune/
├── mlp_finetune.ipynb          # notebook chính, đã chạy 15/15 code cell
├── data/
│   ├── sonar.csv
│   ├── ionosphere.csv
│   └── california_housing.csv
├── outputs/
│   ├── iris_model_state.pth    # checkpoint (không commit)
│   ├── results_summary.json
│   └── results_summary.csv
├── figures/
│   ├── circles_data.png
│   ├── activation_functions.png
│   ├── activation_comparison.png
│   ├── california_mape.png
│   ├── dropout_comparison.png
│   └── lr_schedules.png
├── reports/mlp_finetune.html
└── README.md
```

## Nguồn dữ liệu

| Bộ dữ liệu | Nguồn |
|---|---|
| Iris | `sklearn.datasets.load_iris` (UCI Iris) |
| California Housing | `sklearn.datasets.fetch_california_housing` (StatLib), đã lưu CSV để chạy offline |
| Sonar | UCI Connectionist Bench; CSV theo liên kết trong sách: <https://raw.githubusercontent.com/jbrownlee/Datasets/master/sonar.csv> |
| Ionosphere | UCI Ionosphere; CSV theo liên kết trong sách: <https://raw.githubusercontent.com/jbrownlee/Datasets/master/ionosphere.csv> |

Các bộ dữ liệu công khai, kích thước nhỏ, dùng cho học tập. File CSV trong `data/` được phép chia sẻ.

## Môi trường và chạy lại

- Conda `deep_learning`: `D:\anaconda3\envs\deep_learning\python.exe`
- PyTorch 2.14.0 CPU, scikit-learn, pandas, numpy, matplotlib, tqdm.

```powershell
$env:PYTHONIOENCODING = "utf-8"
Set-Location -LiteralPath "D:\workspace\DeepLearning_DDU1231\[Thực hành] MLP Param Finetune"
& "D:\anaconda3\envs\deep_learning\python.exe" -m nbconvert `
  --to notebook --execute --inplace `
  --ExecutePreprocessor.timeout=1200 `
  --ExecutePreprocessor.kernel_name=deep_learning mlp_finetune.ipynb
```

Chưa commit/push. Tài liệu gốc trong `06 - MLP và Mạng học sâu/` và các bài đã hoàn thành
khác không bị sửa.

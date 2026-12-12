# Iris — [Thực hành] Làm quen với quy trình máy học (đã hoàn thành)

Thư mục này chứa bản thực hành Iris, sao chép từ tài liệu gốc trong `[Thực hành] Làm quen với quy trình máy học/iris/{eda,preprocessing,models}`.
Tài liệu gốc không bị sửa.

## Cấu trúc

```
work/
├── data/                 # iris.csv và iris.names (bản sao)
├── eda/                  # EDA đã chạy + hình tham khảo
├── preprocessing/        # chia train/test, mã hóa nhãn, MinMax + Standard
├── models/               # model1 (StandardScaler), model2 (MinMaxScaler)
├── exps/                 # scaler, encoder, dữ liệu trung gian, mô hình, điểm test
├── reports/              # 4 file HTML kết quả
├── results_summary.csv   # tổng hợp accuracy trên tập test
└── README.md
```

## Quy trình 6 bước

1. **Define:** phân loại 3 loài Iris từ 4 đặc trưng số.
2. **Prepare:** nạp `iris.csv` (150 dòng), chia 67/33 → 100 train / 50 test.
3. **Summarize:** EDA thống kê + trực quan; phát hiện 3 dòng trùng, không có missing.
4. **Prepare data:** loại trùng trên train, `LabelEncoder`, tạo hai phiên bản MinMax và Standard.
5. **Evaluate/Improve:** 6 baseline (LR, LDA, KNN, CART, NB, SVM), 5-fold CV, tuning KNN/SVM.
6. **Finalize:** chọn mô hình theo CV, lưu `best_model.joblib`, đánh giá test, xuất bảng điểm.

## Kết quả trên tập test (50 mẫu)

| Thí nghiệm | Baseline tốt nhất | Tuned KNN | Tuned SVM | Mô hình chọn theo CV |
|---|---|---|---|---|
| StandardScaler | 0.98 (LR/LDA/KNN/CART/SVM) | 0.96 | 0.96 | SVM, CV 0.97 → test 0.96 |
| MinMaxScaler | 0.98 (LDA/KNN/CART/SVM) | 0.98 | 0.98 | SVM, CV 0.97 → test 0.98 |

- MinMax ổn định hơn trên tập test nhỏ này; Standard vẫn cho baseline 0.98.
- Chênh lệch 0.02 tương đương 1/50 mẫu, không nên kết luận quá mạnh.
- Chi tiết: `exps/result1_*/test_scores.csv` và `results_summary.csv`.

## Lỗi đã sửa

1. Bỏ `google.colab.drive.mount` và đường dẫn `/content/drive/...`; dùng `Path.cwd()`.
2. Thay `np.int` (đã bị xóa khỏi NumPy) bằng `int`.
3. Sửa cell ghi `df_minmax` vào `df_standard.xlsx` → ghi đúng `df_standard`.
4. Tạo đủ `exps/data` trước khi ghi Excel; thêm kiểm tra MinMax/Standard.
5. Sửa `df_dataset` không tồn tại trong notebook preprocessing → dùng `df_org`.
6. Bỏ cell shell `!rm` / `!jupyter nbconvert` không chạy trên Windows; xuất HTML bằng nbconvert bên ngoài.
7. Bỏ vòng lặp K-fold thủ công trùng với `cross_val_score` để notebook gọn hơn.
8. Thêm `numeric_only=True` cho `DataFrame.corr()` (pandas 3).
9. Chuẩn hóa ID cell và metadata kernel `deep_learning`.

## Chạy lại

```powershell
$env:PYTHONIOENCODING = "utf-8"
$py = "D:\anaconda3\envs\deep_learning\python.exe"

cd "D:\workspace\DeepLearning_DDU1231\[Thực hành] Làm quen với quy trình máy học\iris\work\eda"
& $py -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=deep_learning eda.ipynb

cd "..\preprocessing"
& $py -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=deep_learning preprocessing.ipynb

cd "..\models"
& $py -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=deep_learning model1.ipynb
& $py -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=deep_learning model2.ipynb
```

Môi trường đã cài thêm `seaborn 0.13.2`, `openpyxl 3.1.5`. Không commit/push.

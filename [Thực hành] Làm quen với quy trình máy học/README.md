# [Thực hành] Làm quen với quy trình máy học

Bài thực hành áp dụng quy trình 6 bước trong **Part III — Projects** của sách
*Machine Learning Mastery With Python* cho 3 bài toán: Iris, Titanic và FER2013.

> Trạng thái: cả 3 bài đã hoàn thành.

## Tổng hợp kết quả

| Bài | Dữ liệu | Cách làm | Kết quả chính |
|---|---|---|---|
| **Iris** | 150 dòng, 3 lớp; 99 train / 50 test sau làm sạch | 6 baseline (LR, LDA, KNN, CART, NB, SVM), 5-fold CV, tuning KNN/SVM; so sánh StandardScaler và MinMaxScaler | Test **0.98** với MinMax; mô hình chọn theo CV là SVM, test 0.96 (Standard) / 0.98 (MinMax) |
| **Titanic** | 891 train / 418 test | `Pipeline` + `ColumnTransformer`, 4 mô hình, 5-fold Stratified CV, tuning nhẹ | CV **0.8301**; validation **0.8156**; `submission.csv` 418 dòng |
| **FER2013** | 28.709 train / 3.589 validation / 3.589 test | CNN nhỏ PyTorch (3 khối conv), 25 epoch trên CPU | Test **61.69%**; macro F1 **0.5099** |

Chi tiết và hạn chế của từng bài: xem [TONG_HOP_KET_QUA.md](TONG_HOP_KET_QUA.md).

## Cấu trúc

```
[Thực hành] Làm quen với quy trình máy học/
├── README.md
├── TONG_HOP_KET_QUA.md
├── iris/
│   └── work/          # notebook EDA, preprocessing, model1/model2 + kết quả
├── titanic/
│   └── work/          # notebook 6 bước + submission.csv + kết quả
└── fer13/
    └── work/          # notebook CNN + figures + outputs + báo cáo HTML
```

Mỗi bài có `README.md` riêng trong thư mục `work/`:
[Iris](<iris/work/README.md>), [Titanic](<titanic/work/README.md>),
[FER13](<fer13/work/README.md>).

Các thư mục ngoài `work/` chứa tư liệu tham khảo và dữ liệu gốc của từng bài.

## Môi trường

- Conda `deep_learning`, Python 3.12.14.
- numpy, pandas, scipy, scikit-learn, matplotlib, seaborn, openpyxl, joblib,
  torch 2.14.0 (CPU), torchvision, jupyter/nbconvert.
- Máy không có CUDA; FER13 huấn luyện trên CPU khoảng 14 phút.

## Dữ liệu

- Iris: `iris/work/data/iris.csv`.
- Titanic: `titanic/work/data/{train,test,gender_submission}.csv`.
- FER2013: `fer13/work/data/fer2013/fer2013.csv`, MD5
  `f8428a1edbd21e88f42c73edd2a14f95`; hướng dẫn tải trong
  [README FER13](<fer13/work/README.md>).

## Chạy notebook

Từ thư mục này:

```cmd
conda activate deep_learning
jupyter lab
```

Mở notebook trong `iris/work`, `titanic/work` hoặc `fer13/work` và chọn kernel
`Python (deep_learning)`.

Có thể chạy không giao diện bằng `nbconvert`; mỗi README trong `work/` có lệnh tương ứng.

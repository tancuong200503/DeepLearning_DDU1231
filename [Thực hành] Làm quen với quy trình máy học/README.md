# [Thực hành] Làm quen với quy trình máy học

Bài thực hành áp dụng quy trình 6 bước trong **Part III — Projects** của sách
*Machine Learning Mastery With Python* cho 3 bài toán: Iris, Titanic và FER2013.

> Trạng thái: **cả 3 bài đã hoàn thành**. Đây là bài thực hành, không phải Lab03 chính thức.
> Tài liệu gốc của giảng viên trong `../02 - Qui trình học sâu (17 tháng 09)/`
> được giữ nguyên và không đưa vào Git.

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
├── .gitignore
├── iris/
│   └── work/          # notebook EDA, preprocessing, model1/model2 + kết quả
├── titanic/
│   └── work/          # notebook 6 bước + submission.csv + kết quả
└── fer13/
    └── work/          # notebook CNN + figures + outputs + báo cáo HTML
```

Mỗi bài đều có `README.md` riêng trong thư mục `work/`:
[Iris](<iris/work/README.md>), [Titanic](<titanic/work/README.md>),
[FER13](<fer13/work/README.md>).

Thư mục gốc `iris/{data,eda,preprocessing,models,exps}`, `titanic/*.csv` và
`fer13/{Fer13,*.ipynb,*.html}` là tài liệu/demo gốc, được giữ nguyên trên máy
nhưng không đưa vào Git.

## Môi trường

- Conda `deep_learning`: `D:\anaconda3\envs\deep_learning\python.exe`
- Python 3.12.14; numpy, pandas, scipy, scikit-learn, matplotlib, seaborn,
  openpyxl, joblib, torch 2.14.0 (CPU), torchvision, jupyter/nbconvert.
- Máy không có CUDA; FER13 vẫn huấn luyện được trên CPU trong khoảng 14 phút.

## Dữ liệu và Git

- FER2013: `fer13/work/data/fer2013/fer2013.csv` (287 MB) — **không commit**;
  MD5 `f8428a1edbd21e88f42c73edd2a14f95`, hướng dẫn tải trong
  [README FER13](<fer13/work/README.md>).
- `.gitignore` loại trừ: dữ liệu FER2013, file tải về, ZIP, PDF, tài liệu gốc
  của giảng viên, checkpoint `.pt`/`.joblib`, cache và `desktop.ini`.
- Giữ lại: notebook, mã nguồn, CSV kết quả, JSON metric, hình ảnh và báo cáo HTML.

## Chạy lại

Mỗi README trong `work/` có lệnh `nbconvert` tương ứng. Không cần chạy lại
để xem kết quả: notebook đã lưu output và báo cáo HTML đã được tạo.

Không commit/push tự động.

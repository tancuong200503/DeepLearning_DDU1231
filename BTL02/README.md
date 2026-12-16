# BTL02 – Nhận dạng biểu cảm khuôn mặt trên FER2013 bằng CNN

Nhóm thực hiện: Đinh Quang Minh (3123580024), Dương Tấn Cường (3123580004), Lê Thành Duy (3123580007) – lớp DDU1231. Giảng viên hướng dẫn: TS. Đỗ Như Tài.

Bài toán phân loại ảnh khuôn mặt xám $48\times48$ vào 7 biểu cảm: angry, disgust, fear, happy, neutral, sad, surprise. Toàn bộ mã nguồn dùng PyTorch và chạy trên CPU.

## File hiện có

- `notebooks/EDA.ipynb`: khảo sát phân bố lớp, ảnh mẫu, kích thước, độ sáng/tương phản và trọng số lớp.
- `notebooks/cnn_fer.ipynb`: pipeline chính gồm nạp dữ liệu, chia train/validation/test, CNN baseline, 11 cấu hình thí nghiệm, huấn luyện mô hình cuối 3 seed, đánh giá test và trực quan bộ lọc/bản đồ đặc trưng.
- `report/report.pdf`: báo cáo đầy đủ 10 trang.
- `report/report.tex`: nguồn LaTeX của báo cáo.
- `report/figures/`: các file nguồn/hình của báo cáo (`kien_truc_visualtorch.png`, `mau_khuon_mat.png`, `mo_hinh_baseline.pdf/.png/.tex`, `mo_hinh_baseline_3d.pdf/.png/.tex`, `ve_kien_truc_visualtorch.py`).
- `Emotion_Recognition.pdf`: slide đề bài gốc, giữ trên máy nhưng không đưa lên Git.
- `README.md`, `.gitignore`.

## Kết quả chính

Dữ liệu FER2013 gồm 28.709 ảnh train và 7.178 ảnh test; tập train được tách stratified 10% làm validation (25.838 ảnh train / 2.871 ảnh validation).

| Mô hình | Accuracy | Macro F1 |
|---|---|---|
| Baseline 3 khối (validation) | 0,5385 | — |
| Mô hình cuối 4 khối + augmentation, 3 seed (validation) | **0,6525 ± 0,0071** | **0,6062 ± 0,0091** |
| Baseline (test) | 0,5237 | 0,4278 |
| Mô hình cuối, seed 44 (test) | **0,6503** | **0,6237** |

Cấu hình tốt nhất trong nhóm thí nghiệm 18 epoch là A4 (4 khối 32-64-128-256) với validation accuracy 0,5890. Mô hình cuối dùng A4 + augmentation, huấn luyện tối đa 40 epoch và chọn seed 44 theo validation để đánh giá test một lần. Chi tiết thí nghiệm, nhận xét và trực quan nằm trong `report/report.pdf`.

## Dữ liệu và chạy lại

Không có dữ liệu ảnh trong gói ZIP. Chạy lại notebook cần đặt FER2013 tại `data/` trong thư mục bài với cấu trúc `data/train/<lớp>/*.jpg` và `data/test/<lớp>/*.jpg`, trong đó `<lớp>` gồm `angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`, `surprise`.

```cmd
conda activate deep_learning
cd "BTL02"
jupyter lab
```

Chọn kernel Python có PyTorch (ví dụ `deep_learning`). Notebook tự động tạo `experiments/cache`, `experiments/logs`, `experiments/models` và `experiments/figures` khi chạy; chạy đầy đủ `cnn_fer.ipynb` sẽ huấn luyện lại toàn bộ mô hình trên CPU và mất nhiều giờ.

## File còn thiếu

Gói bài hiện có không kèm:

- Thư mục `experiments/` được nhắc trong báo cáo: `runs.csv`, `final_seeds.csv`, `model_log.md`, `logs/*_history.csv`, `models/*.pt`, `figures/*`.
- Slide trình bày của nhóm và tài liệu phân công thành viên; chỉ có danh sách tác giả trên báo cáo và slide đề bài `Emotion_Recognition.pdf`.
- Một số hình/logo mà `report/report.tex` tham chiếu (`SGU-LOGO.png`, `eda_01_phan_bo_lop.png`, `gd3_01_so_sanh_val_acc.png`, `gd4_01_confusion_test.png`, `gd5_01_filter_conv1.png`, `gd5_02_filter_conv23.png`, `gd5_03_feature_maps.png`). Báo cáo PDF là bản đầy đủ, các hình đã được nhúng sẵn.

## Cấu trúc thư mục

```
BTL02/
├── notebooks/
│   ├── EDA.ipynb
│   └── cnn_fer.ipynb
├── report/
│   ├── report.pdf
│   ├── report.tex
│   └── figures/
├── Emotion_Recognition.pdf   # đề bài gốc, giữ local, không đưa lên Git
├── README.md
└── .gitignore
```

File ZIP gốc và `Emotion_Recognition.pdf` được giữ lại trên máy nhưng bị loại khỏi Git.

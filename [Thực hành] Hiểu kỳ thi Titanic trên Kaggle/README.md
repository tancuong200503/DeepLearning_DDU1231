# Hiểu kỳ thi Titanic trên Kaggle

Bài thực hành riêng cho cuộc thi Kaggle **Titanic - Machine Learning from Disaster**,
dựa trên 4 tài liệu mới của giảng viên trong `02 - Qui trình học sâu (17 tháng 09)`:

- `Titanic_ Machine Learning from Disaster - Rishabh Nimje.pdf`: hướng dẫn Logistic Regression,
  hold-out 30%, accuracy **78.36%**.
- `titanic_pytorch_s1.ipynb`: MLP 2 lớp ẩn (32→16), 100 epoch, có W&B.
- `titanic_pytorch_s2.ipynb`: bản cấu hình hóa, lưu experiment, tuning 3 cấu hình.
- `titanic_demo.zip`: bài mẫu sinh viên (4 mô hình sklearn, CV khoảng 0.83).

Không lặp lại EDA chi tiết đã làm ở bài Titanic trước. Notebook này tái sử dụng
feature engineering cũ và tập trung vào PyTorch + quy trình nộp Kaggle.

## Kết quả thực tế

| Mô hình / đánh giá | Accuracy |
|---|---|
| Logistic Regression (PDF tutorial) | 0.7836 |
| Pipeline sklearn (bài Titanic trước) | 0.8156 |
| **PyTorch MLP — validation nội bộ** | **0.8436** |
| **PyTorch MLP — Kaggle public score** | **0.77511** |

- Đã submit thành công ngày **12/12/2026**, mô tả trên Kaggle:
  `PyTorch MLP - Initial Titanic Submission`.
- Split nội bộ: 712 train / 179 validation (80/20 stratified).
- MLP: 18 đặc trưng sau tiền xử lý, hidden 64→32, dropout, Adam, early stopping.
- Best epoch: **15**; dừng ở epoch 40.
- `submission.csv` dùng checkpoint validation tốt nhất, huấn luyện trên 712 dòng
  (không refit lại toàn bộ 891 dòng).
- `submission.csv`: 418 dòng, **164** dự đoán sống sót / **254** không sống sót.
- So với submission sklearn cũ: 91.39% dự đoán trùng (36/418 khác).

### Vì sao Kaggle thấp hơn validation?

Chênh lệch **84.36% → 77.51%** (khoảng 6,85 điểm phần trăm) là bình thường với Titanic:

- **Validation bị lạc quan:** checkpoint được chọn theo chính 179 mẫu validation
  (early stopping), nên điểm này đã "nhìn thấy" tập đánh giá.
- **Mẫu nhỏ:** 179 mẫu có sai số chuẩn xấp xỉ 2,7 điểm phần trăm; 6,85 điểm
  tương đương khoảng 2,5 lần sai số chuẩn, hoàn toàn có thể xảy ra.
- **Phân phối khác:** validation lấy ngẫu nhiên từ train; test Kaggle có hành khách
  và tỷ lệ sống sót hơi khác. Public leaderboard chỉ chấm một phần của 418 dòng test,
  nên còn thêm nhiễu.
- **Mô hình nhỏ, ít dữ liệu:** MLP 18 đặc trưng, 712 dòng huấn luyện, dễ dao động.
- Điểm 0.77511 khá gần mức Logistic Regression trong PDF (0.7836) và cao hơn
  baseline "nữ sống, nam chết" một chút; đây là kết quả ban đầu hợp lý, không phải lỗi.

## Minh chứng Kaggle

![Kaggle submission](titanic.png)

*Ảnh chụp trang Submissions: `submission.csv`, `PyTorch MLP - Initial Titanic Submission`,
public score **0.77511**, ngày 12/12/2026.*

## Cấu trúc

```
[Thực hành] Hiểu kỳ thi Titanic trên Kaggle/
├── kaggle_titanic_pytorch.ipynb   # notebook chính, đã chạy 12/12 code cell
├── submission.csv                 # file nộp Kaggle (418 dòng)
├── HUONG_DAN_NOP_KAGGLE.md        # hướng dẫn tạo tài khoản, join, submit
├── data/                          # train/test/gender_submission
├── outputs/
│   ├── best_mlp.pt                # checkpoint (không commit)
│   ├── training_history.csv
│   ├── validation_report.txt
│   ├── model_comparison.csv
│   ├── metrics.json
│   └── kaggle_submission.json
├── figures/
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── submission_distribution.png
├── reports/titanic_kaggle.html
├── titanic.png                    # ảnh minh chứng Kaggle
└── README.md
```

## So với notebook mẫu của giảng viên

- Giữ ý tưởng MLP 2 lớp ẩn, `BCEWithLogitsLoss`, Adam, sigmoid + threshold 0.5.
- Dùng 80/20 thay vì 70/30, thêm early stopping và checkpoint tốt nhất.
- Không dùng W&B để tránh phụ thuộc; có thể cài `wandb` và bật lại nếu cần.
- Tái sử dụng `Title`, `FamilySize`, `IsAlone`, `HasCabin` từ bài trước thay vì
  chỉ one-hot các cột cơ bản như PDF.

## Chạy lại

```powershell
$env:PYTHONIOENCODING = "utf-8"
Set-Location -LiteralPath "D:\workspace\DeepLearning_DDU1231\[Thực hành] Hiểu kỳ thi Titanic trên Kaggle"
& "D:\anaconda3\envs\deep_learning\python.exe" -m nbconvert `
  --to notebook --execute --inplace `
  --ExecutePreprocessor.timeout=600 `
  --ExecutePreprocessor.kernel_name=deep_learning kaggle_titanic_pytorch.ipynb
```

## Nộp bài

Xem [HUONG_DAN_NOP_KAGGLE.md](HUONG_DAN_NOP_KAGGLE.md). File `submission.csv` đã được
nộp thành công ngày 12/12/2026 với public score **0.77511**. Notebook không tự động submit.

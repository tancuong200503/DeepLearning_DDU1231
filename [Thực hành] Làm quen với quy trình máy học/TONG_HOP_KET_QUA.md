# Tổng hợp kết quả 3 bài thực hành

Số liệu dưới đây lấy từ các notebook đã chạy thực tế, không dùng kết quả giả.

## 1. Bảng tổng hợp

| Bài | Train / Test | Mô hình chính | Kết quả | File kết quả |
|---|---|---|---|---|
| Iris | 99 / 50 | SVM (chọn theo 5-fold CV), so sánh Standard và MinMax | Test **0.98** (MinMax); Standard 0.96 | `iris/work/results_summary.csv`, `iris/work/exps/result1_*/test_scores.csv` |
| Titanic | 712 / 179 validation; 418 test | GradientBoosting trong Pipeline, 5-fold CV | CV **0.8301**; validation **0.8156** | `titanic/work/submission.csv`, `titanic/work/outputs/model_comparison.csv` |
| FER2013 | 28.709 / 3.589 / 3.589 | CNN 3 khối conv PyTorch, 25 epoch CPU | Test **0.6169**; macro F1 **0.5099** | `fer13/work/outputs/metrics.json`, `fer13/work/outputs/test_classification_report.txt` |

## 2. Iris

- Dữ liệu: 150 dòng, 3 lớp cân bằng; sau chia 67/33 và loại 1 dòng trùng còn 99 train / 50 test.
- Quy trình: EDA → làm sạch → `LabelEncoder` → MinMax/Standard → 6 baseline → 5-fold CV → tuning KNN/SVM → test.
- StandardScaler: baseline tốt nhất 0.98; tuned KNN/SVM 0.96; SVM được chọn theo CV (0.9700) → test 0.96.
- MinMaxScaler: baseline tốt nhất 0.98; tuned KNN/SVM 0.98; SVM được chọn theo CV (0.9700) → test **0.98**.
- Lưu ý: chênh lệch 0.02 tương đương 1/50 mẫu; không nên kết luận quá mức.

## 3. Titanic

- Dữ liệu: 891 dòng có nhãn, 418 dòng test; chia stratified 80/20 → 712 train / 179 validation.
- Pipeline: `SimpleImputer` + `StandardScaler`/`OneHotEncoder` + classifier; mọi tham số chỉ fit trên train từng fold.
- Đặc trưng thêm: `Title`, `FamilySize`, `IsAlone`, `HasCabin`.
- 5-fold Stratified CV:

| Mô hình | CV mean | CV std | Validation |
|---|---|---|---|
| GradientBoosting | 0.8301 | 0.0302 | 0.8156 |
| RandomForest | 0.8273 | 0.0250 | 0.8045 |
| LogisticRegression | 0.8273 | 0.0315 | 0.8324 |
| KNeighbors | 0.8090 | 0.0147 | 0.8045 |

- Chọn theo CV: **GradientBoosting** (`learning_rate=0.1`, `n_estimators=100`).
- `submission.csv`: 418 dòng, 150 dự đoán sống sót / 268 không; đúng thứ tự `PassengerId`.
- Lưu ý: LogisticRegression có validation cao hơn nhưng CV thấp hơn; bài chọn theo CV đúng quy trình.

## 4. FER2013

- Dữ liệu: 28.709 train / 3.589 validation (`PublicTest`) / 3.589 test (`PrivateTest`).
- Split và nhãn giống demo giảng viên; dùng CNN nhỏ thay VGG16/ResNet50/InceptionV3.
- Kiến trúc: 3 khối `Conv2d → BatchNorm → ReLU → MaxPool` (32→64→128), flatten + FC 256 + dropout 0.4; ~1,27 triệu tham số.
- Huấn luyện: Adam, `ReduceLROnPlateau`, 25 epoch, CPU 16 thread, khoảng 14 phút.
- Best validation accuracy: **0.5913** (epoch 24).
- Test accuracy: **0.6169 (61.69%)**; macro F1: **0.5099**.
- F1 theo lớp: Angry 0.5332, Disgust 0.0000, Fear 0.3386, Happy 0.8478,
  Sad 0.5092, Surprise 0.7220, Neutral 0.6188.
- `Disgust` chỉ có 436 ảnh train nên mô hình không dự đoán được lớp này;
  đây là hạn chế của dữ liệu, không phải lỗi notebook.

## 5. Kết quả và báo cáo cần giữ

- Iris: 4 notebook, `results_summary.csv`, `test_scores.csv`, hình/báo cáo HTML.
- Titanic: notebook, `submission.csv`, `model_comparison.csv`,
  `classification_report.txt`, confusion matrix, báo cáo HTML.
- FER2013: notebook, `training_history.csv`, `metrics.json`,
  `test_classification_report.txt`, 5 hình, báo cáo HTML.

Không commit dữ liệu FER2013 (287 MB), file tải về, checkpoint `.pt`/`.joblib`
hoặc tài liệu gốc của giảng viên. Xem `.gitignore` ở thư mục gốc bài thực hành
và `.gitignore` trong `fer13/work/`.

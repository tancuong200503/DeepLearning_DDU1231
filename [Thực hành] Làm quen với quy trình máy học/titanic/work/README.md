# Titanic — [Thực hành] Làm quen với quy trình máy học (đã hoàn thành)

Notebook xây dựng theo quy trình 6 bước của *Machine Learning Mastery With Python*
(Part III — Projects), dùng dữ liệu Kaggle Titanic trong `data/`.

## Cấu trúc

```
work/
├── titanic.ipynb          # notebook chính, đã chạy đầy đủ
├── data/                  # train.csv, test.csv, gender_submission.csv (bản sao)
├── outputs/
│   ├── best_model.joblib
│   ├── model_comparison.csv
│   ├── classification_report.txt
│   └── confusion_matrix.png
├── reports/titanic.html   # báo cáo HTML
├── submission.csv         # 418 dòng, đúng định dạng Kaggle
└── README.md
```

## Quy trình

1. **Define:** phân loại nhị phân `Survived` từ thông tin hành khách.
2. **Summarize:** EDA missing value, tỷ lệ sống sót, quan hệ với giới tính/hạng vé/cảng, tuổi, giá vé.
3. **Prepare:** tạo `Title`, `FamilySize`, `IsAlone`, `HasCabin`; chia 80/20 stratified.
4. **Evaluate:** 4 pipeline (LogisticRegression, RandomForest, GradientBoosting, KNeighbors),
   5-fold Stratified CV; validation 20% chỉ dùng báo cáo.
5. **Improve:** `GridSearchCV` với lưới nhỏ cho mô hình có CV cao nhất.
6. **Finalize:** fit lại trên toàn bộ 891 dòng, dự đoán 418 dòng test, xuất `submission.csv`.

Mọi bước `SimpleImputer`, `StandardScaler`, `OneHotEncoder` đều nằm trong `Pipeline`,
chỉ fit trên tập train của từng fold — không dùng validation/test để học tham số.

## Kết quả

| Mô hình | CV mean | CV std | Validation |
|---|---|---|---|
| GradientBoosting | 0.8301 | 0.0302 | 0.8156 |
| RandomForest | 0.8273 | 0.0250 | 0.8045 |
| LogisticRegression | 0.8273 | 0.0315 | **0.8324** |
| KNeighbors | 0.8090 | 0.0147 | 0.8045 |
| GradientBoosting (tuned) | 0.8301 | 0.0302 | 0.8156 |

- Mô hình chọn theo CV: **GradientBoosting**, tham số tốt nhất
  `learning_rate=0.1`, `n_estimators=100`.
- Validation accuracy: **0.8156** (146/179 đúng); classification report:
  precision/recall cho lớp sống sót lần lượt 0.80/0.70.
- Lưu ý: LogisticRegression có validation cao hơn (0.8324) nhưng CV thấp hơn một chút.
  Việc chọn theo CV là đúng quy trình; chênh lệch trên tập nhỏ không đủ để kết luận.
- `submission.csv`: 418 dòng, 150 dự đoán sống sót / 268 không sống sót;
  `PassengerId` trùng thứ tự `gender_submission.csv`, giá trị chỉ gồm 0/1.

## Chạy lại

```powershell
$env:PYTHONIOENCODING = "utf-8"
cd "D:\workspace\DeepLearning_DDU1231\[Thực hành] Làm quen với quy trình máy học\titanic\work"
& "D:\anaconda3\envs\deep_learning\python.exe" -m nbconvert `
  --to notebook --execute --inplace `
  --ExecutePreprocessor.kernel_name=deep_learning titanic.ipynb
```

Không commit/push. Dữ liệu gốc trong `[Thực hành] Làm quen với quy trình máy học/titanic/*.csv` và bài Iris không bị sửa.

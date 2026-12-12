# Hướng dẫn nộp bài Titanic lên Kaggle

## Kết quả đã nộp

- Ngày nộp: **12/12/2026**
- File: `submission.csv`
- Mô tả trên Kaggle: `PyTorch MLP - Initial Titanic Submission`
- **Public score: 0.77511 (77.511%)**
- Validation nội bộ: 0.8436 (84.36%)
- Ảnh minh chứng: `titanic.png`

Chênh lệch validation/Kaggle được giải thích trong `README.md` (validation bị lạc quan
do chọn checkpoint trên chính tập validation, mẫu nhỏ, test Kaggle khác phân phối).

## 1. Tạo tài khoản Kaggle

1. Mở <https://www.kaggle.com> → **Register**.
2. Đăng ký bằng Google/GitHub hoặc email.
3. Xác minh email.
4. Một số cuộc thi yêu cầu xác minh số điện thoại; làm theo hướng dẫn ở trang
   **Settings → Phone verification** nếu Kaggle yêu cầu.

## 2. Tham gia cuộc thi Titanic

1. Mở <https://www.kaggle.com/c/titanic>.
2. Vào tab **Rules**.
3. Bấm **Join Competition** và chấp nhận điều lệ.
4. Vào tab **Data** để tải:
   - `train.csv`
   - `test.csv`
   - `gender_submission.csv`

Dữ liệu đã có sẵn trong `data/`, không cần tải lại nếu không muốn.

## 3. Tạo file submission

Chạy notebook `kaggle_titanic_pytorch.ipynb`. File cần nộp được tạo tại:

```text
[Thực hành] Hiểu kỳ thi Titanic trên Kaggle/submission.csv
```

Kiểm tra nhanh:

```powershell
Set-Location -LiteralPath "D:\workspace\DeepLearning_DDU1231\[Thực hành] Hiểu kỳ thi Titanic trên Kaggle"
Get-Content submission.csv -TotalCount 5
(Get-Content submission.csv | Measure-Object -Line).Lines   # phải là 419 (418 dòng + header)
```

Yêu cầu định dạng:
- Đúng 2 cột: `PassengerId`, `Survived`.
- 418 dòng dữ liệu.
- `PassengerId` trùng thứ tự với `test.csv` / `gender_submission.csv`.
- `Survived` chỉ gồm `0` hoặc `1`.

## 4. Nộp trên web

1. Vào trang competition → tab **Submit Predictions**.
2. Upload `submission.csv`.
3. Nhập mô tả ngắn, ví dụ:
   `PyTorch MLP 64-32, early stopping, feature engineering Title/FamilySize`.
4. Bấm **Submit**.
5. Chờ vài giây đến vài phút, xem điểm ở **My Submissions**.

Kaggle thường giới hạn số lần nộp mỗi ngày; xem mục **Rules** hoặc
**My Submissions** để biết giới hạn hiện tại.

## 5. Nộp bằng Kaggle CLI (tùy chọn)

```powershell
pip install kaggle
```

Tạo API token: Kaggle → **Settings → API → Create New Token**, tải `kaggle.json`,
đặt vào `C:\Users\<tên-bạn>\.kaggle\kaggle.json`.

```powershell
Set-Location -LiteralPath "D:\workspace\DeepLearning_DDU1231\[Thực hành] Hiểu kỳ thi Titanic trên Kaggle"
kaggle competitions submit -c titanic -f submission.csv -m "PyTorch MLP baseline"
```

Không commit `kaggle.json` hoặc token lên Git.

## 6. Đọc và giải thích kết quả

- Điểm Kaggle của Titanic là **accuracy**: tỷ lệ hành khách trong tập test được
  dự đoán đúng.
- **Public leaderboard** dùng một phần dữ liệu test; **Private leaderboard** dùng
  phần còn lại và có ý nghĩa cuối cùng.
- Điểm public có thể chênh lệch so với validation nội bộ vì:
  - validation chỉ có 179 mẫu;
  - tập test có phân phối hơi khác;
  - public/private split khác nhau.
- Kết quả tham khảo:
  - PDF Logistic Regression: validation **0.7836**.
  - Pipeline sklearn bài trước: validation **0.8156**.
  - PyTorch MLP bài này: validation **0.8436**.
- Không nên chọn mô hình chỉ vì public score cao hơn vài phần nghìn; đó có thể là
  overfit leaderboard.

Thông tin đã ghi lại cho lần nộp này:
- public score: **0.77511**;
- ngày nộp: **12/12/2026**;
- mô tả: `PyTorch MLP - Initial Titanic Submission`;
- validation 0.8436 cao hơn public score 6,85 điểm — xem giải thích trong `README.md`.

## 7. Lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| `Submission has wrong number of rows` | Phải có đúng 418 dòng dữ liệu |
| `Missing column` | Đúng cột `PassengerId,Survived` |
| `Survived must be 0 or 1` | Ép kiểu `astype(int)`, không dùng xác suất |
| `PassengerId mismatch` | Lấy `PassengerId` trực tiếp từ `test.csv` |
| Không thấy nút Submit | Chưa Join Competition hoặc chưa chấp nhận Rules |

Không có bước nào trong notebook tự động gửi bài lên Kaggle.

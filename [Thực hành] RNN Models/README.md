# Thực hành RNN Models — Chapter 27–28

Notebook bám sát **DLPytorch - Chapter 27-28 - RNN Model.pdf**:

- **Chương 27:** LSTM dự đoán chuỗi thời gian Airline Passengers.
- **Chương 28:** sinh văn bản mức ký tự bằng LSTM trên *Alice's Adventures in Wonderland*.

## Cấu hình

| Phần | Trong sách | Trong notebook |
|---|---|---|
| Airline lookback | 4 | 4 |
| Airline epoch | 2000 | 2000 |
| Text corpus | toàn bộ ~144k ký tự | **40k ký tự đầu** |
| Sequence length | 100 | **40** |
| Hidden size | 256 | **128** |
| Số lớp LSTM | 1 và 2 | 1 và 2 |
| Text epoch | 40 | **10 mỗi mô hình** |
| Sinh văn bản | 1000 ký tự | **300 ký tự** |

Các điều chỉnh trên để huấn luyện trên CPU trong thời gian hợp lý. Vì giảm dữ liệu,
sequence length và số epoch, văn bản sinh ra sẽ thô và lặp hơn ví dụ trong sách.

## Kết quả thực tế

### Airline Passengers

| Chỉ số | Giá trị |
|---|---|
| Lookback | 4 tháng |
| Epoch | 2000 |
| Train RMSE | **19.2905** |
| Test RMSE | **76.2014** |

Chuỗi không được detrend/chuẩn hóa (giống sách), nên RMSE test còn cao.

### Sinh văn bản

| Mô hình | Cross-entropy cuối |
|---|---|
| LSTM 1 lớp, hidden 128 | **2.7598** |
| LSTM 2 lớp, hidden 128, dropout 0.2 | **2.5724** |

- Mô hình 2 lớp có loss thấp hơn sau 10 epoch.
- Văn bản sinh ra từ prompt `"made her feel very sleepy and stupid), w"` vẫn còn lặp cụm
  (`"the was io the"`) do chưa đủ dữ liệu/epoch; đây là hạn chế của cấu hình rút gọn.
- Nội dung đầy đủ lưu tại `outputs/generated_text.txt`.

## Cấu trúc

```
[Thực hành] RNN Models/
├── rnn_models.ipynb            # notebook chính, đã chạy 9/9 code cell
├── data/
│   ├── airline-passengers.csv
│   └── wonderland.txt
├── outputs/
│   ├── airline_rmse.csv
│   ├── results_summary.json
│   ├── results_summary.csv
│   └── generated_text.txt
├── checkpoints/
│   └── char_lstm_2layers.pth   # checkpoint cục bộ
├── figures/
│   ├── airline_timeseries.png
│   ├── airline_prediction.png
│   └── text_lstm_loss.png
├── reports/rnn_models.html
└── README.md
```

## Nguồn dữ liệu

- Airline Passengers: chuỗi 144 tháng (1949–1960), CSV theo liên kết trong sách:
  <https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv>.
- Alice's Adventures in Wonderland: Project Gutenberg eBook #11:
  <https://www.gutenberg.org/ebooks/11>. Bản plain text dùng để tạo
  `data/wonderland.txt`; header/footer Gutenberg đã được loại bỏ.

Dữ liệu công khai, kích thước nhỏ, dùng cho học tập.

## Môi trường và chạy notebook

Conda `deep_learning`, Python 3.12.14; PyTorch 2.14.0 CPU, pandas, numpy, matplotlib.

```cmd
conda activate deep_learning
jupyter lab
```

Mở `rnn_models.ipynb` với kernel `Python (deep_learning)`.

Hoặc chạy không giao diện:

```cmd
conda activate deep_learning
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 --ExecutePreprocessor.kernel_name=deep_learning rnn_models.ipynb
```

Code tự chọn CUDA nếu có và quay về CPU nếu không.

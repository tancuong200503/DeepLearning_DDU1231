# Thực hành Building Transformer from Scratch

Notebook `transformer_from_scratch.ipynb` bám sát tài liệu **Building Transformer Models with Attention** (Chương 13–22) và triển khai các thành phần Transformer từ đầu bằng PyTorch, không dùng `nn.Transformer` hay `nn.MultiheadAttention`.

## Nội dung đã triển khai

- **Chương 13:** Positional Encoding bằng công thức sin/cos (NumPy), kiểm tra ma trận nhỏ và trực quan hóa.
- **Chương 14:** Embedding kết hợp Positional Encoding.
- **Chương 15:** Scaled Dot-Product Attention.
- **Chương 16:** Multi-Head Attention tự cài đặt các phép chiếu Q/K/V, chia head và ghép output.
- **Chương 17–18:** Position-wise Feed-Forward, Add & Norm, Encoder/Decoder layer và stack.
- **Chương 19:** Padding mask, look-ahead mask và ghép Encoder–Decoder thành Transformer hoàn chỉnh.
- **Chương 20–21:** Tiền xử lý cặp câu Anh–Đức, tokenizer, masked loss/accuracy, Noam learning-rate schedule, huấn luyện và theo dõi validation loss.
- **Chương 22:** Nạp checkpoint có validation loss thấp nhất và dịch thử bằng greedy decoding.

## Cấu hình rút gọn cho CPU laptop

| Tham số | Trong sách | Trong notebook |
|---|---|---|
| Số câu | 10.000 | **3.000** (2.400 train / 300 val / 300 test) |
| `d_model` | 512 | **128** |
| Số head `h` | 8 | **4** |
| `d_k`, `d_v` | 64 | **32** |
| `d_ff` | 2048 | **256** |
| Số lớp `n` | 6 | **2** |
| Epoch | 20 | **12** |
| Batch size | 64 | 64 |
| Dropout | 0.1 | 0.1 |
| Warmup steps | 4000 | **400** |

Lý do rút gọn: môi trường chỉ có CPU, cấu hình gốc mất nhiều thời gian huấn luyện. Ngoài ra, notebook tách 80/10/10 và fit tokenizer trên tập train; validation/test dùng chung tokenizer của train. Warmup giảm còn 400 bước vì số bước cập nhật ít hơn nhiều so với cấu hình gốc. Notebook dùng Adam (`betas=(0.9, 0.98)`, `eps=1e-9`) và gradient clipping 1.0.

## Kết quả thực tế

- Vocab: encoder **1.297** token, decoder **1.828** token.
- Độ dài chuỗi sau khi bỏ token start/eos: encoder **6**, decoder **10**.
- Số tham số model: **1.298.340**.
- Thời gian huấn luyện 12 epoch trên CPU: khoảng **22 giây**.

| Chỉ số | Giá trị |
|---|---|
| Best validation loss (epoch 6) | **3.6796** |
| Train loss / accuracy (epoch 12) | 1.1540 / 0.7160 |
| Validation loss / accuracy (epoch 12) | 4.0808 / 0.4965 |
| Test loss / accuracy | **3.4756 / 0.5069** |

Nhận xét: train loss giảm đều nhưng validation loss tăng sau epoch 6, cho thấy model bắt đầu overfit với tập train nhỏ. Test accuracy theo token đạt khoảng 50,7%, chủ yếu nhờ các từ phổ biến; chất lượng dịch còn hạn chế do giảm dữ liệu, kích thước model và số epoch.

Một vài câu dịch thử trên tập test:

| Câu tiếng Anh | Đáp án tiếng Đức | Model dự đoán |
|---|---|---|
| this is my car | das ist mein auto | das ist mein auto `<eos>` |
| i love beef | ich liebe rindfleisch | ich liebe die tur `<eos>` |
| i cant remember | ich kann mich nicht erinnern | ich kann nicht ich nicht `<eos>` |
| tom is sleeping | tom schlaft | tom ist am leben `<eos>` |

## Cấu trúc thư mục

```
[Thực hành] Building Transformer from Scratch/
├── transformer_from_scratch.ipynb   # notebook chính, đã chạy đủ code cell
├── data/
│   └── english-german-both.pkl      # dataset (không đưa vào Git)
├── outputs/
│   ├── training_history.csv
│   ├── sample_translations.csv
│   └── results_summary.json
├── figures/
│   ├── positional_encoding.png
│   └── loss_curves.png
├── checkpoints/
│   └── transformer_best.pt          # checkpoint tốt nhất (không đưa vào Git)
├── reports/
│   └── transformer_from_scratch.html
├── README.md
└── .gitignore
```

## Nguồn dữ liệu

- `english-german-both.pkl`: 10.000 cặp câu Anh–Đức đã làm sạch, từ kho lưu trữ `Rishav09/Neural-Machine-Translation-System` trên GitHub (đường dẫn được ghi trong PDF).
- Notebook chọn 3.000 cặp câu đầu sau khi hoán vị với seed 42. Nếu file chưa có trong `data/`, notebook tự tải về khi chạy.

## Môi trường và chạy lại

Conda `deep_learning`, Python 3.12.14, PyTorch 2.14.0+cpu, NumPy, pandas, matplotlib. Không cần `torchtext`.

Mở notebook:

```cmd
conda activate deep_learning
cd "[Thực hành] Building Transformer from Scratch"
jupyter lab
```

Mở `transformer_from_scratch.ipynb` với kernel `Python (deep_learning)`.

Hoặc chạy không giao diện (từ thư mục bài thực hành):

```cmd
conda activate deep_learning
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 --ExecutePreprocessor.kernel_name=deep_learning transformer_from_scratch.ipynb
python -m nbconvert --to html transformer_from_scratch.ipynb --output-dir reports --output transformer_from_scratch.html
```

Chạy lại sẽ ghi đè `outputs/`, `figures/` và checkpoint trong `checkpoints/`.

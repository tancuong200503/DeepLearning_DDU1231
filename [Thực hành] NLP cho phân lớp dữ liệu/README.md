# Thực hành NLP cho phân lớp dữ liệu

Nội dung thực hành theo 4 tài liệu:

- **NLP Part03 — Data Preparation:** chuẩn hóa, tokenize và làm sạch văn bản.
- **NLP Part04 — Bag of Words:** `CountVectorizer`, `TfidfVectorizer` và MLP trên BoW.
- **NLP Part05 — Word Embedding:** xây dựng vocabulary, `nn.Embedding`, trực quan PCA.
- **NLP Part06 — Text Classification:** Embedding + CNN và Embedding + n-gram CNN.

## Dữ liệu

- Bộ dữ liệu **Movie Review Polarity** (Cornell University):
  <https://www.cs.cornell.edu/people/pabo/movie-review-data/review_polarity.tar.gz>.
- Gồm 1000 review tích cực và 1000 review tiêu cực.
- Chia theo quy ước của bộ dữ liệu:
  - Train: `cv000`–`cv899` (1800 review, 900 positive / 900 negative).
  - Test: `cv900`–`cv999` (200 review, 100 positive / 100 negative).
- Dữ liệu được đặt trong `data/txt_sentoken` (không đưa vào Git).

## Cấu hình

| Thành phần | Cấu hình |
|---|---|
| Làm sạch | Lowercase, bỏ dấu câu/số, bỏ stopwords tiếng Anh, giữ token chữ cái dài ≥ 2 |
| BoW / TF-IDF | `max_features=5000`, `min_df=2`, fit chỉ trên train |
| Vocabulary embedding | Từ xuất hiện ≥ 2 lần trên train, tối đa 24.022 từ |
| Độ dài chuỗi | Theo review dài nhất trong train (1385 token), pad/truncate |
| Embedding | 100 chiều |
| BoW MLP | 5000 → 50 → 1, Adam lr=0.001, 10 epoch, batch 32 |
| Embedding + CNN | Conv1d 32 filter, kernel 8, max-pool 2, dense 10, 10 epoch, batch 32 |
| Embedding + n-gram CNN | Nhánh kernel 4/6/8, embedding dùng chung, dropout 0.5, 7 epoch, batch 16 |

Điều chỉnh so với tài liệu: tài liệu dùng Keras/TensorFlow; notebook dùng PyTorch.
Giới hạn 5000 đặc trưng BoW/TF-IDF để phù hợp CPU; embedding được học từ đầu trên tập train.

## Kết quả trên 200 review test

| Mô hình | Accuracy | F1 |
|---|---|---|
| BoW binary + MLP | **0.9000** | **0.8969** |
| TF-IDF + MLP | 0.8900 | 0.8866 |
| Embedding + CNN | 0.7300 | 0.7216 |
| Embedding + n-gram CNN | 0.6100 | 0.6139 |

Nhận xét:
- BoW/TF-IDF + MLP cao hơn rõ rệt so với embedding CNN học từ đầu.
- Embedding + CNN đạt 0.7300; biến thể n-gram CNN đạt 0.6100 trong cấu hình hiện tại.
- Các vectorizer, vocabulary và độ dài chuỗi đều được xác định từ train; test chỉ được transform.

## Cấu trúc

```
[Thực hành] NLP cho phân lớp dữ liệu/
├── nlp_classification.ipynb     # notebook chính, đã chạy 12/12 code cell
├── data/                        # review_polarity (không đưa vào Git)
├── outputs/
│   ├── results_table.csv
│   └── results_summary.json
├── checkpoints/
│   └── embedding_cnn.pth        # checkpoint cục bộ
├── figures/
│   ├── review_length.png
│   ├── model_comparison.png
│   ├── training_loss.png
│   └── embedding_pca.png
├── reports/nlp_classification.html
└── README.md
```

## Môi trường và chạy notebook

Conda `deep_learning`, Python 3.12.14; PyTorch 2.14.0 CPU, scikit-learn 1.9.1,
nltk 3.10.4, pandas, numpy, matplotlib.

```cmd
conda activate deep_learning
jupyter lab
```

Mở `nlp_classification.ipynb` với kernel `Python (deep_learning)`.

Hoặc chạy không giao diện:

```cmd
conda activate deep_learning
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 --ExecutePreprocessor.kernel_name=deep_learning nlp_classification.ipynb
```

Nếu chưa có `data/txt_sentoken`, tải `review_polarity.tar.gz` vào `data/` rồi giải nén
để có thư mục `data/txt_sentoken/pos` và `data/txt_sentoken/neg`.

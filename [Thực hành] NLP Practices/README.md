# Thực hành NLP Practices

Nội dung thực hành dựa trên `[ThucHanh] NLP.zip` trong thư mục tài liệu môn học.

## Phạm vi thực hành

- **Advanced spaCy:** token hóa, Doc/Span, lexical attributes, POS/dependency/NER,
  Matcher/PhraseMatcher, word vectors, pipeline component, extension và huấn luyện NER nhỏ.
- **Feature Engineering for NLP:** đặc trưng cơ bản, readability, làm sạch/lemmatize,
  POS/NER, BoW/n-gram, TF-IDF, cosine similarity và recommender.
- **Case Study 3 — Document Summarization:** LDA topic modeling và WordCloud trên báo cáo tài chính.
  Phần này được triển khai thêm vì dữ liệu có sẵn và phù hợp với CPU.

**Case Study 1 và Case Study 2** nằm trong thư mục `NLP_Projects` của ZIP nhưng không có
yêu cầu bắt buộc trong các README của tài liệu; đây là các ví dụ mở rộng và được giữ nguyên, chưa triển khai:

- **Case Study 1 — Sentiment trading:** cần dữ liệu giá cổ phiếu từ Yahoo Finance, raw headline data,
  backtest và các thư viện phiên bản cũ (`nltk 3.4`, `textblob 0.15.3`, `spaCy 2.2`, `backtrader`).
- **Case Study 2 — Chatbot:** phụ thuộc `ChatterBot 1.0.5` (không còn tương thích tốt với Python 3.12)
  và cần tải corpus của ChatterBot.

## Chuẩn bị dữ liệu

Giải nén `[ThucHanh] NLP.zip`, sau đó sao chép các file sau vào thư mục `data/`:

- Từ `[Thực hành] 08 - NLP/Feature-Engineering-for-NLP/`:
  `russian_tweets.csv`, `ted.csv`, `fakenews.csv`, `movie_reviews_clean.csv`, `movie_overviews.csv`.
- Từ `[Thực hành] 08 - NLP/NLP_Projects/Case Study 3 - Documents Summarization/`: `Finance10k.txt`.

Cấu trúc `data/` sau khi chuẩn bị gồm 6 file trên. Notebook đọc dữ liệu từ `data/` bằng đường dẫn tương đối.

| File | Kích thước | Nội dung |
|---|---|---|
| `russian_tweets.csv` | 1000 dòng | Tweet để tính đặc trưng cơ bản |
| `ted.csv` | 500 dòng | Transcript TED talks |
| `fakenews.csv` | 100 dòng | Tiêu đề tin thật/giả để đếm POS |
| `movie_reviews_clean.csv` | 1000 dòng | Review phim cho phân lớp cảm xúc |
| `movie_overviews.csv` | 9099 dòng | Overview phim cho recommender |
| `Finance10k.txt` | ~658k ký tự | Báo cáo tài chính cho LDA/WordCloud |

## Cấu hình và điều chỉnh CPU

- spaCy `en_core_web_sm` (POS, NER, pipeline) và `en_core_web_md` (word vectors).
- Làm sạch 50 TED talks đầu để minh họa; BoW tagline dùng 500 tagline đầu.
- Recommender phim dùng 2000 phim đầu tiên thay vì tạo ma trận 9099×9099.
- N-gram sentiment dùng split 70/30 stratified, `CountVectorizer` fit chỉ trên train.
- LDA dùng `max_features=5000`, `min_df=2`, 5 chủ đề, 10 vòng lặp.
- Huấn luyện NER nhỏ 25 vòng trên 6 câu mẫu.

## Kết quả thực tế

| Nội dung | Kết quả |
|---|---|
| Word vectors (`en_core_web_md`) | `dog`–`cat`: 1.000; `pizza`–`pasta`: 1.000; `king`–`queen`: 0.383; `car`–`banana`: 0.175; doc sports/sports 0.962, sports/finance 0.614 |
| NER tự huấn luyện | Loss cuối 107.1915; nhận diện `iPhone X`, `Samsung Galaxy S9` là `GADGET` |
| Tweet | `char_count` trung bình 103.46; hashtag 0.67; mention 0.29 |
| TED | `word_count` trung bình 1987.1 |
| BoW tagline | Raw 1346 chiều → sau lemmatize 987 chiều |
| Sentiment movie review | (1,1): 0.7867; (1,2): 0.7867; (1,3): 0.7967 accuracy |
| TF-IDF TED | 500 × 29158; `cosine_similarity` 0.0386s, `linear_kernel` 0.0371s, chênh lệch tối đa 1.22e-14 |
| Gợi ý phim cho `Toy Story` | Rebel Without a Cause, Malice, Condorman, For Love or Money, Indecent Proposal |
| LDA Finance10k | 5 chủ đề: securities/assets/mortgage; credit/billion/quarter; loans/real/estate; value/income/fair; total/risk/equity |

Kết quả đầy đủ lưu ở `outputs/results_summary.json`, `outputs/ngram_results.csv`,
`outputs/lda_topics.txt`.

## Cấu trúc

```
[Thực hành] NLP Practices/
├── nlp_practices.ipynb          # notebook chính, đã chạy 16/16 code cell
├── data/                        # 6 file dữ liệu trích từ ZIP
├── outputs/
│   ├── results_summary.json
│   ├── ngram_results.csv
│   └── lda_topics.txt
├── figures/
│   ├── readability_ted.png
│   ├── fake_news_nouns.png
│   ├── ngram_accuracy.png
│   └── finance_wordcloud.png
├── reports/nlp_practices.html
└── README.md
```

## Môi trường và chạy notebook

Conda `deep_learning`, Python 3.12.14; spaCy 3.8.21, `en_core_web_sm` 3.8.0,
`en_core_web_md` 3.8.0, scikit-learn 1.9.1, textstat 0.7.13, wordcloud 1.9.6,
pandas, numpy, matplotlib.

### Cài đặt thư viện

```cmd
conda activate deep_learning
python -m pip install spacy==3.8.21 textstat==0.7.13 wordcloud==1.9.6 scikit-learn==1.9.1
python -m pip install pandas numpy matplotlib
python -m spacy download en_core_web_sm
python -m spacy download en_core_web_md
```

### Chạy notebook

```cmd
conda activate deep_learning
jupyter lab
```

Mở `nlp_practices.ipynb` với kernel `Python (deep_learning)`.

Hoặc chạy không giao diện:

```cmd
conda activate deep_learning
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 --ExecutePreprocessor.kernel_name=deep_learning nlp_practices.ipynb
```

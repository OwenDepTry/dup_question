# Phát hiện câu hỏi trùng lặp: TF-IDF · Word2Vec · Siamese LSTM (MaLSTM)

Cho hai câu hỏi, dự đoán chúng có cùng ý định không (nhãn 0/1). Có 4 phương pháp chạy trên 2 bộ dữ liệu
(Quora Question Pairs tiếng Anh và FAQ tiếng Việt):

| Mã | Phương pháp |
|---|---|
| `tfidf` | TF-IDF + cosine, ngưỡng chọn trên val |
| `w2v_mean` | Trung bình vector Word2Vec + cosine |
| `w2v_tfidf` | Trung bình Word2Vec có trọng số TF-IDF + cosine |
| `malstm` | Siamese LSTM, similarity = exp(-‖h1 − h2‖₁) |

## Dữ liệu

- **Quora Question Pairs** (tiếng Anh): **không kèm trong repo** vì luật cuộc thi Kaggle không cho phân phối lại.
  Tải `train.csv` từ trang cuộc thi *Quora Question Pairs* trên Kaggle (cần đăng nhập và chấp nhận luật cuộc thi)
  rồi đặt vào `data/raw/train.csv`.
- **FAQ tiếng Việt**: có sẵn ở `data/raw/faq_vi.csv`, gồm 1.800 câu hỏi thuộc 120 ý định trong 6 lĩnh vực
  (giáo dục đại học, ngân hàng, viễn thông, thương mại điện tử, dịch vụ công, y tế), mỗi ý định 15 cách hỏi.
  Câu hỏi được tạo bằng mô hình ngôn ngữ lớn, nên đây là dữ liệu tổng hợp, không phải câu hỏi thật của người dùng.
  Các cột: `id`, `question`, `intent`, `domain`, `has_diacritics` (project dùng `question` và `intent`).

## Cấu trúc

```
dup_question/
├── config.yaml              # mọi siêu tham số và đường dẫn
├── requirements.txt
├── data/raw/                # đặt train.csv (Quora) và file FAQ vào đây
├── data/processed/          # các tập train/val/test do notebook 01 sinh ra
├── models/                  # tfidf.pkl, w2v_*.pkl, w2v_vi.kv, malstm_best.pt, thresholds.json
├── results/                 # summary.csv, scores/, errors/
├── src/                     # thư viện (notebook import từ đây)
│   ├── preprocessing.py     # config, seed, tokenizer EN/VI, vocab, padding
│   ├── data_quora.py        # tải, làm sạch, chia stratified 80/10/10
│   ├── data_vi_faq.py       # cặp dương / âm ngẫu nhiên / hard negative, chia theo ý định
│   ├── tfidf_model.py
│   ├── w2v_model.py
│   ├── malstm.py            # nn.Module
│   ├── train_malstm.py
│   ├── evaluate.py          # ngưỡng, metric, bảng tổng hợp, phân tích lỗi
│   └── predict.py           # predict(q1, q2, method, lang) -> (score, label)
└── notebooks/
    ├── 01_prepare_data.ipynb
    ├── 02_tfidf_word2vec.ipynb
    ├── 03_train_malstm.ipynb
    ├── 04_evaluate.ipynb
    ├── 05_predict_demo.ipynb
    └── run_all.ipynb        # chạy 01 → 05 trong một kernel
```

## Chạy trên Google Colab

1. Upload `dup_question.zip` vào `/content`. Notebook tự giải nén ra `/content/dup_question`.
   Nếu muốn lưu kết quả lâu dài, giải nén vào Google Drive rồi mở notebook từ đó.
2. Đặt dữ liệu:
   - `data/raw/train.csv`: tải từ Kaggle *Quora Question Pairs*. Nếu đã có `~/.kaggle/kaggle.json` và đã chấp nhận luật cuộc thi, notebook 01 sẽ tự tải.
   - File FAQ: sửa `paths.vi_faq_file`, `vi_faq.question_col` và `vi_faq.intent_col` trong `config.yaml`.
3. *Runtime → Change runtime type → T4 GPU* (CPU vẫn chạy được, chỉ chậm hơn).
4. Mở `notebooks/run_all.ipynb` → *Run all*. Cell đầu tiên tự `pip install -r requirements.txt`.

Muốn chạy nhanh trên Quora, đặt `quora.sample_size: 50000` trong `config.yaml`.
Chạy trên máy cá nhân: `pip install -r requirements.txt`, rồi mở notebook bằng Jupyter từ thư mục project.

## Định dạng FAQ tiếng Việt

File `.csv` (UTF-8) hoặc `.xlsx`, mỗi dòng là một câu hỏi, có một cột câu hỏi và một cột nhóm ý định:

```
question,intent
Làm sao để đổi mật khẩu?,doi_mat_khau
Tôi quên mật khẩu thì làm thế nào?,doi_mat_khau
Phí chuyển tiền quốc tế là bao nhiêu?,phi_chuyen_tien
```

Cần ít nhất 3 ý định có từ 2 câu trở lên. Các ý định được chia vào train/val/test sao cho không ý định nào
xuất hiện ở hai tập. Hard negative là cặp câu khác ý định nhưng có cosine TF-IDF cao; TF-IDF dùng để tìm
chỉ được fit trên tập train.

## Quy tắc chống rò rỉ dữ liệu

- TF-IDF, IDF (cho `w2v_tfidf`), vocabulary của MaLSTM và Word2Vec tiếng Việt chỉ học từ tập **train**.
- Ngưỡng của mỗi phương pháp được chọn sao cho F1 trên **val** cao nhất. Tập **test** chỉ dùng để báo cáo.
- Từ OOV với Word2Vec bị bỏ qua; câu không còn từ nào thì dùng vector 0 (cosine = 0).
  Với MaLSTM, từ ngoài vocab được ánh xạ thành `<unk>`.

## Kết quả

Kết quả trên tập test (ngưỡng chọn theo F1 cao nhất trên validation). Báo cáo đầy đủ: [`reports/bao_cao_dup_question.pdf`](reports/bao_cao_dup_question.pdf).

| Phương pháp | F1 Quora | ROC-AUC Quora | F1 FAQ | ROC-AUC FAQ |
|---|---|---|---|---|
| TF-IDF | 0,621 | 0,696 | 0,500 | 0,557 |
| W2V mean | 0,627 | 0,724 | 0,500 | 0,487 |
| W2V TF-IDF | 0,625 | 0,728 | 0,499 | 0,510 |
| **MaLSTM** | **0,778** | **0,901** | **0,583** | **0,695** |

Trên FAQ tiếng Việt, ba baseline gần mức ngẫu nhiên do dữ liệu nhỏ, cách chia theo ý định và Word2Vec tự huấn
luyện trên khoảng 1.400 câu; xem phần thảo luận trong báo cáo.

- `results/summary.csv`: Accuracy, Precision, Recall, F1, ROC-AUC trên test, kèm ngưỡng và F1 trên val.
- Notebook 04 in 5 FP và 5 FN cho mỗi phương pháp/bộ dữ liệu, kèm một câu nhận xét tự động dựa trên độ trùng
  từ của toàn bộ lỗi. Toàn bộ lỗi lưu ở `results/errors/`.
- Dự đoán cặp mới:

```python
from src.predict import predict
predict("How can I learn Python?", "What is the best way to learn Python?", method="malstm", lang="en")
# -> (score, label)
```

## Vì sao MaLSTM dùng chung trọng số?

Hai câu hỏi có vai trò như nhau: "A có trùng B không" cũng là "B có trùng A không". Khi hai nhánh dùng chung
Embedding và LSTM, cả hai câu được ánh xạ vào **cùng một không gian biểu diễn**, nên khoảng cách giữa h1 và h2
có ý nghĩa. Hai nhánh riêng sẽ học hai không gian khác nhau và cần thêm dữ liệu để căn chỉnh chúng. Dùng chung
trọng số cũng giảm một nửa số tham số, giúp chống overfit, và mỗi cặp câu cung cấp tín hiệu huấn luyện gấp đôi
cho cùng một bộ mã hóa. Kết hợp với việc hoán đổi (q1, q2) khi huấn luyện, mô hình đối xứng theo đúng bản chất bài toán.

## Vì sao chọn khoảng cách Manhattan?

exp(-‖h1 − h2‖₁) nằm sẵn trong (0, 1], nên dùng thẳng làm xác suất cho BCE mà không cần thêm lớp nào. Theo
bài báo gốc (Mueller & Thyagarajan, 2016), chuẩn L1 cho kết quả tốt hơn L2. Lý do là L2 có gradient gần bằng 0
khi hai vector đã gần nhau, khiến mô hình khó tách các cặp gần giống nhau ở giai đoạn đầu huấn luyện. L1 phạt
tuyến tính trên từng chiều nên gradient ổn định hơn. Cosine bỏ qua độ lớn của vector, còn L1 tận dụng cả hướng
lẫn độ lớn của hidden state.

## Ghi chú

- Word2Vec tiếng Anh `word2vec-google-news-300` được tải qua `gensim.downloader`: lần đầu khoảng 1.6GB và cần
  khoảng 4GB RAM. Colab miễn phí đủ cho việc này.
- Word2Vec tiếng Việt được tự huấn luyện (`workers=1` và hàm hash cố định để kết quả lặp lại được). Nếu có sẵn
  vector pretrained, đặt `paths.vi_w2v_pretrained` (hỗ trợ `.kv`, `.model`, `.bin`, `.txt`, `.vec`).
- `gensim>=4.4.0` là bắt buộc vì bản 4.3.x không chạy với numpy 2 mà Colab đang dùng.
- Khi chạy trên GPU, LSTM của cuDNN có thể làm điểm số chênh nhau rất nhỏ giữa các lần chạy dù đã cố định seed.
  Trên CPU, kết quả giống hệt nhau.

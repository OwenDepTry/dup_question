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
    ├── 06_experiments.ipynb   # thí nghiệm bổ sung: đóng băng embedding, PhoW2V
    ├── 07_experiments_run3.ipynb  # lần chạy 3: nhiều seed, checkpoint theo AUC, không dấu, pooling
    ├── 08_experiments_run4.ipynb  # lần chạy 4: learning rate, dropout, ánh xạ không dấu, chia lại ý định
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

Kết quả trên tập test (ngưỡng chọn theo F1 cao nhất trên validation). Báo cáo lần chạy 1 (kết quả gốc): [`reports/bao_cao_lan_chay_1_ket_qua_goc.pdf`](reports/bao_cao_lan_chay_1_ket_qua_goc.pdf).

| Phương pháp | F1 Quora | ROC-AUC Quora | F1 FAQ | ROC-AUC FAQ |
|---|---|---|---|---|
| TF-IDF | 0,621 | 0,696 | 0,500 | 0,557 |
| W2V mean | 0,627 | 0,724 | 0,500 | 0,487 |
| W2V TF-IDF | 0,625 | 0,728 | 0,499 | 0,510 |
| **MaLSTM** | **0,778** | **0,901** | **0,583** | **0,695** |

Trên FAQ tiếng Việt, ba baseline gần mức ngẫu nhiên do dữ liệu nhỏ, cách chia theo ý định và Word2Vec tự huấn
luyện trên khoảng 1.400 câu; xem phần thảo luận trong báo cáo lần chạy 1.

- `results/summary.csv`: Accuracy, Precision, Recall, F1, ROC-AUC trên test, kèm ngưỡng và F1 trên val.
- Notebook 04 in 5 FP và 5 FN cho mỗi phương pháp/bộ dữ liệu, kèm một câu nhận xét tự động dựa trên độ trùng
  từ của toàn bộ lỗi. Toàn bộ lỗi lưu ở `results/errors/`.
- Dự đoán cặp mới:

```python
from src.predict import predict
predict("How can I learn Python?", "What is the best way to learn Python?", method="malstm", lang="en")
# -> (score, label)
```

## Thí nghiệm bổ sung (notebook 06)

`notebooks/06_experiments.ipynb` chạy lại cả 4 phương pháp trên FAQ tiếng Việt với ba thiết lập và so sánh với kết quả gốc:
`freeze` (đóng băng embedding của MaLSTM), `phow2v` (dùng vector tiếng Việt tiền huấn luyện PhoW2V thay cho Word2Vec tự
huấn luyện) và `phow2v_freeze` (cả hai). Notebook không sửa `config.yaml` và không ghi đè kết quả gốc: mỗi thí nghiệm lưu ở
`models/experiments/<tên>/` và `results/experiments/<tên>/`, bảng so sánh ở `results/experiments/comparison_vi_faq.csv`.

1. Chạy `run_all.ipynb` (hoặc notebook 01) trước để có dữ liệu đã xử lý.
2. Để dùng PhoW2V: tải bản *word-level* (ví dụ `word2vec_vi_words_100dims`) từ GitHub `datquocnguyen/PhoW2V`, giải nén vào
   `data/raw/`; notebook tự tìm file. Không có file thì hai thí nghiệm PhoW2V được bỏ qua. PhoW2V chỉ dùng cho nghiên cứu
   và học tập, không được phân phối lại.
3. Tùy chọn: đặt `RUN_QUORA_FREEZE = True` để train lại MaLSTM trên Quora với embedding đóng băng (CPU mất vài giờ).

Kết quả trên test của FAQ tiếng Việt (ROC-AUC; TF-IDF giữ nguyên 0,557 ở mọi thiết lập):

| Phương pháp | Gốc | freeze | phow2v | phow2v + freeze |
|---|---|---|---|---|
| W2V mean | 0,487 | 0,487 | **0,561** | 0,561 |
| W2V TF-IDF | 0,510 | 0,510 | **0,584** | 0,584 |
| MaLSTM | 0,695 | 0,689 | **0,725** | 0,704 |

PhoW2V (phủ 97,8% số lần xuất hiện từ) cải thiện rõ hai phương pháp Word2Vec và đưa MaLSTM lên AUC 0,725; đóng băng embedding giảm overfit (val loss thấp hơn) nhưng không cải thiện kết quả test.
Báo cáo lần chạy 2: [`reports/bao_cao_lan_chay_2_phow2v_freeze.pdf`](reports/bao_cao_lan_chay_2_phow2v_freeze.pdf).

## Lần chạy 3 (notebook 07)

`notebooks/07_experiments_run3.ipynb` chỉ huấn luyện lại MaLSTM trên FAQ tiếng Việt (dùng PhoW2V nếu có) với 6 cấu hình,
mỗi cấu hình chạy nhiều seed (mặc định 42, 7, 2024):

| Cấu hình | Thay đổi so với `base` |
|---|---|
| `base` | không có (giống `phow2v` của lần chạy 2) |
| `auc_ckpt` | chọn checkpoint và early stopping theo val AUC thay cho val loss |
| `no_accent` | `auc_ckpt` + thêm một bản không dấu cho mỗi cặp train |
| `max_pool` | `auc_ckpt` + vector câu lấy bằng max pooling qua các hidden state |
| `bilstm_max` | `max_pool` + LSTM hai chiều |
| `combined` | `auc_ckpt` + không dấu + max pooling |

Các tùy chọn tương ứng nằm trong mục `malstm` của `config.yaml` (`select_by`, `augment_no_accent`, `bidirectional`,
`pooling`, `dropout`); giá trị mặc định giữ đúng MaLSTM gốc, nên kết quả các lần chạy trước không đổi.
Notebook báo trung bình ± độ lệch chuẩn qua các seed, hiệu số so với `base` theo từng seed và AUC trên tập con test có
câu hỏi không dấu. Kết quả ghi ở `results/experiments_r3/` (`per_seed.csv`, `summary_mean_std.csv`, `paired_vs_base.csv`).

Kết quả trên test của FAQ (trung bình ± độ lệch chuẩn qua 3 seed):

| Cấu hình | ROC-AUC | F1 | AUC cặp có câu không dấu |
|---|---|---|---|
| `base` | 0,711 ± 0,016 | 0,571 ± 0,012 | 0,684 ± 0,018 |
| `auc_ckpt` | 0,701 ± 0,007 | 0,572 ± 0,006 | 0,661 ± 0,025 |
| `no_accent` | 0,713 ± 0,022 | 0,577 ± 0,016 | 0,710 ± 0,026 |
| `max_pool` | 0,795 ± 0,014 | 0,621 ± 0,014 | 0,650 ± 0,024 |
| `bilstm_max` | 0,810 ± 0,013 | 0,631 ± 0,009 | 0,674 ± 0,034 |
| `combined` | **0,814 ± 0,009** | **0,632 ± 0,026** | 0,710 ± 0,014 |

Max pooling tăng AUC khoảng 0,08 so với `base` ở cả 3 seed; dữ liệu không dấu chỉ giúp trên các câu không dấu;
chọn checkpoint theo val AUC không có ích. Báo cáo lần chạy 3:
[`reports/bao_cao_lan_chay_3_pooling_khong_dau.pdf`](reports/bao_cao_lan_chay_3_pooling_khong_dau.pdf).

## Lần chạy 4 (notebook 08)

`notebooks/08_experiments_run4.ipynb` có hai phần:

- **Phần A**: tinh chỉnh cấu hình `combined` của lần 3 trên cách chia gốc, 3 seed mô hình. Các biến thể là learning rate
  0,0003, dropout 0,3, cả hai, BiLSTM, và `accent_map`. Với `accent_map`, từ không dấu không có trong PhoW2V mượn vector
  của dạng có dấu, ưu tiên dạng có dấu gặp trong tập train (ví dụ `khong` → `không`; tùy chọn `malstm.accent_fallback`).
- **Phần B**: chia lại ý định train/val/test với 3 seed chia khác nhau (dữ liệu ghi ở `data/processed/r4_split<seed>/`).
  Mỗi cách chia chạy TF-IDF, W2V TF-IDF, MaLSTM `base`, `combined` và cấu hình tốt nhất của phần A. Cấu hình tốt nhất
  được chọn theo val AUC trung bình, không nhìn test.

Kết quả ghi ở `results/experiments_r4/`: `tune_per_seed.csv`, `tune_mean_std.csv`, `tune_paired_vs_combined.csv` và
`splits_results.csv`.

Kết quả chính (AUC test):

| | Cách chia gốc (3 seed) | 4 cách chia ý định (seed 42) |
|---|---|---|
| MaLSTM `base` | 0,711 ± 0,016 | 0,728 ± 0,010 |
| MaLSTM `combined` | 0,814 ± 0,009 | **0,801 ± 0,033** |
| MaLSTM `bilstm_combined` | **0,823 ± 0,018** | – |
| MaLSTM `lr3e-4` (val AUC cao nhất) | 0,802 ± 0,003 | 0,801 ± 0,017 |
| TF-IDF / W2V TF-IDF | 0,557 / 0,584 | 0,565 / 0,593 |

Learning rate nhỏ hơn, dropout và ánh xạ từ không dấu không cải thiện được `combined`. Mức tăng của `combined` so với
`base` giữ được ở cả 3 cách chia mới. Dao động do cách chia ý định (độ lệch chuẩn khoảng 0,04) lớn hơn nhiều dao động do
seed (khoảng 0,01). Báo cáo lần chạy 4:
[`reports/bao_cao_lan_chay_4_tinh_chinh_chia_lai.pdf`](reports/bao_cao_lan_chay_4_tinh_chinh_chia_lai.pdf).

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

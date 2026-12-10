# Phát hiện câu hỏi trùng lặp: TF-IDF · Word2Vec · Siamese LSTM (MaLSTM)

[![tests](https://github.com/OwenDepTry/dup_question/actions/workflows/tests.yml/badge.svg)](https://github.com/OwenDepTry/dup_question/actions/workflows/tests.yml)

> **Trạng thái: đã hoàn thành (v1.0, 12/2026).** Xem mục [Tổng kết dự án](#tổng-kết-dự-án).

Cho hai câu hỏi, dự đoán chúng có cùng ý định không (nhãn 0/1). Dự án so sánh 4 phương pháp trên 2 bộ dữ liệu:
Quora Question Pairs (tiếng Anh) và một bộ FAQ tiếng Việt tự xây dựng.

| Mã | Phương pháp |
|---|---|
| `tfidf` | TF-IDF + cosine, ngưỡng chọn trên val |
| `w2v_mean` | Trung bình vector Word2Vec + cosine |
| `w2v_tfidf` | Trung bình Word2Vec có trọng số TF-IDF + cosine |
| `malstm` | Siamese LSTM, similarity = exp(-‖h1 − h2‖₁) |

## Kết quả tốt nhất hiện tại

ROC-AUC và F1 trên tập test; ngưỡng chọn theo F1 cao nhất trên val.

| Bộ dữ liệu | Phương pháp | ROC-AUC | F1 | Cách đánh giá | Nguồn |
|---|---|---|---|---|---|
| Quora | TF-IDF | 0,696 | 0,621 | test 10%, 1 lần chạy | lần 1 |
| Quora | W2V TF-IDF | 0,728 | 0,625 | test 10%, 1 lần chạy | lần 1 |
| Quora | **MaLSTM** | **0,901** | **0,778** | test 10%, 1 lần chạy | lần 1 |
| FAQ tiếng Việt | TF-IDF | 0,530 ± 0,020 | 0,500 | kiểm định chéo 5 fold theo ý định | lần 5 |
| FAQ tiếng Việt | W2V TF-IDF (PhoW2V) | 0,590 ± 0,012 | 0,489 | kiểm định chéo 5 fold theo ý định | lần 5 |
| FAQ tiếng Việt | MaLSTM `base` (PhoW2V) | 0,697 ± 0,024 | 0,568 | kiểm định chéo 5 fold theo ý định | lần 5 |
| FAQ tiếng Việt | **MaLSTM `combined`** | **0,765 ± 0,033** | **0,604** | kiểm định chéo 5 fold theo ý định | lần 5 |
| FAQ tiếng Việt | MaLSTM `bilstm_combined` | 0,762 ± 0,024 | 0,603 | kiểm định chéo 5 fold theo ý định | lần 5 |

`combined` = MaLSTM + PhoW2V + max pooling + thêm bản không dấu của mỗi cặp train + chọn checkpoint theo val AUC.
Kết quả FAQ là trung bình ± độ lệch chuẩn qua 5 fold: mỗi fold lấy 24 ý định làm test, 84 làm train, nên mọi ý định
đều được dùng làm test đúng một lần. `combined` cao hơn `base` ở cả 5 fold (+0,068 AUC); BiLSTM không tốt hơn
LSTM một chiều nhưng chậm gấp khoảng 2,5 lần. Chi tiết ở `results/experiments_cv/`.

### Tìm câu FAQ gần nhất

Mỗi câu của 12 ý định test (chưa gặp khi train) lần lượt làm truy vấn; kho gồm toàn bộ 1.800 câu hỏi trừ chính nó
(lần chạy 7, cách chia gốc, 180 truy vấn).

| Phương pháp | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| TF-IDF | 0,344 | 0,606 | 0,750 | 0,470 |
| W2V TF-IDF (PhoW2V) | 0,328 | 0,600 | 0,706 | 0,450 |
| MaLSTM `base` | 0,072 | 0,239 | 0,383 | 0,173 |
| **MaLSTM `combined`** | **0,483** | **0,694** | **0,778** | **0,581** |

Lưu ý khi đọc AUC trên cặp: một phần ba cặp âm là hard negative được chọn bằng độ tương đồng TF-IDF, nên bộ cặp
đánh giá thấp TF-IDF; và AUC trên cặp cao không bảo đảm tìm kiếm tốt (MaLSTM `base`). So sánh giữa các cấu hình MaLSTM
không bị ảnh hưởng. Đường cong học (lần chạy 6) cho thấy MaLSTM chưa bão hòa ở 84 ý định train, nên thêm ý định cho
bộ FAQ nhiều khả năng tiếp tục cải thiện kết quả.

## Bắt đầu nhanh

**Máy cá nhân** (Python 3.10+):

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Sau đó đặt dữ liệu (xem mục Dữ liệu) và mở `notebooks/run_all.ipynb` (chạy 01 → 05) bằng Jupyter hoặc VS Code.

**Google Colab**: upload `dup_question.zip` vào `/content` (notebook tự giải nén), chọn *Runtime → T4 GPU*, mở
`notebooks/run_all.ipynb` → *Run all*. Cell đầu tiên tự cài thư viện. Muốn chạy nhanh trên Quora, đặt
`quora.sample_size: 50000` trong `config.yaml`.

**Test** (không cần tải dữ liệu hay vector):

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q tests
```

GitHub Actions chạy bộ test này mỗi lần push.

## Dữ liệu

- **Quora Question Pairs**: **không kèm trong repo** vì luật cuộc thi Kaggle không cho phân phối lại. Tải `train.csv`
  từ cuộc thi *Quora Question Pairs* trên Kaggle rồi đặt vào `data/raw/train.csv`. Nếu đã có `~/.kaggle/kaggle.json`
  và đã chấp nhận luật cuộc thi, notebook 01 tự tải.
- **FAQ tiếng Việt**: có sẵn ở `data/raw/faq_vi.csv`, gồm 1.800 câu hỏi thuộc 120 ý định trong 6 lĩnh vực
  (giáo dục đại học, ngân hàng, viễn thông, thương mại điện tử, dịch vụ công, y tế), mỗi ý định 15 cách hỏi,
  13,3% câu viết không dấu. Bộ dữ liệu cũng có trên Hugging Face:
  [OwenDepTry/vi-faq-intents](https://huggingface.co/datasets/OwenDepTry/vi-faq-intents), với cách chia giống
  repo này và cột `cv_fold` cho kiểm định chéo theo ý định. Câu hỏi được tạo bằng mô hình ngôn ngữ lớn, nên đây là dữ liệu tổng hợp, không phải câu
  hỏi thật của người dùng. Các cột: `id`, `question`, `intent`, `domain`, `has_diacritics`.
- **PhoW2V** (tùy chọn, nên dùng cho FAQ): tải bản *word-level* (ví dụ `word2vec_vi_words_100dims`) từ GitHub
  `datquocnguyen/PhoW2V`, giải nén vào `data/raw/`; notebook 06–09 tự tìm file. PhoW2V chỉ dùng cho nghiên cứu và học
  tập, không được phân phối lại.

### Dùng bộ FAQ khác

Sửa `paths.vi_faq_file`, `vi_faq.question_col` và `vi_faq.intent_col` trong `config.yaml`. File `.csv` (UTF-8) hoặc `.xlsx`, mỗi dòng là một câu hỏi, có một cột câu hỏi và một cột nhóm ý định:

```
question,intent
Làm sao để đổi mật khẩu?,doi_mat_khau
Tôi quên mật khẩu thì làm thế nào?,doi_mat_khau
Phí chuyển tiền quốc tế là bao nhiêu?,phi_chuyen_tien
```

Cần ít nhất 3 ý định có từ 2 câu trở lên. Các ý định được chia vào train/val/test sao cho không ý định nào
xuất hiện ở hai tập. Hard negative là cặp câu khác ý định nhưng có cosine TF-IDF cao; TF-IDF dùng để tìm
chỉ được fit trên tập train.

## Cấu trúc

```
dup_question/
├── config.yaml                 # mọi siêu tham số và đường dẫn
├── requirements.txt            # thư viện (khoảng phiên bản đã chạy được)
├── requirements-dev.txt        # + pytest;  requirements-demo.txt: + gradio cho app.py
├── data/raw/                   # faq_vi.csv; đặt train.csv (Quora) và PhoW2V vào đây
├── data/processed/             # các tập train/val/test do notebook sinh ra
├── models/                     # mô hình đã huấn luyện (không đưa lên git)
├── results/                    # summary.csv và kết quả các lần thí nghiệm
├── reports/                    # báo cáo PDF của từng lần chạy
├── src/
│   ├── preprocessing.py        # config, seed, tokenizer EN/VI, bỏ dấu, vocab, padding
│   ├── data_quora.py           # tải, làm sạch, chia stratified 80/10/10
│   ├── data_vi_faq.py          # cặp dương / âm ngẫu nhiên / hard negative; chia theo ý định, kiểm định chéo
│   ├── tfidf_model.py
│   ├── w2v_model.py
│   ├── malstm.py               # nn.Module: LSTM/BiLSTM, pooling last/max/mean, ma trận embedding
│   ├── train_malstm.py         # huấn luyện, early stopping, checkpoint
│   ├── evaluate.py             # ngưỡng, metric, bảng tổng hợp, phân tích lỗi
│   ├── experiments.py          # hàm dùng chung cho notebook thí nghiệm (từ notebook 09)
│   ├── retrieval.py            # tìm câu FAQ gần nhất; Recall@k, MRR
│   └── predict.py              # predict(q1, q2, method, lang, models_dir) -> (score, label)
├── app.py                      # giao diện web (Gradio) cho mô hình chính thức
├── tests/                      # pytest: tiền xử lý, chia dữ liệu, MaLSTM, metric
└── notebooks/
    ├── 01_prepare_data.ipynb … 05_predict_demo.ipynb, run_all.ipynb   # quy trình chính (lần chạy 1)
    ├── 06_experiments.ipynb        # lần 2: PhoW2V, đóng băng embedding
    ├── 07_experiments_run3.ipynb   # lần 3: nhiều seed, max pooling, BiLSTM, dữ liệu không dấu
    ├── 08_experiments_run4.ipynb   # lần 4: learning rate, dropout, ánh xạ không dấu, chia lại ý định
    ├── 09_cross_validation.ipynb   # kiểm định chéo 5 fold theo ý định
    ├── 10_learning_curve.ipynb     # đường cong học theo số ý định train
    └── 11_final_model_retrieval.ipynb  # mô hình chính thức, tìm câu FAQ gần nhất
```

Notebook 06–08 được giữ nguyên kèm output như bản ghi của từng lần chạy. Thí nghiệm mới nên dùng `src/experiments.py`
như notebook 09.

## Tùy chọn của MaLSTM

Trong mục `malstm` của `config.yaml`. Giá trị mặc định cho đúng MaLSTM gốc (kết quả lần chạy 1).

| Tùy chọn | Mặc định | Ý nghĩa |
|---|---|---|
| `hidden_size`, `max_len` | 50, 30 | số chiều LSTM, độ dài câu tối đa |
| `freeze_embedding` | `false` | đóng băng embedding |
| `select_by` | `val_loss` | chọn checkpoint và early stopping theo `val_loss` hoặc `val_auc` |
| `augment_no_accent` | `false` | thêm một bản không dấu của mỗi cặp train |
| `bidirectional` | `false` | LSTM hai chiều |
| `pooling` | `last` | vector câu: hidden state cuối, `max` hoặc `mean` qua các vị trí |
| `dropout` | `0.0` | dropout trên embedding |
| `accent_fallback` | `false` | từ không dấu không có trong Word2Vec mượn vector của dạng có dấu |

Cấu hình đã đặt tên sẵn (dùng trong notebook 09): `src.experiments.MALSTM_PRESETS`.

## Quy tắc chống rò rỉ dữ liệu

- TF-IDF, IDF (cho `w2v_tfidf`), vocabulary của MaLSTM và Word2Vec tiếng Việt chỉ học từ tập **train**.
- Ngưỡng của mỗi phương pháp được chọn sao cho F1 trên **val** cao nhất. Tập **test** chỉ dùng để báo cáo.
- Từ OOV với Word2Vec bị bỏ qua; câu không còn từ nào thì dùng vector 0 (cosine = 0).
  Với MaLSTM, từ ngoài vocab được ánh xạ thành `<unk>`.

## Lịch sử thí nghiệm

| Lần | Notebook | Nội dung | Kết luận chính | Báo cáo |
|---|---|---|---|---|
| 1 | 01–05, `run_all` | 4 phương pháp × 2 bộ dữ liệu | MaLSTM tốt nhất trên cả hai; trên FAQ các baseline gần mức ngẫu nhiên | [PDF](reports/bao_cao_lan_chay_1_ket_qua_goc.pdf) |
| 2 | 06 | PhoW2V, đóng băng embedding | PhoW2V giúp mọi phương pháp Word2Vec; đóng băng không giúp | [PDF](reports/bao_cao_lan_chay_2_phow2v_freeze.pdf) |
| 3 | 07 | 3 seed; checkpoint theo AUC, max pooling, BiLSTM, dữ liệu không dấu | Max pooling +0,08 AUC; `combined` đạt 0,814 | [PDF](reports/bao_cao_lan_chay_3_pooling_khong_dau.pdf) |
| 4 | 08 | lr, dropout, ánh xạ không dấu; chia lại ý định | Tinh chỉnh không vượt nhiễu; `combined` giữ +0,07 so với `base` trên các cách chia mới | [PDF](reports/bao_cao_lan_chay_4_tinh_chinh_chia_lai.pdf) |
| 5 | 09 | kiểm định chéo 5 fold theo ý định | `combined` hơn `base` ở cả 5 fold (0,765 so với 0,697); BiLSTM không giúp | [PDF](reports/bao_cao_lan_chay_5_kiem_dinh_cheo.pdf) |
| 6 | 10 | đường cong học: 24/48/72/84 ý định train trong 5 fold | MaLSTM chưa bão hòa: mỗi lần gấp đôi số ý định, AUC tăng khoảng 0,04 | [PDF](reports/bao_cao_lan_chay_6_duong_cong_hoc.pdf) |
| 7 | 11 | mô hình chính thức; tìm câu FAQ gần nhất (Recall@k, MRR) | `combined` tìm tốt nhất (MRR 0,581); `base` tìm kém dù AUC trên cặp cao | [PDF](reports/bao_cao_lan_chay_7_mo_hinh_chinh_thuc_tim_kiem.pdf) |

**Đính chính lần chạy 2.** Báo cáo lần 2 ghi PhoW2V tăng AUC của MaLSTM trên FAQ từ 0,695 lên 0,725 (+0,030), đo bằng
một seed. Lần 3 cho thấy seed 42 là seed thuận lợi nhất trong ba seed (0,693–0,725, trung bình 0,711), nên mức tăng
thực tế nhiều khả năng chỉ khoảng 0,016. Kết luận về hướng (PhoW2V tốt hơn) không đổi.

Kết quả chi tiết của từng lần nằm trong `results/` (`summary.csv`, `experiments/`, `experiments_r3/`,
`experiments_r4/`, `experiments_cv/`, `experiments_lc/`, `final/`) và trong báo cáo PDF.

## Dùng mô hình

**Một cặp câu:**

```python
from src.predict import predict
predict("How can I learn Python?", "What is the best way to learn Python?", method="malstm", lang="en")
# FAQ tiếng Việt với mô hình chính thức (sau khi chạy notebook 11):
predict("Làm sao để đổi mật khẩu?", "Tôi quên mật khẩu thì làm thế nào?", method="malstm", lang="vi",
        models_dir="models/final/combined")
# -> (score, label)
```

**Tìm câu FAQ gần nhất:**

```python
from src.retrieval import FAQRetriever
retriever = FAQRetriever.from_malstm(model, vocab, tokenize, max_len).index(questions, intents)
retriever.search("lam sao de doi mat khau", k=3)   # [{'question', 'intent', 'score', 'index'}, ...]
```

Notebook 11 có ví dụ đầy đủ. **Giao diện web** (sau khi chạy notebook 11):

```bash
python -m pip install -r requirements-demo.txt
python app.py        # mở http://127.0.0.1:7860; thêm --share để có link công khai tạm thời
```

Chế độ "So sánh hai câu" dùng ngưỡng đạt precision 0,8 trên val (đổi bằng `--precision`), vì ngưỡng tối ưu F1 quá
thấp cho ứng dụng: nhiều cặp khác ý định bị coi là trùng.

Notebook 04 in 5 FP và 5 FN cho mỗi phương pháp/bộ dữ liệu; toàn bộ lỗi lưu ở `results/errors/`.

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
- Thời gian tham khảo trên CPU laptop: notebook 07 khoảng 40 phút, notebook 08 khoảng 30 phút, notebook 09 khoảng
  1 giờ 15 phút, notebook 10 khoảng 30 phút, notebook 11 khoảng 12 phút. GPU của Colab nhanh hơn nhiều.
- Để tái lập chính xác một lần chạy, lưu phiên bản thư viện thật bằng `python -m pip freeze > requirements-lock.txt`.

## Tổng kết dự án

**Kết quả chính** (FAQ tiếng Việt, đánh giá trên ý định chưa gặp khi train):

1. **MaLSTM vượt rõ các phương pháp dựa trên vector từ** trên cả hai bộ dữ liệu: Quora AUC 0,901 so với 0,728;
   FAQ (5 fold) 0,765 so với 0,590.
2. **Hai cải tiến thật sự có tác dụng trên FAQ:** max pooling thay cho hidden state cuối, và thêm bản không dấu của
   mỗi cặp train (cấu hình `combined`). Hai cải tiến này cộng thêm khoảng +0,07 AUC, cao hơn `base` ở mọi fold và mọi
   cách chia; riêng các câu không dấu tăng khoảng +0,09.
3. **Tinh chỉnh thêm không vượt mức nhiễu:** PhoW2V (khoảng +0,016), đóng băng embedding, chọn checkpoint theo AUC,
   learning rate, dropout, BiLSTM, ánh xạ từ không dấu.
4. **Dữ liệu là nút thắt:** đường cong học chưa bão hòa ở 84 ý định train; mỗi lần gấp đôi số ý định, AUC tăng khoảng 0,04.
5. **Bài học về đánh giá:**
   - Kết quả dao động theo việc ý định nào nằm ở tập test nhiều hơn theo seed, nên cần kiểm định chéo theo ý định.
   - Tập val 12 ý định chỉ phân biệt được khác biệt lớn.
   - AUC trên cặp không thay được đánh giá tìm kiếm, và bộ cặp có hard negative chọn bằng TF-IDF thì bất lợi cho TF-IDF.

**Hạn chế:**
- Bộ FAQ là dữ liệu tổng hợp, quy mô nhỏ (120 ý định).
- Quora chỉ chạy một lần với cấu hình gốc.
- Không dùng mô hình tiền huấn luyện kiểu BERT, theo yêu cầu đề bài.

**Nếu phát triển tiếp**, theo thứ tự nên làm:

1. Thu thập câu hỏi thật hoặc thêm ý định. Đây là hướng có bằng chứng rõ nhất (lần chạy 6).
2. Thử ESIM (so sánh chéo giữa hai câu), đánh giá bằng kiểm định chéo 5 fold.
3. Đánh giá tìm kiếm trong kiểm định chéo (900 truy vấn thay vì 180), thử kết hợp TF-IDF với MaLSTM khi xếp hạng.
4. Chạy `combined` (không cần bản không dấu) trên Quora bằng GPU.
5. Nếu được phép, dùng PhoBERT làm mốc tham chiếu.

## Giấy phép

Mã nguồn theo giấy phép MIT; `data/raw/faq_vi.csv` theo CC BY 4.0. Xem [`LICENSE`](LICENSE). Dữ liệu Quora và PhoW2V
không nằm trong repo và tuân theo điều khoản riêng của nguồn.

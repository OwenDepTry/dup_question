"""Giao diện web thử mô hình chính thức trên FAQ tiếng Việt (MaLSTM combined, notebook 11).

Chạy:   python -m pip install -r requirements-demo.txt
        python app.py              # mở http://127.0.0.1:7860
Tùy chọn: python app.py --models-dir models/final/combined --precision 0.8 --share

Chế độ "So sánh hai câu" dùng ngưỡng thấp nhất đạt precision mục tiêu trên tập val (mặc định 0,8), thay cho ngưỡng
tối ưu F1 trong thresholds.json: ngưỡng tối ưu F1 quá thấp, nhiều cặp khác ý định bị coi là trùng (báo cáo lần 7).

Cần chạy notebooks/11_final_model_retrieval.ipynb trước để có mô hình trong models/final/combined/.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from src.data_vi_faq import load_faq
from src.evaluate import load_split, threshold_for_precision
from src.preprocessing import get_path, get_tokenizer, load_config, normalize_text, split_paths
from src.retrieval import FAQRetriever
from src.train_malstm import load_malstm, score_pairs

ROOT = Path(__file__).resolve().parent


def build(models_dir: str, target_precision: float = 0.8):
    cfg = load_config(ROOT / "config.yaml")
    cfg["paths"]["models_dir"] = models_dir
    mdir = get_path(cfg, "models_dir") / "vi_faq"
    if not (mdir / "malstm_best.pt").exists():
        raise SystemExit(f"Chưa có mô hình ở {mdir}; hãy chạy notebooks/11_final_model_retrieval.ipynb trước.")
    model, vocab, ckpt = load_malstm(cfg, "vi_faq")
    f1_threshold = float(json.loads((mdir / "thresholds.json").read_text(encoding="utf-8"))["malstm"])
    tokenize = get_tokenizer("vi", cfg)
    if split_paths(cfg, "vi_faq")["val"].exists():
        val = load_split(cfg, "vi_faq", "val")
        s = score_pairs(model, vocab, val["q1"], val["q2"], tokenize, ckpt["max_len"])
        thr, prec, rec = threshold_for_precision(val["label"].to_numpy(), s, target_precision)
        threshold = {"value": thr, "note": f"precision {prec:.2f}, recall {rec:.2f} trên val"}
    else:  # chưa có data/processed: dùng ngưỡng tối ưu F1
        threshold = {"value": f1_threshold, "note": "ngưỡng tối ưu F1 (chưa có data/processed để chọn theo precision)"}
    print(f"Ngưỡng so sánh hai câu: {threshold['value']:.3f} ({threshold['note']}); ngưỡng tối ưu F1: {f1_threshold:.3f}")
    vcfg = cfg["vi_faq"]
    faq = load_faq(get_path(cfg, "vi_faq_file"), vcfg["question_col"], vcfg["intent_col"]).reset_index(drop=True)
    retriever = FAQRetriever.from_malstm(model, vocab, tokenize, ckpt["max_len"])
    retriever.index(faq["question"], faq["intent"])
    return retriever, threshold, faq


def make_app(retriever: FAQRetriever, threshold: dict, faq):
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # không gửi thống kê sử dụng ra ngoài
    import gradio as gr

    def search(query: str, k: int):
        if not normalize_text(query):
            return []
        return [[f"{h['score']:.3f}", h["intent"], h["question"]] for h in retriever.search(query, k=int(k))]

    def compare(q1: str, q2: str):
        if not normalize_text(q1) or not normalize_text(q2):
            return "Nhập đủ hai câu hỏi."
        h1, h2 = retriever._encode([q1, q2])
        score = float(np.exp(-np.abs(h1 - h2).sum()))  # đúng công thức MaLSTM
        verdict = "cùng ý định" if score >= threshold["value"] else "khác ý định"
        return (f"Độ tương đồng: {score:.3f} (ngưỡng {threshold['value']:.3f}, {threshold['note']}) "
                f"→ **{verdict}**")

    with gr.Blocks(title="Phát hiện câu hỏi trùng lặp · FAQ tiếng Việt") as demo:
        gr.Markdown("## Phát hiện câu hỏi trùng lặp · FAQ tiếng Việt\n"
                    f"Mô hình: MaLSTM `combined`. Kho FAQ: {len(faq)} câu hỏi, {faq['intent'].nunique()} ý định. "
                    "Câu hỏi được tạo bằng mô hình ngôn ngữ (dữ liệu tổng hợp).")
        with gr.Tab("Tìm câu FAQ gần nhất"):
            q = gr.Textbox(label="Câu hỏi", placeholder="Ví dụ: lam sao de doi mat khau")
            k = gr.Slider(1, 10, value=3, step=1, label="Số kết quả")
            out = gr.Dataframe(headers=["Điểm", "Ý định", "Câu hỏi trong kho"], interactive=False)
            gr.Button("Tìm").click(search, [q, k], out)
            q.submit(search, [q, k], out)
        with gr.Tab("So sánh hai câu"):
            a = gr.Textbox(label="Câu hỏi 1", value="Làm sao để đổi mật khẩu?")
            b = gr.Textbox(label="Câu hỏi 2", value="Tôi quên mật khẩu thì làm thế nào?")
            res = gr.Markdown()
            gr.Button("So sánh").click(compare, [a, b], res)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-dir", default="models/final/combined")
    parser.add_argument("--share", action="store_true", help="tạo link công khai tạm thời (Gradio)")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--precision", type=float, default=0.8, help="precision mục tiêu khi chọn ngưỡng so sánh")
    args = parser.parse_args()
    make_app(*build(args.models_dir, args.precision)).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()

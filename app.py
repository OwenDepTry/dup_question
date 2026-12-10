"""Giao diện web thử mô hình chính thức trên FAQ tiếng Việt (MaLSTM combined, notebook 11).

Chạy:   python -m pip install -r requirements-demo.txt
        python app.py              # mở http://127.0.0.1:7860
Tùy chọn: python app.py --models-dir models/final/combined --share

Cần chạy notebooks/11_final_model_retrieval.ipynb trước để có mô hình trong models/final/combined/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.data_vi_faq import load_faq
from src.preprocessing import get_path, get_tokenizer, load_config, normalize_text
from src.retrieval import FAQRetriever
from src.train_malstm import load_malstm

ROOT = Path(__file__).resolve().parent


def build(models_dir: str):
    cfg = load_config(ROOT / "config.yaml")
    cfg["paths"]["models_dir"] = models_dir
    mdir = get_path(cfg, "models_dir") / "vi_faq"
    if not (mdir / "malstm_best.pt").exists():
        raise SystemExit(f"Chưa có mô hình ở {mdir}; hãy chạy notebooks/11_final_model_retrieval.ipynb trước.")
    model, vocab, ckpt = load_malstm(cfg, "vi_faq")
    threshold = float(json.loads((mdir / "thresholds.json").read_text(encoding="utf-8"))["malstm"])
    vcfg = cfg["vi_faq"]
    faq = load_faq(get_path(cfg, "vi_faq_file"), vcfg["question_col"], vcfg["intent_col"]).reset_index(drop=True)
    retriever = FAQRetriever.from_malstm(model, vocab, get_tokenizer("vi", cfg), ckpt["max_len"])
    retriever.index(faq["question"], faq["intent"])
    return retriever, threshold, faq


def make_app(retriever: FAQRetriever, threshold: float, faq):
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
        verdict = "cùng ý định" if score >= threshold else "khác ý định"
        return f"Độ tương đồng: {score:.3f} (ngưỡng {threshold:.3f}) → **{verdict}**"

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
    args = parser.parse_args()
    make_app(*build(args.models_dir)).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()

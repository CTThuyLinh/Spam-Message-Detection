"""Đọc kết quả của cả 4 mô hình (định dạng mới và định dạng cũ) về một cấu trúc thống nhất."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "results"

MODELS = [  # key, tên hiển thị, thư mục kết quả, tiền tố file
    ("naive_bayes", "Naive Bayes", "NB", "naive_bayes"),
    ("svm", "SVM", "SVM", "svm"),
    ("bilstm", "BiLSTM", "BiLSTM", "bilstm"),
    ("transformer", "Transformer", "Transformer", "transformer"),
]
N_TEST, N_TEST_POS = 776, 98


def _from_csv(path):
    row = pd.read_csv(path, encoding="utf-8-sig").iloc[0].to_dict()
    return {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in row.items()}


def load_metrics(folder, prefix, results_root=RESULTS):
    """Trả về dict chỉ số chuẩn (Accuracy, Precision_Spam, ..., TP/FP/FN/TN) + cờ 'legacy'."""
    from common.metrics import counts_from_metrics
    d = Path(results_root) / folder
    csv = d / f"{prefix}_test_metrics.csv"
    legacy_json = d / "metrics.json"
    m = None
    if csv.is_file():
        m = _from_csv(csv)
        if "TP" not in m:                                   # BiLSTM bản cũ: chỉ có P/R/F1
            tp, fp, fn, tn = counts_from_metrics(m["Accuracy"], m["Precision_Spam"],
                                                 m["Recall_Spam"], N_TEST, N_TEST_POS)
            m.update({"TP": tp, "FP": fp, "FN": fn, "TN": tn, "counts_reconstructed": True})
    elif legacy_json.is_file():                             # Transformer bản cũ
        j = json.loads(legacy_json.read_text(encoding="utf-8"))
        m = {"Accuracy": j["accuracy"], "Precision_Spam": j["precision"], "Recall_Spam": j["recall"],
             "F1_Spam": j["f1"], "ROC_AUC": j.get("roc_auc"), "TP": j["TP"], "FP": j["FP"],
             "FN": j["FN"], "TN": j["TN"], "seed": j.get("seed"), "best_epoch": j.get("best_epoch")}
    if m is None:
        return None
    m["has_predictions"] = (d / "test_predictions.csv").is_file()
    return m


def load_seed_metrics(folder, prefix, results_root=RESULTS):
    """Các lần chạy phụ (results/<model>/seeds/<tag>/): trả về list dict."""
    out = []
    seeds_dir = Path(results_root) / folder / "seeds"
    if seeds_dir.is_dir():
        for sub in sorted(seeds_dir.iterdir()):
            f = sub / f"{prefix}_test_metrics.csv"
            if f.is_file():
                out.append(_from_csv(f))
    return out


def load_predictions(folder, results_root=RESULTS):
    p = Path(results_root) / folder / "test_predictions.csv"
    return pd.read_csv(p, encoding="utf-8") if p.is_file() else None

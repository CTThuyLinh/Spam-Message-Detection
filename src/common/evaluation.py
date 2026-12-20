"""Lưu kết quả đánh giá theo MỘT định dạng thống nhất cho cả 4 mô hình."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

from .data import load_splits, near_duplicate_mask
from .metrics import binary_metrics


def plot_confusion(tp, fp, fn, tn, title, path):
    cm = np.array([[tn, fp], [fn, tp]])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Ham", "Spam"]); ax.set_yticks([0, 1], ["Ham", "Spam"])
    ax.set_xlabel("Dự đoán"); ax.set_ylabel("Thực tế"); ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def save_evaluation(results_dir, prefix, title, y_true, proba, threshold=0.5, extra=None):
    """Ghi: <prefix>_test_metrics.csv, <prefix>_classification_report.txt,
    <prefix>_confusion_matrix.png và test_predictions.csv (thứ tự = test.csv).

    Ngoài chỉ số trên toàn bộ test, còn tính thêm trên "test sạch" (loại các tin có
    bản gần-trùng trong train) để kiểm tra mức độ rò rỉ dữ liệu.
    """
    results_dir = Path(results_dir); results_dir.mkdir(parents=True, exist_ok=True)
    train_df, _, test_df = load_splits()
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    assert len(y_true) == len(test_df), "Thứ tự/độ dài dự đoán phải khớp test.csv"
    y_pred = (proba >= threshold).astype(int)

    m = binary_metrics(y_true, y_pred, proba)
    dup = near_duplicate_mask(train_df, test_df)
    clean = ~dup
    mc = binary_metrics(y_true[clean], y_pred[clean], proba[clean])
    m.update({f"{k}_clean": mc[k] for k in ("Accuracy", "Precision_Spam", "Recall_Spam", "F1_Spam")})
    m["n_test"], m["n_test_clean"] = int(len(y_true)), int(clean.sum())
    if extra:
        m.update(extra)

    pd.DataFrame([m]).round(6).to_csv(results_dir / f"{prefix}_test_metrics.csv", index=False)
    (results_dir / f"{prefix}_classification_report.txt").write_text(
        f"{title} - tập test ({len(y_true)} mẫu), ngưỡng = {threshold}\n\n"
        + classification_report(y_true, y_pred, target_names=["Ham", "Spam"], digits=4),
        encoding="utf-8")
    plot_confusion(m["TP"], m["FP"], m["FN"], m["TN"], title,
                   results_dir / f"{prefix}_confusion_matrix.png")
    pd.DataFrame({"message": test_df["message"], "label": y_true, "pred": y_pred,
                  "p_spam": proba.round(6), "near_dup_train": dup}
                 ).to_csv(results_dir / "test_predictions.csv", index=False, encoding="utf-8")
    return m


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

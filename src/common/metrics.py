"""Chỉ số đánh giá + khoảng tin cậy bootstrap + kiểm định McNemar."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)


def confusion_counts(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    return tp, fp, fn, tn


def binary_metrics(y_true, y_pred, proba=None):
    """Spam = lớp dương (1). Trả về dict các chỉ số."""
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0)
    tp, fp, fn, tn = confusion_counts(y_true, y_pred)
    out = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision_Spam": float(p), "Recall_Spam": float(r), "F1_Spam": float(f1),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }
    if proba is not None and len(set(y_true.tolist())) == 2:
        proba = np.asarray(proba, dtype=float)
        out["ROC_AUC"] = float(roc_auc_score(y_true, proba))
        out["PR_AUC"] = float(average_precision_score(y_true, proba))
    return out


def arrays_from_counts(tp, fp, fn, tn):
    """Dựng lại (y_true, y_pred) từ ma trận nhầm lẫn — chỉ dùng cho khoảng tin cậy."""
    y_true = np.array([1] * (tp + fn) + [0] * (fp + tn))
    y_pred = np.array([1] * tp + [0] * fn + [1] * fp + [0] * tn)
    return y_true, y_pred


def counts_from_metrics(accuracy, precision, recall, n, n_pos):
    """Suy ra TP/FP/FN/TN từ Accuracy/Precision/Recall + cỡ mẫu (khi không có dự đoán gốc)."""
    tp = int(round(recall * n_pos))
    fp = int(round(tp / precision - tp)) if precision > 0 else 0
    fn = n_pos - tp
    tn = n - tp - fp - fn
    return tp, fp, fn, tn


def bootstrap_ci(y_true, y_pred, metrics=("Precision_Spam", "Recall_Spam", "F1_Spam", "Accuracy"),
                 n_boot=2000, seed=0, alpha=0.05):
    """Khoảng tin cậy bootstrap (percentile) cho các chỉ số theo nhãn dự đoán."""
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    n = len(y_true)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    t, p = y_true[idx], y_pred[idx]
    tp = ((t == 1) & (p == 1)).sum(1).astype(float)
    fp = ((t == 0) & (p == 1)).sum(1).astype(float)
    fn = ((t == 1) & (p == 0)).sum(1).astype(float)
    tn = ((t == 0) & (p == 0)).sum(1).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    acc = (tp + tn) / n
    series = {"Precision_Spam": prec, "Recall_Spam": rec, "F1_Spam": f1, "Accuracy": acc}
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {m: [float(np.percentile(series[m], lo)), float(np.percentile(series[m], hi))]
            for m in metrics}


def mcnemar_exact(y_true, pred_a, pred_b):
    """McNemar (kiểm định chính xác nhị thức) so sánh 2 mô hình trên CÙNG tập test."""
    from scipy.stats import binomtest
    y_true = np.asarray(y_true).astype(int)
    ca = np.asarray(pred_a).astype(int) == y_true
    cb = np.asarray(pred_b).astype(int) == y_true
    b = int((ca & ~cb).sum())      # A đúng, B sai
    c = int((~ca & cb).sum())      # A sai, B đúng
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return {"a_only_correct": b, "b_only_correct": c, "p_value": p}


"""
Đánh giá độ ổn định của Naive Bayes và SVM bằng Repeated Stratified
Cross-Validation (5-fold x 3 lần lặp) trên tập Train.

Các mô hình sử dụng cấu hình siêu tham số đã được lựa chọn dựa trên
tập Validation. Trong mỗi fold, pipeline được huấn luyện trên phần
Train của fold và đánh giá trên phần còn lại.

Kết quả được lưu tại:
results/cv_robustness.csv

Các chỉ số báo cáo gồm trung bình và độ lệch chuẩn của:
F1-score, Precision, Recall và Accuracy đối với lớp Spam.

Lưu ý: Đây là đánh giá mức độ ổn định của các cấu hình đã lựa chọn,
không phải Nested Cross-Validation hoặc đánh giá độc lập hoàn toàn
với quá trình lựa chọn siêu tham số.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common.metrics import binary_metrics        # noqa: E402
from common.ml_models import build_pipeline, spam_proba   # noqa: E402
import json                                        # noqa: E402

MODELS = {"naive_bayes": ("Naive Bayes", "NB"), "svm": ("SVM", "SVM")}


def main(n_splits=5, n_repeats=3, seed=42):
    df = pd.read_csv(
        PROJECT_ROOT / "data" / "processed" / "splits" / "train.csv",
        encoding="utf-8"
    )
    df = df.dropna().reset_index(drop=True)
    X, y = df["message"].astype(str).to_numpy(), (df["label"].str.lower() == "spam").astype(int).to_numpy()
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)

    rows = []
    for kind, (name, folder) in MODELS.items():
        params = json.loads((PROJECT_ROOT / "results" / folder / "best_params.json").read_text(encoding="utf-8"))
        scores = []
        for tr, te in rskf.split(X, y):
            labels = np.where(y[tr] == 1, "spam", "ham")
            pipe = build_pipeline(kind, params).fit(X[tr], labels)
            m = binary_metrics(y[te], (spam_proba(pipe, X[te]) >= 0.5).astype(int))
            scores.append(m)
        s = pd.DataFrame(scores)
        rows.append({"model": name, "folds": len(scores),
                     **{f"{k}_mean": s[k].mean() for k in ("F1_Spam", "Precision_Spam", "Recall_Spam", "Accuracy")},
                     **{f"{k}_std": s[k].std(ddof=1) for k in ("F1_Spam", "Precision_Spam", "Recall_Spam", "Accuracy")}})
        print(name, "F1 = %.4f ± %.4f" % (rows[-1]["F1_Spam_mean"], rows[-1]["F1_Spam_std"]))
    pd.DataFrame(rows).round(5).to_csv(PROJECT_ROOT / "results" / "cv_robustness.csv", index=False)


if __name__ == "__main__":
    main()

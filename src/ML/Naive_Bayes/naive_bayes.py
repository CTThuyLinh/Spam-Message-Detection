"""
Naive Bayes cho phát hiện tin nhắn rác.

So với bản đầu: (1) dùng tiền xử lý chung, (2) CHỌN siêu tham số bằng tập validation
(alpha, n-gram, Multinomial/Complement) thay vì để alpha=1.0 mặc định, (3) lưu dự đoán
test + chỉ số mở rộng (AUC, MCC, thời gian) để so sánh công bằng với 3 mô hình còn lại.
"""
import itertools
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from common.data import load_splits                                   # noqa: E402
from common.evaluation import save_evaluation, save_json              # noqa: E402
from common.metrics import binary_metrics                             # noqa: E402
from common.ml_models import (build_pipeline, file_size_kb, linear_term_weights,  # noqa: E402
                              make_vectorizer, spam_proba, time_inference)

MODEL_PATH = PROJECT_ROOT / "models" / "NB" / "naive_bayes_model.joblib"
RESULT_DIR = PROJECT_ROOT / "results" / "NB"

GRID = {
    "variant": ["multinomial", "complement"],
    "ngram": [(1, 1), (1, 2)],
    "alpha": [1.0, 0.5, 0.2, 0.1, 0.05, 0.01],
}


def main():
    train, val, test = load_splits()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # ---- Tìm siêu tham số: huấn luyện trên train, chọn theo F1(spam) trên validation
    rows = []
    for variant, ngram, alpha in itertools.product(GRID["variant"], GRID["ngram"], GRID["alpha"]):
        params = {"variant": variant, "ngram": ngram, "alpha": alpha}
        pipe = build_pipeline("naive_bayes", params).fit(train["message"], train["label"])
        pred = (spam_proba(pipe, val["message"]) >= 0.5).astype(int)
        m = binary_metrics(val["y"], pred)
        rows.append({"variant": variant, "ngram": str(ngram), "alpha": alpha,
                     "val_precision": m["Precision_Spam"], "val_recall": m["Recall_Spam"],
                     "val_f1": m["F1_Spam"]})
    grid = pd.DataFrame(rows)
    grid.round(4).to_csv(RESULT_DIR / "naive_bayes_grid_search.csv", index=False)

    best = grid.sort_values("val_f1", ascending=False, kind="stable").iloc[0]
    best_params = {"variant": best["variant"], "ngram": list(eval(best["ngram"])),
                   "alpha": float(best["alpha"])}
    print("Cấu hình tốt nhất (validation F1 = %.4f): %s" % (best["val_f1"], best_params))

    # ---- Huấn luyện lại với cấu hình tốt nhất và đánh giá 1 lần trên test
    t0 = time.perf_counter()
    model = build_pipeline("naive_bayes", best_params).fit(train["message"], train["label"])
    train_time = time.perf_counter() - t0
    joblib.dump(model, MODEL_PATH)

    proba = spam_proba(model, test["message"])
    metrics = save_evaluation(
        RESULT_DIR, "naive_bayes", "Naive Bayes", test["y"], proba,
        extra={"val_F1_Spam": float(best["val_f1"]), "train_time_s": round(train_time, 3),
               "infer_ms_per_msg": round(time_inference(model, test["message"]), 3),
               "model_size_kb": file_size_kb(MODEL_PATH), "n_params": int(model.named_steps["clf"].feature_log_prob_.size)})
    save_json(RESULT_DIR / "best_params.json", best_params)

    # ---- Từ khóa nghiêng về spam / ham (giải thích mô hình)
    w = linear_term_weights(model, "naive_bayes")
    names = np.array(model.named_steps["tfidf"].get_feature_names_out())
    order = np.argsort(w)
    pd.DataFrame({"term": names[order[::-1][:25]], "weight": w[order[::-1][:25]].round(4),
                  "direction": "spam"}).to_csv(RESULT_DIR / "top_features_spam.csv", index=False)
    pd.DataFrame({"term": names[order[:25]], "weight": w[order[:25]].round(4),
                  "direction": "ham"}).to_csv(RESULT_DIR / "top_features_ham.csv", index=False)

    print({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})


if __name__ == "__main__":
    main()

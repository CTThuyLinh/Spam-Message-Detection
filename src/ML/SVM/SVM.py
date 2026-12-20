"""
SVM (kernel tuyến tính) cho phát hiện tin nhắn rác.

So với bản đầu: (1) dùng tiền xử lý chung (bỏ stop_words vì các từ như "to", "call", "free"
mang tín hiệu spam), (2) lưới tìm kiếm gồm C, n-gram, class_weight chọn bằng validation
(thống nhất với 3 mô hình còn lại, thay vì CV trên train), (3) có xác suất hiệu chỉnh
(Platt scaling) để giao diện hiển thị độ tin cậy, (4) lưu dự đoán test + chỉ số mở rộng.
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
                              spam_proba, time_inference)

MODEL_PATH = PROJECT_ROOT / "models" / "SVM" / "svm_spam_model.joblib"
RESULT_DIR = PROJECT_ROOT / "results" / "SVM"

GRID = {
    "ngram": [(1, 1), (1, 2)],
    "C": [0.1, 0.5, 1, 2, 5, 10],
    "class_weight": [None, "balanced"],
}


def main():
    train, val, test = load_splits()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for ngram, C, cw in itertools.product(GRID["ngram"], GRID["C"], GRID["class_weight"]):
        params = {"ngram": ngram, "C": C, "class_weight": cw}
        pipe = build_pipeline("svm", params).fit(train["message"], train["label"])
        pred = (spam_proba(pipe, val["message"]) >= 0.5).astype(int)
        m = binary_metrics(val["y"], pred)
        rows.append({"ngram": str(ngram), "C": C, "class_weight": str(cw),
                     "val_precision": m["Precision_Spam"], "val_recall": m["Recall_Spam"],
                     "val_f1": m["F1_Spam"]})
        print(rows[-1])
    grid = pd.DataFrame(rows)
    grid.round(4).to_csv(RESULT_DIR / "svm_C_comparison.csv", index=False)  # giữ tên file cũ

    best = grid.sort_values("val_f1", ascending=False, kind="stable").iloc[0]
    best_params = {"ngram": list(eval(best["ngram"])), "C": float(best["C"]),
                   "class_weight": None if best["class_weight"] == "None" else best["class_weight"]}
    print("Cấu hình tốt nhất (validation F1 = %.4f): %s" % (best["val_f1"], best_params))

    t0 = time.perf_counter()
    model = build_pipeline("svm", best_params).fit(train["message"], train["label"])
    train_time = time.perf_counter() - t0
    joblib.dump(model, MODEL_PATH)

    proba = spam_proba(model, test["message"])
    metrics = save_evaluation(
        RESULT_DIR, "svm", "SVM", test["y"], proba,
        extra={"val_F1_Spam": float(best["val_f1"]), "train_time_s": round(train_time, 3),
               "infer_ms_per_msg": round(time_inference(model, test["message"]), 3),
               "model_size_kb": file_size_kb(MODEL_PATH),
               "n_params": int(len(model.named_steps["tfidf"].vocabulary_))})
    save_json(RESULT_DIR / "best_params.json", best_params)

    w = linear_term_weights(model, "svm")
    names = np.array(model.named_steps["tfidf"].get_feature_names_out())
    order = np.argsort(w)
    pd.DataFrame({"term": names[order[::-1][:25]], "weight": w[order[::-1][:25]].round(4),
                  "direction": "spam"}).to_csv(RESULT_DIR / "top_features_spam.csv", index=False)
    pd.DataFrame({"term": names[order[:25]], "weight": w[order[:25]].round(4),
                  "direction": "ham"}).to_csv(RESULT_DIR / "top_features_ham.csv", index=False)

    print({k: round(v, 4) if isinstance(v, float) else v for k, v in metrics.items()})


if __name__ == "__main__":
    main()

"""
Tổng hợp kết quả 4 mô hình -> results/summary.json và frontend/js/summary_data.js
(trang compare.html đọc file .js này nên KHÔNG cần điền số liệu thủ công).
"""
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from analysis.model_results import (MODELS, RESULTS, load_metrics, load_seed_metrics)   # noqa: E402
from common.data import load_splits, near_duplicate_mask                                 # noqa: E402

FRONTEND_JS = PROJECT_ROOT / "frontend" / "js" / "summary_data.js"
KEEP = ["Accuracy", "Precision_Spam", "Recall_Spam", "F1_Spam", "ROC_AUC", "PR_AUC", "MCC",
        "TP", "FP", "FN", "TN", "Accuracy_clean", "Precision_Spam_clean", "Recall_Spam_clean",
        "F1_Spam_clean", "n_test_clean"]
RUNTIME = ["train_time_s", "infer_ms_per_msg", "model_size_kb", "n_params"]


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else round(float(v), 6)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _read_json(name):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def model_status(key, m):
    """Mức độ 'thống nhất quy trình' của kết quả đang có."""
    if key in ("naive_bayes", "svm"):
        return True, ["Tiền xử lý chung; siêu tham số chọn bằng validation; xác suất/dự đoán đã lưu."]
    if key == "transformer":
        return True, ["Dùng tiền xử lý chung và pos_weight căn bậc hai; kết quả hiện có là 1 seed."]
    # BiLSTM
    if m.get("preprocess") == "shared":
        return True, ["Đã huấn luyện theo quy trình thống nhất (tiền xử lý chung, pos_weight căn bậc hai)."]
    return False, ["Kết quả của lần chạy CŨ: tiền xử lý riêng (chỉ a-z0-9) và pos_weight đầy đủ. "
                   "Cần chạy lại: python src/run_all.py --train-dl để so sánh công bằng."]


def main():
    train, val, test = load_splits()
    dup_test = near_duplicate_mask(train, test)
    dataset = {"n_train": len(train), "n_val": len(val), "n_test": len(test),
               "n_total": len(train) + len(val) + len(test),
               "spam_ratio_pct": round(100 * pd.concat([train, val, test])["y"].mean(), 2),
               "n_test_spam": int(test["y"].sum()),
               "n_test_near_dup": int(dup_test.sum()),
               "n_test_spam_near_dup": int((dup_test & (test["y"] == 1)).sum())}

    sig = _read_json("significance.json") or {}
    models = []
    for key, name, folder, prefix in MODELS:
        m = load_metrics(folder, prefix)
        if m is None:
            continue
        unified, notes = model_status(key, m)
        entry = {"key": key, "name": name, "unified_protocol": unified, "notes": notes,
                 "metrics": {k: _clean(m[k]) for k in KEEP if m.get(k) is not None},
                 "runtime": {k: _clean(m[k]) for k in RUNTIME if m.get(k) is not None},
                 "has_predictions": bool(m.get("has_predictions")),
                 "ci": sig.get("bootstrap_ci", {}).get(name)}
        if "model_size_kb" not in entry["runtime"]:     # kết quả cũ: lấy kích thước file thực tế
            files = list((PROJECT_ROOT / "models" / folder).glob("best_*"))
            if files:
                entry["runtime"]["model_size_kb"] = round(files[0].stat().st_size / 1024.0, 1)
        seeds = load_seed_metrics(folder, prefix)
        if seeds:
            df = pd.DataFrame(seeds)
            entry["seeds"] = {"n": len(df), **{f"{k}_mean": _clean(df[k].mean()) for k in
                              ("F1_Spam", "Precision_Spam", "Recall_Spam", "Accuracy") if k in df},
                              **{f"{k}_std": _clean(df[k].std(ddof=1)) for k in
                                 ("F1_Spam", "Precision_Spam", "Recall_Spam", "Accuracy") if k in df}}
        models.append(entry)

    cv = None
    if (RESULTS / "cv_robustness.csv").is_file():
        cv = [{k: _clean(v) for k, v in r.items()} for r in
              pd.read_csv(RESULTS / "cv_robustness.csv").to_dict("records")]

    summary = {"generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
               "dataset": dataset, "models": models, "mcnemar": sig.get("mcnemar", []),
               "cv_robustness": cv, "errors": _read_json("error_summary.json")}
    (RESULTS / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    FRONTEND_JS.parent.mkdir(parents=True, exist_ok=True)
    FRONTEND_JS.write_text("// File tự sinh bởi src/analysis/build_summary.py - KHÔNG sửa tay\n"
                           "window.SUMMARY = " + json.dumps(summary, ensure_ascii=False) + ";\n", encoding="utf-8")
    print("Đã ghi results/summary.json và frontend/js/summary_data.js")
    for e in models:
        print(f"  {e['name']:12s} F1={e['metrics']['F1_Spam']:.4f}  unified={e['unified_protocol']}")


if __name__ == "__main__":
    main()

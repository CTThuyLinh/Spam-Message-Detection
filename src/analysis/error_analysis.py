"""
Phân tích lỗi: liệt kê các tin test mà ít nhất một mô hình dự đoán sai
(chỉ gồm mô hình đã có results/<model>/test_predictions.csv).
Đầu ra: results/error_analysis.csv và results/error_summary.json
"""
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from analysis.model_results import MODELS, RESULTS, load_predictions   # noqa: E402
from common.evaluation import save_json                                 # noqa: E402


def main():
    frames = {}
    for key, name, folder, prefix in MODELS:
        pr = load_predictions(folder)
        if pr is not None:
            frames[name] = pr
    if not frames:
        print("Chưa có test_predictions.csv nào."); return
    base = next(iter(frames.values()))[["message", "label", "near_dup_train"]].copy()
    base["label"] = base["label"].map({1: "spam", 0: "ham"})
    wrong = pd.DataFrame(index=base.index)
    for name, pr in frames.items():
        base[f"pred_{name}"] = pr["pred"].map({1: "spam", 0: "ham"})
        base[f"p_spam_{name}"] = pr["p_spam"]
        wrong[name] = pr["pred"].to_numpy() != pr["label"].to_numpy()
    base["n_models_wrong"] = wrong.sum(axis=1)
    err = base[base["n_models_wrong"] > 0].sort_values("n_models_wrong", ascending=False)
    err.to_csv(RESULTS / "error_analysis.csv", index=False, encoding="utf-8")

    summary = {"models": list(frames),
               "n_wrong_by_model": {n: int(wrong[n].sum()) for n in frames},
               "all_wrong": int((wrong.sum(axis=1) == len(frames)).sum()),
               "any_wrong": int((wrong.sum(axis=1) > 0).sum()),
               "fn_by_model": {n: int(((frames[n]["label"] == 1) & (frames[n]["pred"] == 0)).sum()) for n in frames},
               "fp_by_model": {n: int(((frames[n]["label"] == 0) & (frames[n]["pred"] == 1)).sum()) for n in frames}}
    save_json(RESULTS / "error_summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()

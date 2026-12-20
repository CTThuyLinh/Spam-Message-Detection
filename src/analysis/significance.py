"""
Khoảng tin cậy bootstrap 95% cho Precision/Recall/F1/Accuracy của từng mô hình và
kiểm định McNemar giữa từng cặp mô hình (nếu có dự đoán test của cả hai).

Đầu ra: results/significance.json
Với mô hình chưa có file test_predictions.csv (vd BiLSTM/Transformer bản chạy cũ), khoảng tin
cậy được dựng lại từ ma trận nhầm lẫn (đủ cho CI); McNemar cần dự đoán từng mẫu nên bị bỏ qua.
"""
import itertools
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from analysis.model_results import MODELS, RESULTS, load_metrics, load_predictions   # noqa: E402
from common.evaluation import save_json                                              # noqa: E402
from common.metrics import arrays_from_counts, bootstrap_ci, mcnemar_exact          # noqa: E402


def main():
    out = {"bootstrap_ci": {}, "mcnemar": [], "ci_source": {}}
    preds = {}
    for key, name, folder, prefix in MODELS:
        pr = load_predictions(folder)
        if pr is not None:
            preds[name] = pr
            y_true, y_pred = pr["label"].to_numpy(), pr["pred"].to_numpy()
            out["ci_source"][name] = "predictions"
        else:
            m = load_metrics(folder, prefix)
            if m is None:
                continue
            y_true, y_pred = arrays_from_counts(m["TP"], m["FP"], m["FN"], m["TN"])
            out["ci_source"][name] = "confusion_counts"
        out["bootstrap_ci"][name] = bootstrap_ci(y_true, y_pred)

    for a, b in itertools.combinations(preds, 2):
        pa, pb = preds[a], preds[b]
        if (pa["label"].to_numpy() == pb["label"].to_numpy()).all():
            r = mcnemar_exact(pa["label"], pa["pred"], pb["pred"])
            out["mcnemar"].append({"model_a": a, "model_b": b, **r})
    save_json(RESULTS / "significance.json", out)
    for name, ci in out["bootstrap_ci"].items():
        lo, hi = ci["F1_Spam"]
        print(f"{name:12s} F1 95% CI: [{lo:.3f}, {hi:.3f}]  ({out['ci_source'][name]})")
    for r in out["mcnemar"]:
        print(f"McNemar {r['model_a']} vs {r['model_b']}: p = {r['p_value']:.3f}")


if __name__ == "__main__":
    main()

"""
Nạp và chạy 4 mô hình phát hiện tin nhắn rác.

Nâng cấp so với bản đầu:
  * nạp từng mô hình độc lập: thiếu PyTorch hay thiếu 1 file mô hình KHÔNG làm sập cả hệ thống,
    mô hình nào lỗi sẽ được báo rõ lý do (xem ModelLoader.errors / API /api/models);
  * SVM nay có xác suất (hiệu chỉnh Platt);
  * giải thích dự đoán cho Naive Bayes/SVM (các từ đóng góp nhiều nhất);
  * predict_all(): chạy cả 4 mô hình cho cùng một tin nhắn (phục vụ so sánh trực tiếp);
  * bỏ các dòng print gỡ lỗi.
"""
import sys
import time
from pathlib import Path

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
LSTM_DIR = SRC_DIR / "DL" / "LSTM"
TRANSFORMER_DIR = SRC_DIR / "DL" / "transformer"

# `common` cần có trong sys.path vì pipeline NB/SVM tham chiếu common.preprocess.tokenize
for p in (SRC_DIR, LSTM_DIR, TRANSFORMER_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

MODEL_KEYS = ["naive_bayes", "svm", "bilstm", "transformer"]
MODEL_NAMES = {"naive_bayes": "Naive Bayes", "svm": "SVM",
               "bilstm": "BiLSTM", "transformer": "Transformer"}


class ModelLoader:
    def __init__(self):
        self.predictors = {}      # key -> hàm (message) -> (label, p_spam)
        self.errors = {}          # key -> lý do không nạp được
        self._pipes = {}          # key -> pipeline sklearn (để giải thích)
        self._weights = {}        # key -> trọng số từng đặc trưng

        print("Đang tải các mô hình...")
        for key, loader in (("naive_bayes", self._load_nb), ("svm", self._load_svm),
                            ("bilstm", self._load_bilstm), ("transformer", self._load_transformer)):
            try:
                loader()
                print(f"  [OK]  {MODEL_NAMES[key]}")
            except Exception as exc:                     # noqa: BLE001
                self.errors[key] = f"{type(exc).__name__}: {exc}"
                print(f"  [LỖI] {MODEL_NAMES[key]}: {self.errors[key]}")
        print(f"Đã tải {len(self.predictors)}/{len(MODEL_KEYS)} mô hình.")

    # ------------------------------------------------------------------ nạp mô hình
    def _load_sklearn(self, key, path):
        from common.ml_models import linear_term_weights
        pipe = joblib.load(path)
        classes = list(pipe.classes_)
        spam_idx = classes.index("spam")

        def predict(message):
            proba = pipe.predict_proba([message])[0]
            p_spam = float(proba[spam_idx])
            return ("spam" if p_spam >= 0.5 else "ham"), p_spam

        self.predictors[key] = predict
        self._pipes[key] = pipe
        self._weights[key] = linear_term_weights(pipe, key)

    def _load_nb(self):
        self._load_sklearn("naive_bayes", PROJECT_ROOT / "models" / "NB" / "naive_bayes_model.joblib")

    def _load_svm(self):
        self._load_sklearn("svm", PROJECT_ROOT / "models" / "SVM" / "svm_spam_model.joblib")

    def _load_bilstm(self):
        from lstm_predict import BiLSTMPredictor
        model = BiLSTMPredictor(str(PROJECT_ROOT / "models" / "BiLSTM" / "best_bilstm_model.pt"))
        self.predictors["bilstm"] = lambda m: model.predict(m)

    def _load_transformer(self):
        from transformer_model import SpamPredictor
        model = SpamPredictor(str(PROJECT_ROOT / "models" / "Transformer" / "best_transformer_model.pth"),
                              device="cpu")
        self.predictors["transformer"] = lambda m: model.predict(m)

    # ------------------------------------------------------------------ dự đoán
    def available_models(self):
        return [{"key": k, "name": MODEL_NAMES[k], "available": k in self.predictors,
                 "error": self.errors.get(k)} for k in MODEL_KEYS]

    def _explain(self, key, message, top=5):
        """Các từ đóng góp nhiều nhất vào kết luận (chỉ cho mô hình tuyến tính NB/SVM)."""
        pipe = self._pipes.get(key)
        if pipe is None:
            return None
        tfidf = pipe.named_steps["tfidf"]
        x = tfidf.transform([message]).tocoo()
        if x.nnz == 0:
            return {"spam_terms": [], "ham_terms": []}
        names = tfidf.get_feature_names_out()[x.col]
        contrib = x.data * self._weights[key][x.col]
        order = np.argsort(contrib)
        spam = [{"term": str(names[i]), "score": round(float(contrib[i]), 4)}
                for i in order[::-1][:top] if contrib[i] > 0]
        ham = [{"term": str(names[i]), "score": round(float(contrib[i]), 4)}
               for i in order[:top] if contrib[i] < 0]
        return {"spam_terms": spam, "ham_terms": ham}

    def predict(self, message, model_name, explain=True):
        """Dự đoán 1 tin nhắn bằng 1 mô hình. Giữ nguyên định dạng kết quả của bản cũ."""
        if model_name not in MODEL_KEYS:
            raise ValueError("Mô hình không hợp lệ!")
        if model_name not in self.predictors:
            raise RuntimeError(f"Mô hình {MODEL_NAMES[model_name]} chưa sẵn sàng: "
                               f"{self.errors.get(model_name, 'không rõ lý do')}")
        t0 = time.perf_counter()
        label, p_spam = self.predictors[model_name](message)
        out = {"prediction": label,
               "probability": {"ham": 1.0 - float(p_spam), "spam": float(p_spam)},
               "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
        if explain:
            expl = self._explain(model_name, message)
            if expl is not None:
                out["explanation"] = expl
        return out

    def predict_all(self, message):
        """Chạy cả 4 mô hình; mô hình lỗi/chưa nạp được trả về {'error': ...}."""
        results = {}
        for key in MODEL_KEYS:
            try:
                results[key] = self.predict(message, key)
            except Exception as exc:                     # noqa: BLE001
                results[key] = {"error": str(exc)}
        return results

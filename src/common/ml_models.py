"""Xây pipeline cho 2 mô hình học máy truyền thống (dùng chung tiền xử lý)."""
import time
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from .preprocess import tokenize


def make_vectorizer(ngram=(1, 1)):
    # tokenizer dùng chung -> lowercase=False, token_pattern=None
    return TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                           ngram_range=tuple(ngram), sublinear_tf=True)


def make_classifier(kind, params):
    if kind == "naive_bayes":
        cls = ComplementNB if params.get("variant") == "complement" else MultinomialNB
        return cls(alpha=params["alpha"])
    if kind == "svm":
        base = SVC(kernel="linear", C=params["C"], class_weight=params.get("class_weight"))
        # Hiệu chỉnh xác suất (Platt) để giao diện hiển thị được độ tin cậy;
        # nhãn dự đoán và xác suất luôn nhất quán vì cùng lấy từ mô hình hiệu chỉnh.
        return CalibratedClassifierCV(base, method="sigmoid", cv=5)
    raise ValueError(kind)


def build_pipeline(kind, params):
    return Pipeline([("tfidf", make_vectorizer(params.get("ngram", (1, 1)))),
                     ("clf", make_classifier(kind, params))])


def spam_proba(model, texts):
    classes = list(model.classes_)
    return model.predict_proba(list(texts))[:, classes.index("spam")]


def time_inference(model, texts, n=200):
    texts = list(texts)[:n]
    t = time.perf_counter()
    for s in texts:
        model.predict_proba([s])
    return (time.perf_counter() - t) / max(len(texts), 1) * 1000.0


def file_size_kb(path):
    return round(Path(path).stat().st_size / 1024.0, 1)


def linear_term_weights(model, kind):
    """Trọng số 'nghiêng về spam' của từng đặc trưng (để giải thích dự đoán)."""
    clf = model.named_steps["clf"]
    if kind == "naive_bayes":
        lp = clf.feature_log_prob_
        return lp[1] - lp[0]
    coefs = []
    for cc in clf.calibrated_classifiers_:
        est = getattr(cc, "estimator", None) or getattr(cc, "base_estimator")
        c = est.coef_
        coefs.append(c.toarray()[0] if hasattr(c, "toarray") else np.asarray(c)[0])
    return np.mean(coefs, axis=0)

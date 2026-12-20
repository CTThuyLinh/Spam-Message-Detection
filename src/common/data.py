"""Đọc dữ liệu đã chia sẵn (train/validation/test) và kiểm tra rò rỉ gần-trùng."""
from pathlib import Path

import numpy as np
import pandas as pd

from .preprocess import normalize_key

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"
LABELS = ["ham", "spam"]


def load_split(name: str) -> pd.DataFrame:
    """name in {'train','validation','test'} -> DataFrame[message, label, y(0/1)]."""
    path = SPLIT_DIR / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Khong tim thay {path}. Hay chay src/split_data.py truoc.")
    df = pd.read_csv(path, encoding="utf-8")
    df = df.dropna(subset=["message", "label"]).reset_index(drop=True)
    df["message"] = df["message"].astype(str)
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["y"] = (df["label"] == "spam").astype(int)
    return df


def load_splits():
    return load_split("train"), load_split("validation"), load_split("test")


def near_duplicate_mask(train_df: pd.DataFrame, other_df: pd.DataFrame) -> np.ndarray:
    """True nếu tin trong `other_df` có bản gần-trùng (sau chuẩn hóa) trong train."""
    seen = set(train_df["message"].map(normalize_key))
    return other_df["message"].map(normalize_key).isin(seen).to_numpy()

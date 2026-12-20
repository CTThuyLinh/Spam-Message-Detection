
import sys
from pathlib import Path
from collections import Counter

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 1. XAC DINH DUONG DAN DU LIEU
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

# lstm_dataset.py nằm tại src/DL/LSTM/
PROJECT_ROOT = SCRIPT_DIR.parents[2]

SPLIT_DIR = PROJECT_ROOT / "data" / "processed" / "splits"

# Dùng tiền xử lý CHUNG của cả 4 mô hình (src/common/preprocess.py)
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from common.preprocess import tokenize, legacy_tokenize  # noqa: E402


# ============================================================
# 2. LAM SACH VAN BAN
# ============================================================

def clean_text(text: str, preprocess: str = "shared") -> list[str]:
    """preprocess = "shared": tiền xử lý chung 4 mô hình (mặc định, dùng khi huấn luyện mới)
                  = "legacy": cách làm sạch cũ của BiLSTM (chỉ để đọc checkpoint cũ)."""
    if preprocess == "legacy":
        return legacy_tokenize(text)
    return tokenize(text)


# ============================================================
# 3. DATASET
# ============================================================

class SpamDataset(Dataset):

    def __init__(
        self,
        texts: list[list[str]],
        labels: list[int],
        vocab: dict,
        max_len: int = 60
    ):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):

        tokens = self.texts[idx]

        # Chuyển từ thành các chỉ số trong vocabulary
        indices = [
            self.vocab.get(token, 1)
            for token in tokens[:self.max_len]
        ]

        # Độ dài thực tế trước khi thêm padding
        length = len(indices)

        # Xử lý trường hợp tin nhắn rỗng sau khi làm sạch
        if length == 0:
            length = 1

        # Thêm padding nếu câu ngắn hơn max_len
        if len(indices) < self.max_len:
            indices += [0] * (self.max_len - len(indices))

        return (
            torch.tensor(indices, dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.float),
            torch.tensor(length, dtype=torch.long)
        )


# ============================================================
# 4. DOC DU LIEU VA TAO DATALOADER
# ============================================================

def get_dataloaders(
    batch_size: int = 64,
    max_len: int = 60,
    min_freq: int = 2,
    preprocess: str = "shared",
    pos_weight_mode: str = "sqrt",
    seed: int = 42
):
    """pos_weight_mode: "sqrt" (căn bậc hai tỉ lệ Ham/Spam - thống nhất với Transformer),
    "full" (đúng tỉ lệ Ham/Spam - cách làm cũ của BiLSTM) hoặc "none"."""

    # Đọc 3 tập dữ liệu đã chia sẵn
    train_df = pd.read_csv(SPLIT_DIR / "train.csv")
    val_df = pd.read_csv(SPLIT_DIR / "validation.csv")
    test_df = pd.read_csv(SPLIT_DIR / "test.csv")

    # Chuyển nhãn ham/spam thành 0/1
    label_mapping = {
        "ham": 0,
        "spam": 1
    }

    for df in [train_df, val_df, test_df]:
        df["label"] = (
            df["label"]
            .astype(str)
            .str.lower()
            .map(label_mapping)
        )

        if df["label"].isna().any():
            raise ValueError("Phat hien nhan khong hop le trong du lieu!")

    # Làm sạch nội dung tin nhắn
    train_df["tokens"] = train_df["message"].apply(lambda t: clean_text(t, preprocess))
    val_df["tokens"] = val_df["message"].apply(lambda t: clean_text(t, preprocess))
    test_df["tokens"] = test_df["message"].apply(lambda t: clean_text(t, preprocess))

    # ========================================================
    # 5. XAY DUNG VOCABULARY CHI TU TRAIN
    # ========================================================

    counter = Counter(
        token
        for tokens in train_df["tokens"]
        for token in tokens
    )

    # 0: PAD, 1: UNK
    vocab = {
        "<PAD>": 0,
        "<UNK>": 1
    }

    for word, freq in counter.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)

    # ========================================================
    # 6. TAO DATASET
    # ========================================================

    train_ds = SpamDataset(
        train_df["tokens"].tolist(),
        train_df["label"].tolist(),
        vocab,
        max_len
    )

    val_ds = SpamDataset(
        val_df["tokens"].tolist(),
        val_df["label"].tolist(),
        vocab,
        max_len
    )

    test_ds = SpamDataset(
        test_df["tokens"].tolist(),
        test_df["label"].tolist(),
        vocab,
        max_len
    )

    # ========================================================
    # 7. TAO DATALOADER
    # ========================================================

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed)   # tái lập được theo seed
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False
    )

    # ========================================================
    # 8. TINH POS_WEIGHT
    # ========================================================

    num_ham = (train_df["label"] == 0).sum()
    num_spam = (train_df["label"] == 1).sum()

    ratio = float(num_ham / num_spam)
    if pos_weight_mode == "sqrt":
        ratio = ratio ** 0.5
    elif pos_weight_mode == "none":
        ratio = 1.0

    pos_weight = torch.tensor(
        [ratio],
        dtype=torch.float
    )

    # ========================================================
    # 9. KIEM TRA VA TRA VE
    # ========================================================

    print("\n========== KICH THUOC DU LIEU BiLSTM ==========")
    print("Train      :", len(train_ds))
    print("Validation :", len(val_ds))
    print("Test       :", len(test_ds))
    print("Vocabulary :", len(vocab))
    print("Pos weight :", round(pos_weight.item(), 4))

    return (
        train_loader,
        val_loader,
        test_loader,
        len(vocab),
        pos_weight,
        vocab
    )

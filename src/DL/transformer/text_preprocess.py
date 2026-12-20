"""
Tiền xử lý văn bản SMS + xây dựng từ điển (vocabulary) cho Transformer.

`clean_text` / `tokenize` nay nằm ở src/common/preprocess.py và được DÙNG CHUNG cho cả
4 mô hình; file này chỉ re-export lại (để code/checkpoint cũ vẫn chạy) và giữ lớp Vocab.
Với Transformer vẫn KHÔNG bỏ stopword, KHÔNG stemming để giữ thứ tự từ và ngữ cảnh.
"""
import sys
from collections import Counter
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2]          # .../src
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from common.preprocess import clean_text, tokenize  # noqa: E402,F401  (re-export)

PAD, UNK = "<pad>", "<unk>"
PAD_ID, UNK_ID = 0, 1


class Vocab:
    """Từ điển học TRÊN TẬP TRAIN (tránh data leakage như mục 1.2.3 của báo cáo)."""

    def __init__(self, token2id=None):
        self.token2id = token2id or {PAD: PAD_ID, UNK: UNK_ID}

    @classmethod
    def build(cls, token_lists, min_freq=2):
        counter = Counter(tok for toks in token_lists for tok in toks)
        token2id = {PAD: PAD_ID, UNK: UNK_ID}
        for tok, freq in counter.most_common():
            if freq >= min_freq:
                token2id[tok] = len(token2id)
        return cls(token2id)

    def __len__(self):
        return len(self.token2id)

    def encode(self, tokens, max_len):
        ids = [self.token2id.get(t, UNK_ID) for t in tokens[:max_len]]
        if not ids:                       # tin rỗng -> vẫn cần >= 1 token thật
            ids = [UNK_ID]
        return ids + [PAD_ID] * (max_len - len(ids))

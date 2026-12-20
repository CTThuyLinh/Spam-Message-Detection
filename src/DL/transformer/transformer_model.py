"""
Transformer Encoder cho bài toán phân loại tin nhắn rác (Spam = 1, Ham = 0).

Cài đặt "từ đầu" bằng PyTorch (không dùng nn.TransformerEncoder) để khớp với
Hình 1.3 và công thức Scaled Dot-Product Attention trong báo cáo:

    Attention(Q,K,V) = softmax(Q K^T / sqrt(d_k)) V

Luồng: Embedding -> + Positional Encoding -> N x EncoderLayer
       -> Masked Mean Pooling -> MLP -> 1 logit (xác suất spam = sigmoid(logit))
Mỗi EncoderLayer: Multi-Head Self-Attention + FFN, mỗi khối có Residual + LayerNorm.
"""
import math

import torch
import torch.nn as nn

from text_preprocess import PAD_ID, Vocab, tokenize


class PositionalEncoding(nn.Module):
    """Mã hóa vị trí hình sin/cos (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        assert d_model % 2 == 0, "d_model phải là số chẵn"
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):                            # x: (B, T, d_model)
        return self.dropout(x + self.pe[:, : x.size(1)])


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0, "d_model phải chia hết cho n_heads"
        self.h = n_heads
        self.dk = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask):
        # x: (B, T, d_model); pad_mask: (B, T) với True tại vị trí <pad>
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)  # (B, h, T, dk)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dk)                          # (B, h, T, T)
        scores = scores.masked_fill(pad_mask[:, None, None, :], float("-inf"))        # không chú ý vào <pad>
        attn = self.drop(torch.softmax(scores, dim=-1))
        ctx = (attn @ v).transpose(1, 2).reshape(B, T, self.h * self.dk)
        return self.out(ctx), attn


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad_mask):
        a, attn = self.attn(x, pad_mask)
        x = self.norm1(x + self.drop(a))             # Add & Norm
        x = self.norm2(x + self.drop(self.ffn(x)))   # Add & Norm
        return x, attn


class TransformerSpamClassifier(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=2, d_ff=256,
                 dropout=0.2, max_len=64):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pos = PositionalEncoding(d_model, max_len=max(max_len, 512), dropout=dropout)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(d_model, 64), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(64, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        with torch.no_grad():
            self.embed.weight[PAD_ID].zero_()

    def forward(self, input_ids, return_attn=False):
        pad_mask = input_ids.eq(PAD_ID)                                  # (B, T)
        x = self.pos(self.embed(input_ids) * math.sqrt(self.d_model))
        attns = []
        for layer in self.layers:
            x, a = layer(x, pad_mask)
            attns.append(a)
        keep = (~pad_mask).unsqueeze(-1).float()                          # (B, T, 1)
        pooled = (x * keep).sum(1) / keep.sum(1).clamp(min=1.0)           # mean pooling bỏ qua <pad>
        logits = self.classifier(pooled).squeeze(-1)                      # (B,)
        return (logits, attns) if return_attn else logits


# --------------------------------------------------------------------------- #
#  Nạp checkpoint .pth + dự đoán 1 tin nhắn (để bạn làm Web app gọi trực tiếp)
# --------------------------------------------------------------------------- #
class SpamPredictor:
    """
    Ví dụ dùng trong Web app:
        predictor = SpamPredictor("models/Transformer/best_transformer_model.pth")
        label, prob = predictor.predict("WINNER!! Claim your free prize now")
    """

    def __init__(self, checkpoint_path: str, device: str = "cpu"):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        self.cfg = ckpt["config"]
        self.vocab = Vocab(ckpt["vocab"])
        self.threshold = ckpt.get("threshold", 0.5)
        self.device = device
        self.model = TransformerSpamClassifier(
            vocab_size=len(self.vocab), d_model=self.cfg["d_model"], n_heads=self.cfg["n_heads"],
            n_layers=self.cfg["n_layers"], d_ff=self.cfg["d_ff"], dropout=self.cfg["dropout"],
            max_len=self.cfg["max_len"],
        ).to(device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def predict_proba(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        ids = [self.vocab.encode(tokenize(t), self.cfg["max_len"]) for t in texts]
        x = torch.tensor(ids, dtype=torch.long, device=self.device)
        return torch.sigmoid(self.model(x)).cpu().tolist()

    def predict(self, text: str):
        prob = self.predict_proba(text)[0]
        return ("spam" if prob >= self.threshold else "ham"), prob

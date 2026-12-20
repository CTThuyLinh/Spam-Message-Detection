"""
Huấn luyện Transformer Encoder phát hiện tin nhắn rác.

Đầu ra:
- models/Transformer/best_transformer_model.pth
- results/Transformer/history.csv
- results/Transformer/training_curves.png
- results/Transformer/confusion_matrix.png
- results/Transformer/metrics.json
- results/Transformer/classification_report.txt
- results/Transformer/test_predictions.csv, transformer_test_metrics.csv  (định dạng chung 4 mô hình)

Chạy nhiều seed (không ghi đè mô hình chính):  python train_transformer.py --seed 1 --tag seed_1
"""
import argparse
import json
import math
import os
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score, average_precision_score)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from pathlib import Path

from text_preprocess import Vocab, tokenize          # (text_preprocess tự thêm src/ vào sys.path)
from transformer_model import TransformerSpamClassifier
from common.evaluation import save_evaluation         # định dạng kết quả chung cho 4 mô hình

DEFAULT_SPLIT_DIR = str(Path(__file__).resolve().parents[3] / "data" / "processed" / "splits")

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="spam.csv", help="CSV gốc (chỉ dùng khi KHÔNG có --split-dir)")
    p.add_argument("--split-dir", default=DEFAULT_SPLIT_DIR,
                   help="thư mục chứa train.csv, validation.csv, test.csv do nhóm chia sẵn "
                        "(mặc định: data/processed/splits). Truyền '' để dùng --csv")
    p.add_argument("--tag", default="",
                   help="nếu đặt (vd seed_1): ghi kết quả vào results/Transformer/seeds/<tag>/ "
                        "và KHÔNG ghi đè mô hình/kết quả chính")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--patience", type=int, default=6, help="early stopping theo val F1")
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--min-freq", type=int, default=2)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--d-ff", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--keep-duplicates", action="store_true", help="không loại tin nhắn trùng lặp")
    p.add_argument("--no-class-weight", action="store_true", help="tắt trọng số lớp Spam")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_data(path, keep_duplicates):
    df = pd.read_csv(path, encoding="latin-1", usecols=[0, 1])   # spam.csv có 3 cột rỗng phía sau
    df.columns = ["label", "text"]
    df = df.dropna()
    df["text"] = df["text"].astype(str).str.strip()
    df["y"] = (df["label"].str.lower().str.strip() == "spam").astype(int)
    n0 = len(df)
    if not keep_duplicates:
        # Tin trùng nằm ở cả train và test sẽ làm kết quả đẹp giả tạo (data leakage)
        df = df.drop_duplicates(subset="text").reset_index(drop=True)
    print(f"Số mẫu: {n0} -> {len(df)} (bỏ {n0 - len(df)} tin trùng) | "
          f"Ham={int((df.y == 0).sum())}, Spam={int((df.y == 1).sum())}")
    return df


def read_split(path):
    """Đọc dữ liệu đã chia sẵn của nhóm."""
    df = pd.read_csv(path, encoding="utf-8")

    text_col = "message" if "message" in df.columns else "text"

    if "label" not in df.columns or text_col not in df.columns:
        raise ValueError(f"File {path} thiếu cột label hoặc message/text")

    out = pd.DataFrame({
        "label": df["label"],
        "text": df[text_col]
    })

    out = out.dropna().reset_index(drop=True)
    out["text"] = out["text"].astype(str).str.strip()

    if pd.api.types.is_numeric_dtype(out["label"]):
        out["y"] = out["label"].astype(int)
    else:
        label_map = {"ham": 0, "spam": 1}
        out["y"] = out["label"].astype(str).str.lower().str.strip().map(label_map)

    if out["y"].isna().any():
        raise ValueError(f"File {path} có nhãn không hợp lệ")

    out["y"] = out["y"].astype(int)

    if not set(out["y"].unique()).issubset({0, 1}):
        raise ValueError(f"File {path} phải chỉ có nhãn 0 và 1")

    return out


def make_loader(ids, ys, batch_size, shuffle, seed=0):
    ds = TensorDataset(torch.tensor(ids, dtype=torch.long), torch.tensor(ys, dtype=torch.float))
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g if shuffle else None)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, probs, labels = 0.0, [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * len(y)
        probs.append(torch.sigmoid(logits).cpu().numpy()); labels.append(y.cpu().numpy())
    probs, labels = np.concatenate(probs), np.concatenate(labels).astype(int)
    return total_loss / len(labels), probs, labels


def compute_metrics(labels, probs, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary",
                                                  pos_label=1, zero_division=0)
    return {"accuracy": accuracy_score(labels, preds), "precision": p, "recall": r, "f1": f1}


@torch.no_grad()
def measure_latency(model, vocab, texts, max_len, device, n=200):
    """Thời gian dự đoán trung bình (ms) cho 1 tin nhắn (batch = 1)."""
    model.eval()
    texts = texts[:n]
    t0 = time.perf_counter()
    for t in texts:
        x = torch.tensor([vocab.encode(tokenize(t), max_len)], dtype=torch.long, device=device)
        torch.sigmoid(model(x)).item()
    return (time.perf_counter() - t0) / max(len(texts), 1) * 1000.0


def plot_curves(hist, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["epoch"], hist["train_loss"], "o-", label="Train")
    ax[0].plot(hist["epoch"], hist["val_loss"], "s-", label="Validation")
    ax[0].set(title="Loss theo epoch", xlabel="Epoch", ylabel="Loss"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(hist["epoch"], hist["train_acc"], "o-", label="Train")
    ax[1].plot(hist["epoch"], hist["val_acc"], "s-", label="Validation")
    ax[1].set(title="Accuracy theo epoch", xlabel="Epoch", ylabel="Accuracy"); ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def plot_confusion(cm, path):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues")
    names = ["Ham", "Spam"]
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=names, yticklabels=names,
           xlabel="Nhãn dự đoán", ylabel="Nhãn thực tế", title="Ma trận nhầm lẫn - Transformer")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def main():
    args = get_args()

    PROJECT_ROOT = Path(__file__).resolve().parents[3]

    MODEL_DIR = PROJECT_ROOT / "models" / "Transformer"
    RESULT_DIR = PROJECT_ROOT / "results" / "Transformer"

    if args.tag:                                   # chạy phụ (nhiều seed): tách riêng thư mục
        MODEL_DIR = MODEL_DIR / "seeds"
        RESULT_DIR = RESULT_DIR / "seeds" / args.tag

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    args.out_dir = str(RESULT_DIR)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Thiết bị:", device)

    # ---- 1. Dữ liệu ----
    if args.split_dir:
        # Dùng đúng bộ chia của nhóm để so sánh công bằng giữa các mô hình
        train_df = read_split(os.path.join(args.split_dir, "train.csv"))
        val_df = read_split(os.path.join(args.split_dir, "validation.csv"))
        test_df = read_split(os.path.join(args.split_dir, "test.csv"))
    else:
        df = load_data(args.csv, args.keep_duplicates)
        train_df, tmp_df = train_test_split(df, test_size=0.30, stratify=df.y, random_state=args.seed)
        val_df, test_df = train_test_split(tmp_df, test_size=0.50, stratify=tmp_df.y, random_state=args.seed)
        for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
            d[["label", "text"]].to_csv(os.path.join(args.out_dir, f"{name}.csv"), index=False)
    for name, d in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        print(f"{name}: {len(d)} mẫu (Spam={int(d.y.sum())})")

    # ---- 2. Token hóa + từ điển (chỉ học trên train) ----
    tok = {n: d["text"].map(tokenize).tolist() for n, d in
           [("train", train_df), ("val", val_df), ("test", test_df)]}
    vocab = Vocab.build(tok["train"], min_freq=args.min_freq)
    print("Kích thước từ điển:", len(vocab))
    enc = {n: [vocab.encode(t, args.max_len) for t in tok[n]] for n in tok}
    train_loader = make_loader(enc["train"], train_df.y.values, args.batch_size, True, args.seed)
    val_loader = make_loader(enc["val"], val_df.y.values, args.batch_size, False)
    test_loader = make_loader(enc["test"], test_df.y.values, args.batch_size, False)

    # ---- 3. Mô hình, loss, optimizer, scheduler ----
    cfg = dict(d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers,
               d_ff=args.d_ff, dropout=args.dropout, max_len=args.max_len)
    model = TransformerSpamClassifier(vocab_size=len(vocab), **cfg).to(device)
    print(f"Số tham số: {sum(p.numel() for p in model.parameters()):,}")

    # Dữ liệu mất cân bằng: tăng trọng số lớp Spam (căn bậc hai của tỉ lệ Ham/Spam cho ôn hòa)
    n_pos, n_neg = int(train_df.y.sum()), int((train_df.y == 0).sum())
    pos_weight = None if args.no_class_weight else torch.tensor(math.sqrt(n_neg / n_pos), device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    eval_criterion = nn.BCEWithLogitsLoss()          # val/test loss không áp trọng số để dễ so sánh

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup = max(1, len(train_loader))               # warmup 1 epoch rồi giảm theo cosine
    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * prog))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ---- 4. Vòng huấn luyện ----
    history = []
    best_f1 = -1.0
    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    bad = 0
    ckpt_name = f"{args.tag}.pth" if args.tag else "best_transformer_model.pth"
    ckpt_path = str(MODEL_DIR / ckpt_name)
    train_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run_loss, correct, n = time.time(), 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); scheduler.step()
            run_loss += loss.item() * len(y)
            correct += ((logits > 0).float() == y).sum().item(); n += len(y)
        train_loss, train_acc = run_loss / n, correct / n

        val_loss, val_probs, val_labels = evaluate(model, val_loader, eval_criterion, device)
        vm = compute_metrics(val_labels, val_probs)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": vm["accuracy"], "val_precision": vm["precision"],
                        "val_recall": vm["recall"], "val_f1": vm["f1"]})
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"val loss {val_loss:.4f} acc {vm['accuracy']:.4f} P {vm['precision']:.4f} "
              f"R {vm['recall']:.4f} F1 {vm['f1']:.4f} | {time.time() - t0:.1f}s")

        # Chọn checkpoint tốt nhất theo val F1 (hòa thì chọn val loss thấp hơn)
        if vm["f1"] > best_f1 or (vm["f1"] == best_f1 and val_loss < best_val_loss):
            best_f1, best_val_loss, bad = vm["f1"], val_loss, 0
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"model_state_dict": best_state, "config": cfg, "vocab": vocab.token2id,
                        "threshold": 0.5, "best_epoch": epoch, "val_f1": best_f1}, ckpt_path)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Early stopping tại epoch {epoch} (best val F1 = {best_f1:.4f})")
                break

    train_time = time.time() - train_start
    hist_df = pd.DataFrame(history)
    hist_df.to_csv(os.path.join(args.out_dir, "history.csv"), index=False)
    plot_curves(hist_df, os.path.join(args.out_dir, "training_curves.png"))

    # ---- 5. Đánh giá cuối cùng trên TEST bằng checkpoint tốt nhất ----
    model.load_state_dict(best_state)
    test_loss, probs, labels = evaluate(model, test_loader, eval_criterion, device)
    preds = (probs >= 0.5).astype(int)
    m = compute_metrics(labels, probs)
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    result = {**{k: float(v) for k, v in m.items()}, "roc_auc": float(roc_auc_score(labels, probs)),
              "test_loss": float(test_loss), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
              "best_epoch": int(best_epoch),
              "n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df),
              "vocab_size": len(vocab), "config": cfg, "seed": args.seed,
              "pos_weight_mode": "none" if args.no_class_weight else "sqrt",
              "train_time_s": round(train_time, 2),
              "n_params": int(sum(p.numel() for p in model.parameters())),
              "model_size_kb": round(os.path.getsize(ckpt_path) / 1024.0, 1)}
    result["pr_auc"] = float(average_precision_score(labels, probs))
    result["infer_ms_per_msg"] = round(measure_latency(model, vocab, test_df["text"].tolist(),
                                                       args.max_len, device), 3)
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    report = classification_report(labels, preds, target_names=["Ham", "Spam"], digits=4)
    with open(os.path.join(args.out_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    plot_confusion(cm, os.path.join(args.out_dir, "confusion_matrix.png"))

    # Định dạng kết quả chung (dùng cho so sánh/kiểm định thống kê giữa 4 mô hình).
    # Thứ tự test_df = thứ tự test.csv nên có thể ghép dự đoán với từng tin nhắn.
    if args.split_dir:
        save_evaluation(RESULT_DIR, "transformer", "Transformer", labels, probs,
                        extra={"train_time_s": result["train_time_s"], "n_params": result["n_params"],
                               "infer_ms_per_msg": result["infer_ms_per_msg"],
                               "model_size_kb": result["model_size_kb"], "seed": args.seed})

    print("\n===== KẾT QUẢ TRÊN TẬP TEST (Spam = lớp dương) =====")
    print(f"Accuracy : {m['accuracy']:.4f}\nPrecision: {m['precision']:.4f}\n"
          f"Recall   : {m['recall']:.4f}\nF1-Score : {m['f1']:.4f}\nROC-AUC  : {result['roc_auc']:.4f}")
    print(f"TP={tp} FP={fp} FN={fn} TN={tn}\n\n{report}")
    print(f"Đã lưu trọng số: {ckpt_path}")


if __name__ == "__main__":
    main()
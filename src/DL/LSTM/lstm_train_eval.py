"""
Huấn luyện và đánh giá BiLSTM phát hiện tin nhắn rác.

So với bản đầu:
  * dùng tiền xử lý CHUNG của cả 4 mô hình (--preprocess shared), có thể chọn "legacy"
    để tái hiện đúng bản cũ;
  * trọng số lớp Spam thống nhất với Transformer (--pos-weight-mode sqrt; "full" = bản cũ);
  * có early stopping, lưu lịch sử huấn luyện + đường cong loss/accuracy;
  * lưu dự đoán test + ROC-AUC/PR-AUC/MCC/thời gian (định dạng chung 4 mô hình);
  * hỗ trợ chạy nhiều seed: --seed 1 --tag seed_1 (không ghi đè mô hình chính).

Đầu ra mặc định:
  models/BiLSTM/best_bilstm_model.pt
  results/BiLSTM/bilstm_test_metrics.csv, bilstm_classification_report.txt,
                 bilstm_confusion_matrix.png, test_predictions.csv,
                 history.csv, training_curves.png
"""
import argparse
import copy
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from lstm_dataset import get_dataloaders
from lstm_model import SpamLSTM
from common.evaluation import save_evaluation
from common.metrics import binary_metrics


# ============================================================
# 1. CAU HINH DU AN VA SIÊU THAM SO MAC DINH
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]

BATCH_SIZE = 64
MAX_LEN = 60
EMBEDDING_DIM = 128
HIDDEN_DIM = 128
N_LAYERS = 2
BIDIRECTIONAL = True
DROPOUT = 0.3
LEARNING_RATE = 1e-3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5, help="early stopping theo val F1")
    p.add_argument("--preprocess", choices=["shared", "legacy"], default="shared")
    p.add_argument("--pos-weight-mode", choices=["sqrt", "full", "none"], default="sqrt")
    p.add_argument("--tag", default="",
                   help="vd seed_1: ghi vào results/BiLSTM/seeds/<tag>/, không ghi đè mô hình chính")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 2. HUAN LUYEN MOT EPOCH
# ============================================================

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct = 0.0, 0

    for inputs, labels, lengths in loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(inputs, lengths)
        loss = criterion(logits, labels)
        loss.backward()

        # Han che gradient qua lon
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        correct += ((logits > 0).float() == labels).sum().item()

    n = len(loader.dataset)
    return total_loss / n, correct / n


# ============================================================
# 3. DANH GIA (loss KHONG ap trong so lop de de so sanh)
# ============================================================

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, probs, labels_all = 0.0, [], []

    for inputs, labels, lengths in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        logits = model(inputs, lengths)
        total_loss += criterion(logits, labels).item() * inputs.size(0)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels_all.append(labels.cpu().numpy())

    probs = np.concatenate(probs)
    labels_all = np.concatenate(labels_all).astype(int)
    metrics = binary_metrics(labels_all, (probs >= 0.5).astype(int), probs)
    return total_loss / len(labels_all), probs, labels_all, metrics


@torch.no_grad()
def measure_latency(model, dataset, device, n=200):
    """Thoi gian du doan trung binh (ms) cho 1 tin nhan (batch = 1)."""
    model.eval()
    n = min(n, len(dataset))
    t0 = time.perf_counter()
    for i in range(n):
        x, _, length = dataset[i]
        torch.sigmoid(model(x.unsqueeze(0).to(device), length.unsqueeze(0))).item()
    return (time.perf_counter() - t0) / max(n, 1) * 1000.0


def plot_curves(hist, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["epoch"], hist["train_loss"], "o-", label="Train")
    ax[0].plot(hist["epoch"], hist["val_loss"], "s-", label="Validation")
    ax[0].set(title="Loss theo epoch", xlabel="Epoch", ylabel="Loss")
    ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(hist["epoch"], hist["train_acc"], "o-", label="Train")
    ax[1].plot(hist["epoch"], hist["val_acc"], "s-", label="Validation")
    ax[1].set(title="Accuracy theo epoch", xlabel="Epoch", ylabel="Accuracy")
    ax[1].legend(); ax[1].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


# ============================================================
# 4. CHUONG TRINH CHINH
# ============================================================

def main():
    args = get_args()
    set_seed(args.seed)

    model_dir = PROJECT_ROOT / "models" / "BiLSTM"
    result_dir = PROJECT_ROOT / "results" / "BiLSTM"
    if args.tag:                                   # chay phu (nhieu seed)
        model_dir = model_dir / "seeds"
        result_dir = result_dir / "seeds" / args.tag
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / (f"{args.tag}.pt" if args.tag else "best_bilstm_model.pt")

    print("Thiet bi:", DEVICE)

    train_loader, val_loader, test_loader, vocab_size, pos_weight, vocab = get_dataloaders(
        batch_size=BATCH_SIZE, max_len=MAX_LEN, preprocess=args.preprocess,
        pos_weight_mode=args.pos_weight_mode, seed=args.seed)

    model = SpamLSTM(
        vocab_size=vocab_size, embedding_dim=EMBEDDING_DIM, hidden_dim=HIDDEN_DIM,
        n_layers=N_LAYERS, bidirectional=BIDIRECTIONAL, dropout=DROPOUT).to(DEVICE)
    n_params = int(sum(p.numel() for p in model.parameters()))
    print(f"So tham so: {n_params:,}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(DEVICE))   # de huan luyen
    eval_criterion = nn.BCEWithLogitsLoss()                              # de danh gia
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_f1, best_val_loss, best_state, best_epoch, bad = -1.0, float("inf"), None, 0, 0
    history = []

    print("\n========== BAT DAU HUAN LUYEN BiLSTM ==========")
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE)
        val_loss, _, _, vm = evaluate(model, val_loader, eval_criterion, DEVICE)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": vm["Accuracy"],
                        "val_precision": vm["Precision_Spam"], "val_recall": vm["Recall_Spam"],
                        "val_f1": vm["F1_Spam"]})
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {vm['Accuracy']:.4f} | "
              f"Val P: {vm['Precision_Spam']:.4f} | Val R: {vm['Recall_Spam']:.4f} | "
              f"Val F1: {vm['F1_Spam']:.4f}")

        # Chon checkpoint theo val F1 (hoa thi chon val loss thap hon)
        if vm["F1_Spam"] > best_val_f1 or (vm["F1_Spam"] == best_val_f1 and val_loss < best_val_loss):
            best_val_f1, best_val_loss, bad = vm["F1_Spam"], val_loss, 0
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Early stopping tai epoch {epoch} (best val F1 = {best_val_f1:.4f})")
                break
    train_time = time.time() - t_start

    if best_state is None:
        raise RuntimeError("Khong tim duoc mo hinh tot nhat!")
    model.load_state_dict(best_state)
    print("\nBest Validation F1:", round(best_val_f1, 4), "| epoch", best_epoch)

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(result_dir / "history.csv", index=False)
    plot_curves(hist_df, result_dir / "training_curves.png")

    # ---- Luu mo hinh + vocabulary (kem cach tien xu ly de du doan dung) ----
    torch.save({
        "model_state_dict": model.state_dict(),
        "vocab": vocab,
        "config": {
            "vocab_size": vocab_size, "embedding_dim": EMBEDDING_DIM, "hidden_dim": HIDDEN_DIM,
            "n_layers": N_LAYERS, "bidirectional": BIDIRECTIONAL, "dropout": DROPOUT,
            "max_len": MAX_LEN, "pad_idx": 0, "unk_idx": 1,
            "preprocess": args.preprocess, "pos_weight_mode": args.pos_weight_mode,
        },
    }, model_path)

    # ---- Danh gia tren TEST (1 lan duy nhat) ----
    test_loss, probs, labels, _ = evaluate(model, test_loader, eval_criterion, DEVICE)
    metrics = save_evaluation(
        result_dir, "bilstm", "BiLSTM", labels, probs,
        extra={"Best_Validation_F1": float(best_val_f1), "Test_Loss": float(test_loss),
               "best_epoch": int(best_epoch), "seed": args.seed,
               "preprocess": args.preprocess, "pos_weight_mode": args.pos_weight_mode,
               "train_time_s": round(train_time, 2), "n_params": n_params,
               "infer_ms_per_msg": round(measure_latency(model, test_loader.dataset, DEVICE), 3),
               "model_size_kb": round(model_path.stat().st_size / 1024.0, 1)})

    print("\n========== KET QUA TEST BiLSTM ==========")
    for k in ("Accuracy", "Precision_Spam", "Recall_Spam", "F1_Spam", "ROC_AUC", "PR_AUC"):
        print(f"{k:15s}: {metrics[k]:.4f}")
    print(f"TP={metrics['TP']} FP={metrics['FP']} FN={metrics['FN']} TN={metrics['TN']}")
    print("Mo hinh:", model_path)
    print("Thu muc ket qua:", result_dir)


if __name__ == "__main__":
    main()

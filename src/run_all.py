"""
Chạy toàn bộ thí nghiệm bằng MỘT lệnh (chạy từ thư mục gốc dự án hoặc bất kỳ đâu):

    python src/run_all.py                      # huấn luyện lại NB + SVM, phân tích, cập nhật trang so sánh
    python src/run_all.py --train-dl           # huấn luyện lại thêm BiLSTM + Transformer (cần PyTorch)
    python src/run_all.py --train-dl --dl-seeds 5   # chạy thêm 5 seed phụ cho 2 mô hình DL
    python src/run_all.py --skip-cv            # bỏ bước cross-validation (nhanh hơn)

Các bước: (0) kiểm tra dữ liệu -> (1) NB, SVM -> (2) [tuỳ chọn] BiLSTM, Transformer ->
(3) cross-validation, khoảng tin cậy + McNemar, phân tích lỗi -> (4) tổng hợp summary.json
và frontend/js/summary_data.js.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def run(script, *args, step=""):
    cmd = [sys.executable, str(script), *map(str, args)]
    print(f"\n>>> {step or script.name}: {' '.join(cmd[1:])}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"<<< xong sau {time.time() - t0:.1f}s", flush=True)


def has_torch():
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dl", action="store_true", help="huấn luyện lại BiLSTM và Transformer")
    ap.add_argument("--dl-seeds", type=int, default=0, help="số seed phụ cho mô hình DL (cần --train-dl)")
    ap.add_argument("--skip-cv", action="store_true")
    ap.add_argument("--skip-ml", action="store_true", help="không huấn luyện lại NB/SVM")
    args = ap.parse_args()

    # 0. Dữ liệu đã chia sẵn?
    if not (ROOT / "data" / "processed" / "splits" / "test.csv").is_file():
        run(SRC / "preprocessing.py", step="Tiền xử lý dữ liệu")
        run(SRC / "split_data.py", step="Chia train/val/test")

    # 1. Học máy truyền thống
    if not args.skip_ml:
        run(SRC / "ML" / "Naive_Bayes" / "naive_bayes.py", step="Naive Bayes")
        run(SRC / "ML" / "SVM" / "SVM.py", step="SVM")

    # 2. Học sâu (tuỳ chọn)
    if args.train_dl:
        if not has_torch():
            sys.exit("Chưa cài PyTorch: pip install torch  (rồi chạy lại với --train-dl)")
        lstm = SRC / "DL" / "LSTM" / "lstm_train_eval.py"
        trf = SRC / "DL" / "transformer" / "train_transformer.py"
        run(lstm, step="BiLSTM (mô hình chính, seed 42)")
        run(trf, step="Transformer (mô hình chính, seed 42)")
        for s in range(1, args.dl_seeds + 1):
            run(lstm, "--seed", s, "--tag", f"seed_{s}", step=f"BiLSTM seed {s}")
            run(trf, "--seed", s, "--tag", f"seed_{s}", step=f"Transformer seed {s}")
    elif not has_torch():
        print("\n[Ghi chú] Bỏ qua huấn luyện DL: dùng kết quả BiLSTM/Transformer đã có trong results/.")

    # 3. Phân tích
    if not args.skip_cv:
        run(SRC / "analysis" / "cv_robustness.py", step="Cross-validation lặp (NB, SVM)")
    run(SRC / "analysis" / "significance.py", step="Khoảng tin cậy + McNemar")
    run(SRC / "analysis" / "error_analysis.py", step="Phân tích lỗi")

    # 4. Tổng hợp
    run(SRC / "analysis" / "build_summary.py", step="Tổng hợp summary.json")
    print("\nHoàn tất. Mở frontend/compare.html để xem bảng so sánh mới.")


if __name__ == "__main__":
    main()

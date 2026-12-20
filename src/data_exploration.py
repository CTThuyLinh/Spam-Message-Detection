# Chạy được từ bất kỳ thư mục nào: các đường dẫn bên dưới tính từ thư mục gốc dự án
import os
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])

import pandas as pd

# Đọc dữ liệu
df = pd.read_csv(
    "data/spam.csv",
    encoding="cp1252",
    usecols=[0, 1]
)

# Đổi tên cột
df.columns = ["label", "message"]

# 1. Thống kê số lượng nhãn
print("===== SO LUONG NHAN =====")
print(df["label"].value_counts())

# 2. Tính tỷ lệ phần trăm
print("\n===== TY LE NHAN =====")
print(df["label"].value_counts(normalize=True) * 100)

# 3. Kiểm tra dữ liệu trống
print("\n===== DU LIEU TRONG =====")
print(df.isnull().sum())

# 4. Kiểm tra dòng trùng lặp hoàn toàn
print("\n===== DU LIEU TRUNG LAP =====")
print("So dong trung:", df.duplicated().sum())

# 5. Kiểm tra nội dung giống nhau nhưng khác nhãn
label_count = df.groupby("message")["label"].nunique()

conflict = label_count[label_count > 1]

print("\n===== TIN NHAN KHAC NHAN =====")
print("So tin nhan co nhieu nhan:", len(conflict))

# 6. Hiển thị một số dòng trùng lặp
print("\n===== VI DU DU LIEU TRUNG =====")
print(df[df.duplicated(keep=False)].head(10))



# 7. Kiểm tra tin "gần trùng" (khác nhau chỉ ở hoa/thường, dấu câu) -> nguy cơ rò rỉ train/test
import re
import sys
sys.path.insert(0, "src")
from common.preprocess import normalize_key

clean_df = pd.read_csv("data/processed/cleaned_data.csv")   # đã loại trùng hoàn toàn
clean_df["key"] = clean_df["message"].map(normalize_key)
dup_groups = clean_df.groupby("key").size()
print("\n===== TIN GAN TRUNG (sau khi bo hoa/thuong, dau cau) =====")
print("So nhom co >= 2 tin:", int((dup_groups >= 2).sum()))
print("Tong so tin nam trong cac nhom gan trung:", int(dup_groups[dup_groups >= 2].sum()))

splits = Path("data/processed/splits")
if (splits / "train.csv").exists():
    tr = pd.read_csv(splits / "train.csv")
    seen = set(tr["message"].map(normalize_key))
    for name in ("validation", "test"):
        part = pd.read_csv(splits / f"{name}.csv")
        mask = part["message"].map(normalize_key).isin(seen)
        spam_dup = int((mask & (part["label"] == "spam")).sum())
        print(f"{name}: {int(mask.sum())}/{len(part)} tin co ban gan trung trong train (Spam: {spam_dup})")
    print("=> Day la ly do bao cao them chi so tren 'test sach' (loai cac tin nay).")

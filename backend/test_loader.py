"""Kiểm tra nhanh: nạp mô hình và dự đoán vài tin nhắn mẫu bằng cả 4 mô hình."""
from model_loader import MODEL_KEYS, ModelLoader

loader = ModelLoader()

messages = [
    "Congratulations! You have won a free prize! Call 09061701461 now to claim.",
    "Hey, are we still meeting for lunch tomorrow?",
    "URGENT! Your mobile number has been awarded £2000. Text CLAIM to 80488",
    "Ok I will call you after the class",
]

for message in messages:
    print(f"\n>>> {message}")
    for key in MODEL_KEYS:
        try:
            r = loader.predict(message, key, explain=False)
            print(f"  {key:12s} -> {r['prediction']:4s}  P(spam) = {r['probability']['spam']:.4f}  ({r['latency_ms']} ms)")
        except Exception as exc:                          # noqa: BLE001
            print(f"  {key:12s} -> KHÔNG CHẠY ĐƯỢC: {exc}")

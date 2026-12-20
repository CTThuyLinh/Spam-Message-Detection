
import sys
from pathlib import Path

import torch

from lstm_model import SpamLSTM


# ============================================================
# 1. XAC DINH DUONG DAN
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

MODEL_PATH = PROJECT_ROOT / "models" / "BiLSTM" / "best_bilstm_model.pt"


# ============================================================
# 2. LAM SACH VAN BAN
# Phai giong luc huan luyen: checkpoint moi ghi config["preprocess"]="shared";
# checkpoint cu (khong co khoa nay) dung cach lam sach cu ("legacy").
# ============================================================

sys.path.insert(0, str(PROJECT_ROOT / "src"))
from common.preprocess import tokenize, legacy_tokenize  # noqa: E402


def clean_text(text: str, preprocess: str = "shared") -> list[str]:
    return legacy_tokenize(text) if preprocess == "legacy" else tokenize(text)


# ============================================================
# 3. LOP DU DOAN
# ============================================================

class BiLSTMPredictor:

    def __init__(self, model_path=MODEL_PATH):

        self.device = torch.device("cpu")

        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"Khong tim thay mo hinh: {model_path}"
            )

        checkpoint = torch.load(
            model_path,
            map_location=self.device,
            weights_only=True
        )

        self.vocab = checkpoint["vocab"]
        config = checkpoint["config"]

        self.max_len = config["max_len"]
        self.preprocess = config.get("preprocess", "legacy")

        self.model = SpamLSTM(
            vocab_size=config["vocab_size"],
            embedding_dim=config["embedding_dim"],
            hidden_dim=config["hidden_dim"],
            n_layers=config["n_layers"],
            bidirectional=config["bidirectional"],
            dropout=config["dropout"],
            pad_idx=config["pad_idx"]
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.to(self.device)
        self.model.eval()

    # --------------------------------------------------------
    # Chuyen tin nhan thanh tensor
    # --------------------------------------------------------

    def encode(self, message):

        tokens = clean_text(message, self.preprocess)

        indices = [
            self.vocab.get(token, 1)
            for token in tokens[:self.max_len]
        ]

        length = len(indices)

        if length == 0:
            indices = [0]
            length = 1

        if len(indices) < self.max_len:
            indices += [0] * (self.max_len - len(indices))

        input_tensor = torch.tensor(
            [indices],
            dtype=torch.long
        )

        length_tensor = torch.tensor(
            [length],
            dtype=torch.long
        )

        return input_tensor, length_tensor

    # --------------------------------------------------------
    # Du doan tin nhan
    # --------------------------------------------------------

    def predict(self, message):

        input_tensor, length_tensor = self.encode(message)

        with torch.no_grad():

            logits = self.model(
                input_tensor.to(self.device),
                length_tensor
            )

            probability = torch.sigmoid(logits).item()

        label = "spam" if probability >= 0.5 else "ham"

        return label, probability


# ============================================================
# 4. KIEM TRA DU DOAN
# ============================================================

if __name__ == "__main__":

    predictor = BiLSTMPredictor()

    messages = [
        "WINNER!! You have won a 1000 prize. Call now",
        "Hey, are we still meeting for lunch tomorrow?",
        "Free entry in a weekly competition. Claim your prize",
        "Ok I will call you after the class"
    ]

    for msg in messages:

        label, probability = predictor.predict(msg)

        print(
            f"({label}, {probability:.6f}) | {msg}"
        )

"""
Tiền xử lý văn bản DÙNG CHUNG cho cả 4 mô hình (Naive Bayes, SVM, BiLSTM, Transformer).

Nguồn gốc: hàm `clean_text` / `tokenize` của nhóm Transformer (src/DL/transformer/
text_preprocess.py) được chuyển về đây để mọi mô hình cùng dùng một cách làm sạch.
Nhờ vậy sự khác biệt về kết quả đến từ THUẬT TOÁN, không phải từ tiền xử lý.

LƯU Ý: không sửa nội dung các biểu thức chính quy bên dưới nếu không huấn luyện lại
Transformer, vì checkpoint hiện có được huấn luyện với đúng cách tách token này.
"""
import re

_URL_RE = re.compile(
    r"(https?://\S+|www\.\S+|\b[\w\-]+\.(?:com|net|org|info|biz|co\.uk|uk)\b\S*)"
)
_PHONE_RE = re.compile(r"(?<!\w)\+?\d[\d\-]{7,}\d(?!\w)")       # chuỗi >= 9 chữ số
_MONEY_RE = re.compile(r"[£$€]\s?\d[\d,\.]*[kKmM]?|[£$€]")      # £100, $1,000, $$$
_REPEAT_RE = re.compile(r"([a-z!?.*])\1{2,}")                   # sooooo -> soo, !!!! -> !!
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[!?%&*@#]")


def clean_text(text: str) -> str:
    """Làm sạch 1 tin nhắn: thay URL/SĐT/tiền bằng token đại diện, gộp ký tự lặp."""
    text = str(text).strip()

    # Tín hiệu "viết hoa quá mức" phải đo TRƯỚC khi lowercase
    letters = [c for c in text if c.isalpha()]
    caps_ratio = (sum(c.isupper() for c in letters) / len(letters)) if letters else 0.0

    text = text.lower()
    text = _URL_RE.sub(" urltoken ", text)
    text = _PHONE_RE.sub(" phonetoken ", text)
    text = _MONEY_RE.sub(" moneytoken ", text)
    text = _REPEAT_RE.sub(r"\1\1", text)
    text = re.sub(r"\s+", " ", text).strip()

    if len(letters) >= 10 and caps_ratio > 0.3:
        text += " capstoken"
    return text


def tokenize(text: str):
    """Tách token (đã clean). Giữ lại các dấu ! ? % & * vì mang tín hiệu spam."""
    return _TOKEN_RE.findall(clean_text(text))


def legacy_tokenize(text: str):
    """Cách làm sạch CŨ của BiLSTM (chỉ giữ a-z, 0-9).

    Chỉ dùng để đọc đúng checkpoint BiLSTM đã huấn luyện trước đây
    (checkpoint không có khóa config["preprocess"]).
    """
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.split()


def normalize_key(text: str) -> str:
    """Khóa chuẩn hóa để phát hiện tin 'gần trùng' (khác nhau chỉ ở hoa/thường, dấu câu)."""
    return re.sub(r"[^a-z0-9]", "", str(text).lower())

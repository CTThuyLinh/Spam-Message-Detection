"""
API Flask cho hệ thống phát hiện tin nhắn rác.

  GET  /                  kiểm tra server
  GET  /api/models        trạng thái 4 mô hình (đã nạp được hay chưa, lỗi gì)
  POST /api/predict       {"message": "...", "model": "naive_bayes|svm|bilstm|transformer"}
  POST /api/predict_all   {"message": "..."} -> kết quả của cả 4 mô hình
  GET  /api/summary       bảng so sánh kết quả (results/summary.json)
Chạy:  python backend/app.py     (đặt FLASK_DEBUG=1 nếu muốn bật debug)
"""
import json
import os
from pathlib import Path

from flask import Flask, jsonify, request

from model_loader import MODEL_KEYS, ModelLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAX_MESSAGE_CHARS = 2000

app = Flask(__name__)

# Cho phép Frontend gọi API (dùng flask-cors nếu có, không thì tự thêm header)
try:
    from flask_cors import CORS
    CORS(app)
except ImportError:                                       # pragma: no cover
    @app.after_request
    def _add_cors(resp):
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        return resp

# Nạp các mô hình một lần khi khởi động
model_loader = ModelLoader()


def _error(message, status):
    return jsonify({"success": False, "message": message}), status


def _read_message():
    data = request.get_json(silent=True)
    if not data:
        return None, None, _error("Dữ liệu gửi lên không hợp lệ!", 400)
    message = str(data.get("message", "")).strip()
    if not message:
        return None, None, _error("Vui lòng nhập tin nhắn!", 400)
    if len(message) > MAX_MESSAGE_CHARS:
        return None, None, _error(f"Tin nhắn quá dài (tối đa {MAX_MESSAGE_CHARS} ký tự)!", 400)
    return message, data, None


@app.route("/", methods=["GET"])
def home():
    return jsonify({"success": True, "message": "Spam Detection API is running!"})


@app.route("/api/models", methods=["GET"])
def models():
    return jsonify({"success": True, "models": model_loader.available_models()})


@app.route("/api/predict", methods=["POST"])
def predict():
    message, data, err = _read_message()
    if err:
        return err
    model_name = str(data.get("model", "")).strip().lower()
    if model_name not in MODEL_KEYS:
        return _error("Mô hình không hợp lệ!", 400)
    try:
        result = model_loader.predict(message, model_name)
    except RuntimeError as exc:                           # mô hình chưa nạp được
        return _error(str(exc), 503)
    except Exception as exc:                              # noqa: BLE001
        app.logger.exception("Lỗi khi dự đoán: %s", exc)
        return _error("Đã xảy ra lỗi trong quá trình dự đoán!", 500)
    return jsonify({"success": True, "model": model_name, "message": message, **result})


@app.route("/api/predict_all", methods=["POST"])
def predict_all():
    message, _, err = _read_message()
    if err:
        return err
    return jsonify({"success": True, "message": message,
                    "results": model_loader.predict_all(message)})


@app.route("/api/summary", methods=["GET"])
def summary():
    path = PROJECT_ROOT / "results" / "summary.json"
    if not path.is_file():
        return _error("Chưa có summary.json. Hãy chạy: python src/run_all.py", 404)
    return jsonify({"success": True, "summary": json.loads(path.read_text(encoding="utf-8"))})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=os.environ.get("FLASK_DEBUG") == "1")

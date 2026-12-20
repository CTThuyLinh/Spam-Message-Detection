# SMS Spam Detection – Phát hiện tin nhắn rác bằng Machine Learning và Deep Learning

## 1. Giới thiệu

**SMS Spam Detection** là dự án xây dựng hệ thống phát hiện tin nhắn rác bằng các mô hình học máy (Machine Learning) và học sâu (Deep Learning).

Hệ thống cho phép người dùng nhập nội dung tin nhắn, lựa chọn mô hình phân loại và nhận kết quả dự đoán trực tiếp trên giao diện web.

Dự án triển khai và so sánh 4 mô hình:

- **Naive Bayes**
- **Support Vector Machine (SVM)**
- **Bidirectional Long Short-Term Memory (BiLSTM)**
- **Transformer**

Mục tiêu là khảo sát khả năng phân loại tin nhắn Spam và Ham của các mô hình trên cùng bộ dữ liệu, đồng thời xây dựng giao diện hỗ trợ dự đoán và so sánh kết quả.

## 2. Chức năng chính

- Nhập nội dung tin nhắn cần kiểm tra.
- Lựa chọn một trong bốn mô hình để phân loại.
- Hiển thị kết quả dự đoán:
  - **Spam:** Tin nhắn rác.
  - **Ham:** Tin nhắn bình thường.
- Hiển thị xác suất dự đoán của các mô hình.
- So sánh kết quả dự đoán của cả bốn mô hình trên cùng một tin nhắn.
- Giải thích một số yếu tố đóng góp vào dự đoán của Naive Bayes và SVM.
- Hiển thị trang so sánh mô hình với các chỉ số đánh giá, khoảng tin cậy, chi phí tính toán và thông tin về độ ổn định.

## 3. Công nghệ sử dụng

| Thành phần | Công nghệ |
|---|---|
| Ngôn ngữ lập trình | Python, HTML, CSS, JavaScript |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| Xử lý dữ liệu | Pandas, NumPy, SciPy |
| Backend | Flask |
| Giao tiếp API | REST API, Flask-CORS |
| Frontend | HTML, CSS, JavaScript |
| Công cụ phát triển | Visual Studio Code |

## 4. Cấu trúc thư mục

```text
Spam-Message-Detection/
│
├── backend/
│   ├── app.py
│   ├── model_loader.py
│   ├── requirements.txt
│   └── test_loader.py
│
├── data/
│   ├── spam.csv
│   └── processed/
│       ├── cleaned_data.csv
│       └── splits/
│           ├── train.csv
│           ├── validation.csv
│           └── test.csv
│
├── frontend/
│   ├── index.html
│   ├── compare.html
│   ├── css/
│   │   └── style.css
│   └── js/
│       ├── script.js
│       ├── compare.js
│       └── summary_data.js
│
├── models/
│   ├── NB/
│   │   └── naive_bayes_model.joblib
│   ├── SVM/
│   │   └── svm_spam_model.joblib
│   ├── BiLSTM/
│   │   └── best_bilstm_model.pt
│   └── Transformer/
│       └── best_transformer_model.pth
│
├── results/
│   ├── NB/
│   ├── SVM/
│   ├── BiLSTM/
│   ├── Transformer/
│   ├── cv_robustness.csv
│   ├── error_analysis.csv
│   ├── error_summary.json
│   ├── significance.json
│   └── summary.json
│
├── src/
│   ├── analysis/
│   │   ├── build_summary.py
│   │   ├── cv_robustness.py
│   │   ├── error_analysis.py
│   │   ├── model_results.py
│   │   └── significance.py
│   ├── common/
│   │   ├── data.py
│   │   ├── evaluation.py
│   │   ├── metrics.py
│   │   ├── ml_models.py
│   │   └── preprocess.py
│   ├── DL/
│   │   ├── LSTM/
│   │   │   ├── lstm_dataset.py
│   │   │   ├── lstm_model.py
│   │   │   ├── lstm_predict.py
│   │   │   └── lstm_train_eval.py
│   │   └── transformer/
│   │       ├── test_predict.py
│   │       ├── text_preprocess.py
│   │       ├── train_transformer.py
│   │       └── transformer_model.py
│   ├── ML/
│   │   ├── Naive_Bayes/
│   │   │   └── naive_bayes.py
│   │   └── SVM/
│   │       └── SVM.py
│   ├── data_exploration.py
│   ├── preprocessing.py
│   ├── split_data.py
│   └── run_all.py
│
├── .gitignore
└── README.md
```

*Lưu ý: Cây thư mục trên trình bày các tệp và thư mục chính. Một số thư mục kết quả có thêm các tệp báo cáo, biểu đồ và dữ liệu dự đoán chi tiết.*

## 5. Dữ liệu sử dụng

Dự án sử dụng bộ dữ liệu SMS Spam Collection gồm các tin nhắn SMS tiếng Anh, được chia thành hai lớp:

- **Ham:** Tin nhắn bình thường.
- **Spam:** Tin nhắn rác.

Sau quá trình làm sạch và loại bỏ dữ liệu trùng lặp, tập dữ liệu còn **5.169 tin nhắn**.

| Tập dữ liệu | Số lượng |
|---|---:|
| Train | 3.618 |
| Validation | 775 |
| Test | 776 |
| **Tổng cộng** | **5.169** |

Tập Test có 98 tin nhắn Spam. Dữ liệu được chia theo tỷ lệ 70/15/15, sử dụng stratified splitting và `random_state = 42`.

## 6. Hướng dẫn cài đặt và chạy dự án

### 6.1. Yêu cầu môi trường

Trước khi chạy dự án, cần chuẩn bị:

- Python đã được cài đặt trên máy tính.
- Visual Studio Code hoặc trình soạn thảo mã nguồn tương đương (không bắt buộc).
- Trình duyệt Google Chrome, Microsoft Edge hoặc trình duyệt tương đương.
- Kết nối Internet để cài đặt các thư viện cần thiết.

Có thể kiểm tra Python đã được cài đặt hay chưa bằng lệnh:

```bash
python --version
```

### 6.2. Tải mã nguồn

Người dùng có thể tải dự án theo một trong hai cách sau.

**Cách 1: Tải bằng GitHub ZIP**

1. Truy cập repository: https://github.com/CTThuyLinh/Spam-Message-Detection
2. Nhấn nút **Code**.
3. Chọn **Download ZIP**.
4. Giải nén tệp ZIP vừa tải về.

**Lưu ý về thư mục:** Sau khi giải nén, cần mở thư mục dự án bên trong. Đây là thư mục chứa trực tiếp các thư mục `backend`, `data`, `frontend`, `models`, `results`, `src` và tệp `README.md`.

Ví dụ, đường dẫn có thể có dạng:

```text
Spam-Message-Detection-main/
└── Spam-Message-Detection-main/
    ├── backend/
    ├── data/
    ├── frontend/
    ├── models/
    ├── results/
    ├── src/
    └── README.md
```

**Cách 2: Tải bằng Git**

Mở Terminal hoặc CMD tại vị trí muốn lưu dự án, sau đó chạy:

```bash
git clone https://github.com/CTThuyLinh/Spam-Message-Detection.git
```

Di chuyển vào thư mục chứa mã nguồn:

```bash
cd Spam-Message-Detection
cd Spam-Message-Detection-main
```

**Lưu ý:** Với cả hai cách tải, các bước tiếp theo đều phải được thực hiện tại thư mục chứa trực tiếp `backend`, `frontend`, `models`, `src` và `README.md`.

### 6.3. Cài đặt thư viện

Mở Terminal hoặc CMD tại thư mục gốc của dự án, sau đó chạy:

```bash
python -m pip install -r backend/requirements.txt
```

Chờ quá trình cài đặt hoàn tất. Nếu không xuất hiện lỗi, có thể chuyển sang bước tiếp theo.

### 6.4. Kiểm tra các mô hình

Đảm bảo các tệp mô hình đã có đầy đủ trong thư mục `models/`:

```text
models/
├── NB/
│   └── naive_bayes_model.joblib
├── SVM/
│   └── svm_spam_model.joblib
├── BiLSTM/
│   └── best_bilstm_model.pt
└── Transformer/
    └── best_transformer_model.pth
```

Các mô hình đã được huấn luyện và lưu sẵn. Người dùng không cần huấn luyện lại để sử dụng chức năng dự đoán.

### 6.5. Khởi chạy Backend

Tại thư mục gốc của dự án, chạy lệnh:

```bash
python backend/app.py
```

Nếu khởi chạy thành công, Terminal sẽ hiển thị thông tin tương tự:

```text
Đang tải các mô hình...
  [OK] Naive Bayes
  [OK] SVM
  [OK] BiLSTM
  [OK] Transformer
Đã tải 4/4 mô hình.
 * Running on http://127.0.0.1:5000
```

Backend sử dụng Flask và chạy tại địa chỉ:

```text
http://127.0.0.1:5000
```

Có thể kiểm tra trạng thái các mô hình bằng cách truy cập:

```text
http://127.0.0.1:5000/api/models
```

**Lưu ý:** Giữ nguyên cửa sổ Terminal đang chạy Backend. Không đóng cửa sổ này trong quá trình sử dụng website.

### 6.6. Khởi chạy Frontend

Mở **một cửa sổ Terminal hoặc CMD mới**, không sử dụng lại cửa sổ đang chạy Backend.

Tại thư mục gốc của dự án, di chuyển vào thư mục `frontend`:

```bash
cd frontend
```

Khởi chạy máy chủ web:

```bash
python -m http.server 8000
```

Sau khi máy chủ khởi chạy thành công, mở trình duyệt và truy cập:

**Giao diện chính:**

```text
http://127.0.0.1:8000/
```

**Trang so sánh mô hình:**

```text
http://127.0.0.1:8000/compare.html
```

**Lưu ý:** Backend và Frontend phải được chạy đồng thời để website có thể gửi yêu cầu dự đoán đến API.

### 6.7. Tắt hệ thống

Khi không còn sử dụng, quay lại từng cửa sổ Terminal đang chạy Backend và Frontend, nhấn:

```text
Ctrl + C
```

Thao tác này sẽ dừng các máy chủ đang hoạt động.
## 7. Hướng dẫn sử dụng

1. Truy cập giao diện website.
2. Nhập nội dung tin nhắn cần kiểm tra.
3. Chọn mô hình muốn sử dụng: Naive Bayes, SVM, BiLSTM hoặc Transformer.
4. Nhấn nút **Phân loại**.
5. Theo dõi nhãn dự đoán và xác suất được hiển thị.

Người dùng cũng có thể chọn chức năng **So sánh cả 4 mô hình** để xem kết quả dự đoán của các mô hình trên cùng một tin nhắn.

## 8. Kết quả thực nghiệm

Các mô hình được đánh giá trên cùng tập Test gồm 776 tin nhắn, trong đó có 98 tin Spam.

Các chỉ số Precision, Recall và F1-score dưới đây được tính cho lớp Spam.

| Mô hình | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Naive Bayes | 99.10% | 95.96% | 96.94% | 96.45% | 0.9950 | 0.9847 |
| SVM | 98.45% | 92.16% | 95.92% | 94.00% | 0.9870 | 0.9752 |
| BiLSTM | 98.32% | 92.93% | 93.88% | 93.40% | 0.9845 | 0.9670 |
| Transformer | 98.71% | 94.00% | 95.92% | 94.95% | 0.9903 | 0.9793 |

### Nhận xét

- Naive Bayes đạt F1-score cao nhất trong lần đánh giá hiện tại, ở mức 96.45%.
- Transformer đạt F1-score 94.95%, với Recall 95.92%.
- SVM đạt F1-score 94.00%.
- BiLSTM đạt F1-score 93.40% sau khi được huấn luyện lại theo quy trình tiền xử lý chung.

Kết quả cho thấy các mô hình đều có khả năng phân loại tốt trên tập kiểm thử. Tuy nhiên, chưa nên kết luận một mô hình luôn tốt hơn các mô hình còn lại chỉ dựa trên một lần đánh giá.

### Một số thông tin bổ sung

- Khoảng tin cậy 95% được tính bằng bootstrap trên tập kiểm thử.
- Kiểm định McNemar hiện được thực hiện giữa Naive Bayes và SVM.
- Cross-validation phân tầng 5 fold × 3 lần đã được thực hiện cho Naive Bayes và SVM.
- BiLSTM và Transformer hiện có kết quả từ một seed huấn luyện.

Các kết quả chi tiết, ma trận nhầm lẫn và thông tin phân tích được lưu trong thư mục `results/`. Trang so sánh mô hình sử dụng dữ liệu tổng hợp được tạo từ kết quả thực nghiệm.

## 9. Huấn luyện và đánh giá lại mô hình

Dự án cung cấp script `src/run_all.py` để điều phối quá trình huấn luyện và phân tích.

Các lệnh có thể chạy tại thư mục gốc dự án:

**Chạy huấn luyện và phân tích cho Naive Bayes, SVM:**

```bash
python src/run_all.py
```

**Huấn luyện thêm BiLSTM và Transformer:**

```bash
python src/run_all.py --train-dl
```

**Chạy thêm 5 seed phụ cho hai mô hình học sâu:**

```bash
python src/run_all.py --train-dl --dl-seeds 5
```

**Bỏ qua bước Cross-validation:**

```bash
python src/run_all.py --skip-cv
```

**Không huấn luyện lại Naive Bayes và SVM:**

```bash
python src/run_all.py --skip-ml
```

Ngoài ra, có thể chạy riêng từng script huấn luyện:

**BiLSTM:**

```bash
python src/DL/LSTM/lstm_train_eval.py
```

**Transformer:**

```bash
python src/DL/transformer/train_transformer.py
```

Sau khi huấn luyện hoặc cập nhật kết quả, tạo lại dữ liệu tổng hợp bằng lệnh:

```bash
python src/analysis/build_summary.py
```

Kết quả tổng hợp được ghi vào:

```text
results/summary.json
frontend/js/summary_data.js
```

**Lưu ý:**

- Các mô hình đã được huấn luyện và lưu sẵn trong thư mục `models/`, vì vậy không cần huấn luyện lại để sử dụng hệ thống.
- Các lệnh huấn luyện lại có thể ghi đè mô hình và kết quả hiện tại.
- Huấn luyện học sâu cần cài đặt PyTorch.
- Kết quả có thể thay đổi khi sử dụng seed hoặc cấu hình huấn luyện khác.

## 10. Kiểm thử API bằng Postman

Ngoài giao diện web, Backend có thể được kiểm thử trực tiếp bằng Postman.

**Endpoint:**

```text
POST http://127.0.0.1:5000/api/predict
```

**Headers:**

```text
Content-Type: application/json
```

**Request Body:**

```json
{
  "message": "Congratulations! You have won a free prize!",
  "model": "naive_bayes"
}
```

Các giá trị hợp lệ của trường `model`:

| Mô hình | Giá trị |
|---|---|
| Naive Bayes | `naive_bayes` |
| SVM | `svm` |
| BiLSTM | `bilstm` |
| Transformer | `transformer` |

Một số API khác:

| Endpoint | Chức năng |
|---|---|
| `POST /api/predict` | Dự đoán bằng một mô hình |
| `POST /api/predict_all` | Dự đoán bằng cả bốn mô hình |
| `GET /api/models` | Kiểm tra trạng thái các mô hình |
| `GET /api/summary` | Lấy dữ liệu tổng hợp kết quả |

## 11. Hạn chế của dự án

- Bộ dữ liệu chủ yếu gồm tin nhắn SMS tiếng Anh, do đó hệ thống chưa được thiết kế để phân loại tin nhắn tiếng Việt.
- Số lượng tin nhắn Spam trong tập kiểm thử còn hạn chế (98 mẫu), vì vậy kết quả đánh giá vẫn có độ bất định.
- Transformer được xây dựng và huấn luyện trên bộ dữ liệu của dự án, không sử dụng mô hình ngôn ngữ tiền huấn luyện.
- Kết quả thực nghiệm có thể thay đổi khi sử dụng dữ liệu hoặc cấu hình huấn luyện khác.

## 12. Tác giả và mục đích dự án

Dự án được xây dựng phục vụ mục đích học tập, thực hành và nghiên cứu trong lĩnh vực Machine Learning và Deep Learning.
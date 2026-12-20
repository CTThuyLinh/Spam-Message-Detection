
// 1. Lấy các phần tử HTML
const messageInput = document.getElementById("message");
const modelSelect = document.getElementById("model");
const modelPicker = document.getElementById("model-picker");
const predictButton = document.getElementById("predict-btn");
const result = document.getElementById("result");
const allResults = document.getElementById("all-results");

// 2. Địa chỉ Backend API
const API_BASE = "http://127.0.0.1:5000";
const API_URL = API_BASE + "/api/predict";
const API_ALL_URL = API_BASE + "/api/predict_all";

// 3. Tên hiển thị của các mô hình
const modelNames = {
    naive_bayes: "Naive Bayes",
    svm: "SVM",
    bilstm: "BiLSTM",
    transformer: "Transformer"
};

// 4. Hàm tiện ích
const pct = (x) =>
    typeof x === "number" && Number.isFinite(x)
        ? (x * 100).toFixed(2) + "%"
        : "-";

const getMode = () => {
    const selected = document.querySelector('input[name="mode"]:checked');
    return selected ? selected.value : "single";
};

function el(tag, className, text) {
    const node = document.createElement(tag);

    if (className) node.className = className;

    if (text !== undefined) {
        node.textContent = text;
    }

    return node;
}

// 5. Gửi yêu cầu đến Backend
async function postJSON(url, body) {
    const response = await fetch(url, {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify(body)
    });

    let data;

    try {
        data = await response.json();
    } catch {
        throw new Error("Backend trả về dữ liệu không hợp lệ.");
    }

    if (!response.ok || !data.success) {
        throw new Error(data.message || "Không thể phân loại tin nhắn!");
    }

    return data;
}

// 6. Chuyển token đặc biệt thành nội dung dễ hiểu
const specialTokens = {
    urltoken: "[đường dẫn]",
    phonetoken: "[số điện thoại]",
    moneytoken: "[số tiền]",
    capstoken: "[VIẾT HOA]"
};

const prettyTerm = (term) =>
    String(term).split(" ").map(w => specialTokens[w] || w).join(" ");

// 7. Hiển thị các từ đóng góp vào kết quả
function termsBlock(explanation) {
    if (!explanation) return null;

    const box = el("div", "terms");

    const spamTerms = Array.isArray(explanation.spam_terms)
        ? explanation.spam_terms
        : [];

    const hamTerms = Array.isArray(explanation.ham_terms)
        ? explanation.ham_terms
        : [];

    const spam = spamTerms.map(t => prettyTerm(t.term));
    const ham = hamTerms.map(t => prettyTerm(t.term));

    if (spam.length) {
        box.appendChild(
            el("p", "terms-spam",
                "Từ khóa nghiêng về Spam: " + spam.join(", ")
            )
        );
    }

    if (ham.length) {
        box.appendChild(
            el("p", "terms-ham",
                "Từ khóa nghiêng về Ham: " + ham.join(", ")
            )
        );
    }

    return box.childNodes.length ? box : null;
}

// 8. Hiển thị kết quả một mô hình
function showSingle(data) {
    const isSpam = data.prediction === "spam";

    result.className = isSpam ? "spam" : "ham";
    result.textContent = "";

    result.appendChild(
        el("div", "",
            isSpam
                ? "SPAM - Đây là tin nhắn rác."
                : "HAM - Đây là tin nhắn bình thường."
        )
    );

    result.appendChild(
        el("div", "meta",
            "Mô hình: " + (modelNames[data.model] || data.model)
        )
    );

    if (data.probability) {
        result.appendChild(
            el("div", "meta",
                "Xác suất Ham: " + pct(data.probability.ham)
            )
        );

        result.appendChild(
            el("div", "meta",
                "Xác suất Spam: " + pct(data.probability.spam)
            )
        );
    }

    if (data.latency_ms !== undefined && data.latency_ms !== null) {
        result.appendChild(
            el("div", "meta",
                "Thời gian dự đoán: " + data.latency_ms + " ms"
            )
        );
    }

    const terms = termsBlock(data.explanation);

    if (terms) result.appendChild(terms);
}

// 9. Hiển thị kết quả của cả bốn mô hình
function showAll(data) {
    allResults.textContent = "";
    allResults.hidden = false;

    let spamVotes = 0;
    let okModels = 0;

    Object.keys(modelNames).forEach((key) => {
        const r = data.results?.[key];

        const card = el("div", "result-card");

        card.appendChild(el("h3", "", modelNames[key]));

        if (!r || r.error || !["spam", "ham"].includes(r.prediction)) {
            card.classList.add("unavailable");

            card.appendChild(
                el("p", "meta",
                    "Không chạy được: " +
                    ((r && r.error) || "Dữ liệu trả về không hợp lệ.")
                )
            );
        } else {
            okModels++;

            const isSpam = r.prediction === "spam";

            if (isSpam) spamVotes++;

            card.classList.add(isSpam ? "spam" : "ham");

            card.appendChild(
                el("p", "verdict", isSpam ? "SPAM" : "HAM")
            );

            card.appendChild(
                el("p", "meta",
                    "P(spam) = " + pct(r.probability?.spam)
                )
            );

            if (r.latency_ms !== undefined && r.latency_ms !== null) {
                card.appendChild(
                    el("p", "meta", r.latency_ms + " ms")
                );
            }

            const terms = termsBlock(r.explanation);

            if (terms) card.appendChild(terms);
        }

        allResults.appendChild(card);
    });

    // Không có mô hình nào chạy thành công
    if (okModels === 0) {
        result.className = "error";
        result.textContent = "Không có mô hình nào sẵn sàng.";
        return;
    }

    // Hiển thị kết quả theo số phiếu
    // Hiển thị kết quả theo số phiếu
    const isMajoritySpam = spamVotes * 2 > okModels;
    const hamVotes = okModels - spamVotes;

    result.className = isMajoritySpam ? "spam" : "ham";

    let summary;
    if (spamVotes === 0) {
        summary = `Kết quả: ${okModels}/${okModels} mô hình cho rằng đây là HAM.`;
    } else if (hamVotes === 0) {
        summary = `Kết quả: ${okModels}/${okModels} mô hình cho rằng đây là SPAM.`;
    } else {
        summary = `Kết quả: ${spamVotes}/${okModels} mô hình cho rằng đây là SPAM (không thống nhất).`;
    }

    if (okModels < 4) {
        summary += ` Lưu ý: Có ${4 - okModels} mô hình không chạy được.`;
    }

    result.textContent = summary;
}

// 10. Chuyển đổi chế độ phân loại
document.querySelectorAll('input[name="mode"]').forEach((radio) => {
    radio.addEventListener("change", () => {
        modelPicker.hidden = getMode() === "all";
        allResults.hidden = true;
        result.className = "";
        result.textContent = "Kết quả phân loại sẽ hiển thị tại đây.";
    });
});

// 11. Chọn tin nhắn mẫu
document.querySelectorAll(".sample-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
        messageInput.value = btn.dataset.text;
        messageInput.focus();
    });
});

// 12. Xử lý sự kiện phân loại
predictButton.addEventListener("click", async function () {
    const message = messageInput.value.trim();
    const mode = getMode();

    // Kiểm tra nội dung
    if (!message) {
        result.textContent = "Vui lòng nhập nội dung tin nhắn!";
        result.className = "error";
        allResults.hidden = true;
        return;
    }

    if (message.length > 2000) {
        result.textContent = "Tin nhắn không được vượt quá 2000 ký tự.";
        result.className = "error";
        allResults.hidden = true;
        return;
    }

    // Trạng thái đang xử lý
    predictButton.disabled = true;
    predictButton.textContent = "Đang phân loại...";

    result.textContent = "Đang gửi tin nhắn đến mô hình AI...";
    result.className = "";
    allResults.hidden = true;

    try {
        if (mode === "all") {
            const data = await postJSON(API_ALL_URL, {
                message: message
            });

            showAll(data);
        } else {
            const data = await postJSON(API_URL, {
                message: message,
                model: modelSelect.value
            });

            showSingle(data);
        }
    } catch (error) {
        console.error("Lỗi phân loại:", error);

        const offline = error instanceof TypeError;

        result.textContent = offline
            ? "Không kết nối được Backend. Hãy kiểm tra và chạy: python backend/app.py"
            : "Đã xảy ra lỗi: " + error.message;

        result.className = "error";
    } finally {
        predictButton.disabled = false;
        predictButton.textContent = "Phân loại tin nhắn";
    }
});

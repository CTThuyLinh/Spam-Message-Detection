// Trang so sánh: toàn bộ số liệu đọc từ window.SUMMARY (js/summary_data.js).
// Chạy `python src/run_all.py` để cập nhật khi huấn luyện lại mô hình.

const S = window.SUMMARY;
const pct = (x, d = 2) => (x === null || x === undefined) ? "-" : (x * 100).toFixed(d) + "%";
const num = (x, d = 3) => (x === null || x === undefined) ? "-" : Number(x).toFixed(d);

function el(tag, text, className) {
    const n = document.createElement(tag);
    if (text !== undefined) n.textContent = text;
    if (className) n.className = className;
    return n;
}

function cell(tr, text, sub) {
    const td = el("td", text);
    if (sub) td.appendChild(el("small", sub));
    tr.appendChild(td);
    return td;
}

function fmtTime(s) {
    if (s === null || s === undefined) return "-";
    return s < 60 ? s.toFixed(1) + " giây" : (s / 60).toFixed(1) + " phút";
}

function fmtMs(ms) { return ms === null || ms === undefined ? "-" : ms.toFixed(2) + " ms"; }
function fmtKb(kb) { return kb === null || kb === undefined ? "-" : (kb >= 1024 ? (kb / 1024).toFixed(1) + " MB" : kb.toFixed(0) + " KB"); }

function ciText(ci) { return ci ? "[" + pct(ci.F1_Spam[0], 1) + " - " + pct(ci.F1_Spam[1], 1) + "]" : ""; }

function cvFor(name) {
    const row = (S.cv_robustness || []).find(r => r.model === name);
    return row ? "CV 5x3: F1 = " + pct(row.F1_Spam_mean, 1) + " ± " + pct(row.F1_Spam_std, 1) : null;
}

function stabilityFor(m) {
    if (m.seeds && m.seeds.n > 1) {
        return m.seeds.n + " seed: F1 = " + pct(m.seeds.F1_Spam_mean, 1) + " ± " + pct(m.seeds.F1_Spam_std, 1);
    }
    return cvFor(m.name) || "Mới có 1 lần chạy";
}

function renderWarnings() {
    const box = document.getElementById("warnings");
    const d = S.dataset;
    const msgs = [];
    const legacy = S.models.filter(m => !m.unified_protocol);
    if (legacy.length) {
        msgs.push("Kết quả của " + legacy.map(m => m.name).join(", ") +
            " đến từ lần chạy cũ, chưa theo cùng quy trình với các mô hình còn lại " +
            "(chạy lại bằng: python src/run_all.py --train-dl). Hãy so sánh thận trọng.");
    }
    msgs.push("Tập test chỉ có " + d.n_test_spam + " tin Spam, nên chênh lệch 1-3 điểm % giữa các mô hình " +
        "tương ứng vài tin nhắn và thường nằm trong khoảng tin cậy (xem cột F1).");
    msgs.push(d.n_test_near_dup + "/" + d.n_test + " tin test (" + d.n_test_spam_near_dup +
        " tin Spam) có bản gần-trùng trong tập train; cột 'F1 trên test sạch' đã loại các tin này.");
    msgs.forEach(t => box.appendChild(el("div", t, "warning-box")));
}

function renderTables() {
    const d = S.dataset;
    document.getElementById("table-note").textContent =
        "Kết quả trên tập Test (" + d.n_test + " mẫu, " + d.n_test_spam + " Spam). " +
        "Precision, Recall và F1-score được tính cho lớp Spam. Cập nhật lúc " + S.generated_at + ".";

    const body = document.getElementById("metrics-body");
    const cost = document.getElementById("cost-body");
    S.models.forEach(m => {
        const x = m.metrics, r = m.runtime;
        const tr = document.createElement("tr");
        const first = cell(tr, m.name);
        first.appendChild(el("small", m.unified_protocol ? "tiền xử lý chung" : "lần chạy cũ"));
        cell(tr, pct(x.Accuracy));
        cell(tr, pct(x.Precision_Spam), "FP = " + x.FP);
        cell(tr, pct(x.Recall_Spam), "FN = " + x.FN);
        cell(tr, pct(x.F1_Spam), ciText(m.ci));
        cell(tr, num(x.ROC_AUC));
        cell(tr, num(x.PR_AUC));
        body.appendChild(tr);

        const tc = document.createElement("tr");
        cell(tc, m.name);
        cell(tc, fmtTime(r.train_time_s));
        cell(tc, fmtMs(r.infer_ms_per_msg));
        cell(tc, fmtKb(r.model_size_kb));
        cell(tc, pct(x.F1_Spam_clean));
        cell(tc, stabilityFor(m));
        cost.appendChild(tc);
    });
}

function renderChart() {
    if (typeof Chart === "undefined") {
        document.querySelector(".chart-container").textContent =
            "Không tải được Chart.js (cần kết nối Internet để vẽ biểu đồ).";
        return;
    }
    const series = [
        ["Accuracy", "Accuracy", "#2563eb"], ["Precision", "Precision_Spam", "#16a34a"],
        ["Recall", "Recall_Spam", "#f59e0b"], ["F1-score", "F1_Spam", "#8b5cf6"]
    ];
    new Chart(document.getElementById("modelChart"), {
        type: "bar",
        data: {
            labels: S.models.map(m => m.name),
            datasets: series.map(([label, key, color]) => ({
                label: label,
                data: S.models.map(m => +(m.metrics[key] * 100).toFixed(2)),
                backgroundColor: color
            }))
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { position: "top" },
                tooltip: { callbacks: { label: c => c.dataset.label + ": " + c.parsed.y.toFixed(2) + "%" } }
            },
            scales: {
                y: { beginAtZero: true, min: 0, max: 100, title: { display: true, text: "Giá trị (%)" },
                     ticks: { callback: v => v + "%" } },
                x: { title: { display: true, text: "Mô hình" } }
            }
        }
    });
}


function renderConclusions() {
    const box = document.getElementById("conclusions");

    const add = (title, text) => {
        const item = el("div", undefined, "conclusion-item");
        item.appendChild(el("h3", title));
        item.appendChild(el("p", text));
        box.appendChild(item);
    };

    // Nhận xét từng mô hình
    S.models.forEach(m => {
        const x = m.metrics;

        let t = "Precision " + pct(x.Precision_Spam) +
            " (nhầm " + x.FP + " tin thường thành Spam), Recall " +
            pct(x.Recall_Spam) +
            " (bỏ sót " + x.FN + " tin Spam), F1 " +
            pct(x.F1_Spam) + ".";

        if (!m.unified_protocol) {
            t += " Lưu ý: số liệu từ lần chạy cũ, chưa cùng quy trình với các mô hình khác.";
        }

        add(m.name, t);
    });

    // Xếp hạng theo F1-score
    const ranked = [...S.models].sort(
        (a, b) => b.metrics.F1_Spam - a.metrics.F1_Spam
    );

    const best = ranked[0];

    let conclusion =
        best.name + " có F1-score cao nhất (" +
        pct(best.metrics.F1_Spam) + "). ";

    // Kiểm định McNemar
    const tests = S.mcnemar || [];

    const significant = tests.filter(r => r.p_value < 0.05);

    if (tests.length === 0) {
        conclusion += "Chưa có đủ dữ liệu kiểm định McNemar để so sánh các mô hình.";
    } else if (significant.length === 0) {
        conclusion +=
            "Các kiểm định McNemar đều cho p-value lớn hơn hoặc bằng 0.05. " +
            "Do đó, chưa có bằng chứng về sự khác biệt có ý nghĩa thống kê " +
            "về tỷ lệ dự đoán đúng giữa các cặp mô hình ở mức ý nghĩa 5%.";
    } else {
        conclusion +=
            "Có " + significant.length +
            " cặp mô hình cho thấy sự khác biệt có ý nghĩa thống kê " +
            "theo kiểm định McNemar ở mức ý nghĩa 5%.";
    }

    add("Kết luận chung", conclusion);

    // Nhận xét chi phí tính toán
    const withTime = S.models.filter(
        m => m.runtime.train_time_s !== null &&
             m.runtime.train_time_s !== undefined
    );

    const withInfer = S.models.filter(
        m => m.runtime.infer_ms_per_msg !== null &&
             m.runtime.infer_ms_per_msg !== undefined
    );

    let cost = "";

    if (withTime.length === S.models.length) {
        const fastest = [...withTime].sort(
            (a, b) => a.runtime.train_time_s - b.runtime.train_time_s
        )[0];

        cost += "Huấn luyện nhanh nhất: " +
            fastest.name + " (" +
            fmtTime(fastest.runtime.train_time_s) + "). ";
    } else {
        cost += "Chưa có đủ dữ liệu thời gian huấn luyện của tất cả mô hình. ";
    }

    if (withInfer.length > 0) {
        const fastest = [...withInfer].sort(
            (a, b) => a.runtime.infer_ms_per_msg - b.runtime.infer_ms_per_msg
        )[0];

        cost += "Dự đoán nhanh nhất trong số mô hình đã đo: " +
            fastest.name + " (" +
            fmtMs(fastest.runtime.infer_ms_per_msg) + "/tin). ";
    }

    const bySize = S.models
        .filter(m => m.runtime.model_size_kb)
        .sort((a, b) =>
            a.runtime.model_size_kb - b.runtime.model_size_kb
        );

    if (bySize.length > 0) {
        cost += "File mô hình nhỏ nhất: " +
            bySize[0].name + " (" +
            fmtKb(bySize[0].runtime.model_size_kb) + ").";
    }

    add("Chi phí tính toán", cost);
}


if (!S || !Array.isArray(S.models) || S.models.length === 0) {
    document.getElementById("table-note").textContent =
        "Chưa có số liệu hoặc dữ liệu không hợp lệ. Hãy kiểm tra summary_data.js.";
} else {
    renderWarnings();
    renderTables();
    renderChart();
    renderConclusions();
}

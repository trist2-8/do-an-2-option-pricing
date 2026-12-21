"""Standalone research figures and an evidence-based Vietnamese pilot report."""

from pathlib import Path
from datetime import datetime, timedelta, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def create_figures(output, comparison, predictions, crr, mc, selected):
    figures = Path(output) / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 140,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for contract, group in crr.groupby("contract"):
        axes[0].loglog(group.steps, group.absolute_error, "o-", label=contract)
    axes[0].set(xlabel="CRR steps", ylabel="Absolute price error", title="CRR convergence (may oscillate)")
    axes[0].legend()
    for (contract, anti), group in mc.groupby(["contract", "antithetic"]):
        axes[1].loglog(group.n_paths, group.empirical_rmse, "o-",
                       label=f"{contract}, {'antithetic' if anti else 'plain'}")
    paths = np.array([1000, 100000])
    anchor = mc.loc[(mc.contract == "ATM") & (mc.antithetic == False)].iloc[0]
    axes[1].loglog(paths, anchor.empirical_rmse * np.sqrt(anchor.n_paths / paths),
                   "k--", alpha=.6, label="reference slope -1/2")
    axes[1].set(xlabel="Terminal paths", ylabel="Empirical RMSE over independent runs",
                title="Monte Carlo convergence")
    axes[1].legend(fontsize=8)
    fig.savefig(figures / "convergence.png", bbox_inches="tight")
    fig.savefig(figures / "convergence.pdf", bbox_inches="tight")
    plt.close(fig)

    methods = [selected, "crr_1000", [c for c in predictions if c.startswith("mc_plain_")][-1]]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, method in zip(axes, methods):
        ax.scatter(predictions.bs_price, predictions[method], s=13, alpha=.65)
        endpoints = [0, max(predictions.bs_price.max(), predictions[method].max()) * 1.03]
        ax.plot(endpoints, endpoints, "k--", linewidth=.8)
        ax.set(xlabel="Black-Scholes price", ylabel="Estimated price", title=method)
    fig.savefig(figures / "price_comparison.png", bbox_inches="tight")
    fig.savefig(figures / "price_comparison.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    colors = plt.get_cmap("tab10")
    rows = comparison.loc[comparison.method != "black_scholes"].reset_index(drop=True)
    for i, row in rows.iterrows():
        ax.scatter(row.microseconds_per_option, row.mae, s=45, color=colors(i), label=row.method)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8, frameon=False)
    bs_time = comparison.loc[comparison.method == "black_scholes", "microseconds_per_option"].iloc[0]
    ax.set(xscale="log", yscale="log", xlabel="Median microseconds per contract (batch throughput)",
           ylabel="MAE on identical test contracts", title="Measured accuracy and inference cost")
    ax.text(.02, .02, f"BS analytic baseline: {bs_time:.3f} us/contract; zero reference error\n"
                      "Training excluded here and reported separately. Hardware-specific timings.",
            transform=ax.transAxes, fontsize=8, va="bottom")
    fig.savefig(figures / "accuracy_runtime.png", bbox_inches="tight")
    fig.savefig(figures / "accuracy_runtime.pdf", bbox_inches="tight")
    plt.close(fig)


def markdown_table(frame, columns, labels=None):
    headers = labels or columns
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, (int, np.integer)):
                values.append(str(value))
            elif isinstance(value, (float, np.floating)):
                values.append(f"{value:.6g}")
            else:
                values.append(str(value).replace("|", "/"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(output, config, training, evaluation, comparison, mc_convergence):
    selected = config["selected_model"]
    local_time = datetime.fromisoformat(config["created_utc"]).astimezone(timezone(timedelta(hours=7)))
    training_table = markdown_table(training, ["method", "fit_seconds", "validation_rmse", "validation_mae"],
                                    ["Mô hình", "Huấn luyện (s)", "RMSE validation", "MAE validation"])
    comparison_table = markdown_table(comparison, ["method", "n", "mae", "rmse", "max_abs_error", "microseconds_per_option"],
                                      ["Phương pháp", "Số hợp đồng", "MAE", "RMSE", "Sai số lớn nhất", "µs/hợp đồng"])
    evaluation_table = markdown_table(evaluation, ["dataset", "method", "n", "mae", "rmse", "bound_violation_rate"],
                                      ["Tập", "Mô hình", "Số mẫu", "MAE", "RMSE", "Tỷ lệ vi phạm biên giá"])
    uncertainty = pd.read_csv(output / "mc_confidence_intervals.csv")
    coverage = uncertainty.groupby("method").agg(
        coverage=("ci_covers_bs", "mean"), mean_std_error=("std_error", "mean"),
        zero_std_error_count=("std_error", lambda series: int((series == 0).sum())),
    ).reset_index()
    coverage_table = markdown_table(coverage, ["method", "coverage", "mean_std_error", "zero_std_error_count"],
                                    ["Phương pháp", "Tỷ lệ CI chứa giá BS", "SE trung bình", "Số SE = 0"])
    text = f"""# Kết quả chạy thử

Ngày chạy tại Việt Nam (UTC+7): {local_time.strftime('%d/%m/%Y %H:%M:%S')}. Seed: {config['seed']}. Cấu hình: {'quick' if config['quick'] else 'full'}.

Đây là kết quả trên dữ liệu mô phỏng trong mô hình Black–Scholes với q = 0. Giá chuẩn là giá giải tích; các con số đo độ chính xác khi xấp xỉ mô hình này. Chưa có dữ liệu thị trường trong thực nghiệm.

## Dữ liệu và chọn mô hình

Tổng số mẫu cùng miền: {config['n_total_in_domain']}; chia train/validation/test theo tỷ lệ 70%/15%/15%. Dữ liệu lấy mẫu Latin hypercube rồi chia ngẫu nhiên, nên các điểm có cấu trúc phân tầng, không phải một bộ mẫu IID độc lập. Tập ngoài miền có {config['n_ood']} mẫu, sigma từ 0.60 đến 0.90; các biến còn lại giữ cùng miền lấy mẫu. Mô hình được chọn bằng RMSE trên validation: `{selected}`. Kết quả test và ngoài miền được tính sau bước chọn này. StandardScaler và tham số mô hình chỉ được fit từ train; hai mô hình tách thêm validation nội bộ để dừng sớm.

{training_table}

Thời gian sinh toàn bộ dữ liệu cùng miền và nhãn: {config['dataset_generation_seconds']:.6f} s. Chi phí này bao gồm cả dữ liệu đánh giá nên không phải chi phí tạo nhãn riêng cho train. Thời gian huấn luyện ở bảng trên được đo riêng.

## Sai số trên tập kiểm tra

{evaluation_table}

Biên giá được kiểm tra trên dự đoán thô, không cắt về miền hợp lệ. MAE và RMSE có cùng đơn vị với S, K; CSV còn có sai số chuẩn hóa theo K. Không dùng MAPE vì giá quyền chọn có thể gần 0. Tập ngoài miền chỉ gây dịch chuyển sigma; kết quả không mô tả mọi kiểu dịch chuyển phân phối.

## So sánh trên cùng hợp đồng

{comparison_table}

Tất cả dòng dùng cùng {config['n_benchmark']} hợp đồng được lấy từ test. Thời gian là trung vị của {config['timing_repeats']} lần chạy sau một lần khởi động, có giới hạn thư viện tính toán ở 1 luồng. Mỗi lần đo định giá cả lô; µs/hợp đồng là thời gian lô chia số hợp đồng, không phải độ trễ của một yêu cầu đơn lẻ. Phần học máy tính cả chuẩn bị đặc trưng và chuyển giá chuẩn hóa về giá. CRR dùng lùi cây O(N²); Monte Carlo lấy trực tiếp giá tài sản tại đáo hạn theo GBM. Mức tối ưu mã nguồn và cách vector hóa khác nhau giữa các phương pháp, vì vậy thời gian này gắn với cách cài đặt hiện tại.

Giá Black–Scholes cũng được đo thời gian. Đồ án cần giải thích chi phí huấn luyện và tạo nhãn khi bàn về lợi ích tốc độ của học máy. Kết quả tại một seed và một cấu hình chưa đủ để kết luận phương pháp nào tốt nhất.

## Khoảng tin cậy Monte Carlo

{coverage_table}

Khoảng tin cậy 95% dùng xấp xỉ chuẩn. SE của đối ngẫu tính từ các trung bình cặp độc lập. n_paths luôn là tổng số giá cuối kỳ, bao gồm cả hai phần tử trong cặp. Với payoff hiếm, mẫu có thể cho SE = 0 dù giá thật dương; không được xem khoảng co về 0 là bằng chứng định giá chính xác. Tỷ lệ bao phủ trên nhiều hợp đồng ở bảng này có sai số lấy mẫu và khác với đánh giá bao phủ lặp lại trên một hợp đồng cố định.

Các lần đo thời gian tái sử dụng seed để giữ nguyên công việc. Chúng không phải các lần lặp độc lập để đánh giá sai số. `convergence_mc.csv` dùng {int(mc_convergence.replications.iloc[0])} seed độc lập cho mỗi cấu hình và hợp đồng. Các phương pháp Monte Carlo trên cùng hợp đồng có chung seed gốc; phần so sánh sai số giữa chúng có thể tương quan.

## Kiểm tra hội tụ và tính chất giá

![Hội tụ](figures/convergence.png)

CRR có thể hội tụ dao động khi số bước thay đổi. Đường O(M^(-1/2)) trên hình là đường tham chiếu cho RMSE Monte Carlo. Số lần lặp chạy thử còn nhỏ nên không dùng hình này để khẳng định một tốc độ hội tụ thực nghiệm chính xác.

![Giá dự đoán và giá chuẩn](figures/price_comparison.png)

![Sai số và thời gian](figures/accuracy_runtime.png)

`shape_checks.csv` kiểm tra sai phân theo S và sigma, gồm dấu delta, giới hạn delta, độ lồi theo S và dấu vega. Đây là chẩn đoán cục bộ tại các điểm mẫu, không phải chứng minh mô hình học máy thỏa điều kiện không có cơ hội kinh doanh chênh lệch giá trên toàn miền. Với cây quyết định, sai phân hữu hạn có thể chạm các đoạn hằng hoặc biên chia nhánh.

## Việc tiếp theo trong tuần 2

Chạy nhiều seed độc lập, thử cỡ tập huấn luyện và siêu tham số bằng validation, rồi khóa cấu hình trước khi đánh giá cuối. Nếu thay đổi mô hình dựa trên kết quả test của chạy thử này, cần tạo tập kiểm tra cuối mới để giữ đánh giá độc lập. Phân tích riêng vùng gần đáo hạn và quanh S/K = 1, kiểm tra các vi phạm biên giá, so sánh trên phần cứng cố định. Chỉ mở rộng sang dữ liệu thị trường nếu còn thời gian và có nguồn dữ liệu quyền chọn châu Âu phù hợp.

## Tái lập

Lệnh từ thư mục dự án: `python scripts/run_experiment.py {'--quick ' if config['quick'] else ''}--seed {config['seed']} --output results/{'pilot' if config['quick'] else 'full'}`.

Phiên bản Python, thư viện, hệ điều hành, tham số mô hình, seed và cấu hình nằm trong `config.json`, `model_parameters.json`, `requirements-tested.txt`. Các file joblib chỉ nên nạp khi biết rõ nguồn tạo.
"""
    (Path(output) / "BAO_CAO_CHAY_THU.md").write_text(text, encoding="utf-8")

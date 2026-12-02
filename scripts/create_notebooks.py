from pathlib import Path
import textwrap

import nbformat


# tạo notebook bằng các ô markdown và code thông thường
ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP = """
# tìm thư mục gốc khi mở notebook từ một thư mục con
from pathlib import Path
import os
import sys

# giới hạn số luồng để máy không bị quá tải khi chạy nhiều phép tính
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

project_root = Path.cwd().resolve()
while not (project_root / "src").is_dir():
    if project_root == project_root.parent:
        raise FileNotFoundError("Run this notebook inside the project repository.")
    project_root = project_root.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.common import create_directories
from src.notebook import read_metrics, show_run, show_table
from IPython.utils.capture import capture_output

create_directories()

# hiển thị hình ngay trong notebook kể cả khi chạy từ môi trường build tự động
get_ipython().run_line_magic("matplotlib", "inline")
"""
TIME_SETUP = """
# tải dữ liệu nếu máy chưa có và lấy chuỗi giá đóng cửa Visa
from src.data_loader import load_prices
import src.time_series as time_series

prices = load_prices()
visa_close = prices["V"]
"""
IMAGE_SETUP = """
# chuẩn bị manifest có nhãn, bệnh nhân, nhóm gần trùng và tập train hoặc test
import src.image as image_processing

image_manifest = image_processing.prepare_images()
"""


PRESENTATION = {
    "time_series/01_eda.ipynb": (
        "Giá Visa có xu hướng dài hạn, nhịp tuần hay mức biến động thay đổi theo thời gian?",
        '''
        annual = read_metrics("ts_eda_by_year").rename(columns={
            "last_close": "Giá cuối năm", "daily_log_return_std": "Độ lệch chuẩn log-return"
        })
        show_table(annual, "Giá cuối năm và biến động ngày", index_label="Năm",
                   percent_columns=("Độ lệch chuẩn log-return",))
        show_table(read_metrics("ts_eda_lag_summary"), "Tự tương quan của giá và log-return")
        ''',
    ),
    "time_series/02_interpolation.ipynb": (
        "Khi che 5% quan sát, phép nội suy nào khôi phục giá Visa sát nhất?",
        '''
        interpolation_summary = interpolation_scores.sort_values("rmse").rename(columns={
            "mae": "MAE", "rmse": "RMSE", "restored": "Số điểm", "lb_stat": "Ljung–Box", "lb_pvalue": "p-value",
        })
        show_table(interpolation_summary, "Sai số và Ljung–Box trên 88 điểm bị che", index_label="Phương pháp")
        ''',
    ),
    "time_series/03_stationarity.ipynb": (
        "Biến đổi nào khiến cả ADF, KPSS và Phillips–Perron cùng ủng hộ tính dừng?",
        '''
        pvalues = stationarity_scores[["adf_pvalue", "kpss_pvalue", "pp_pvalue", "stationary_agreement"]]
        show_table(pvalues.rename(columns={
            "adf_pvalue": "p ADF", "kpss_pvalue": "p KPSS", "pp_pvalue": "p PP",
            "stationary_agreement": "Cùng ủng hộ tính dừng",
        }), "Kết quả ở mức ý nghĩa 0,05", index_label="Chuỗi")
        ''',
    ),
    "time_series/04_decomposition.ipynb": (
        "Mô hình cộng, nhân và STL giữ lại bao nhiêu phương sai trong phần dư?",
        '''
        show_table(decomposition_scores, "Tỉ lệ phương sai phần dư trên cùng tập phiên")
        show_table(components[["close", "deseasonalized", "detrended"]].tail(), "Năm phiên cuối sau phân rã STL")
        ''',
    ),
    "time_series/05_feature_extraction.ipynb": (
        "Có thể mã hóa lịch và lịch sử giá như thế nào khi dự báo phiên kế tiếp?",
        '''
        calendar_columns = ["weekday_sin", "weekday_cos", "month_sin", "month_cos", "before_holiday", "business_month_end"]
        show_table(features[calendar_columns].tail(), "Ví dụ mã hóa chu kỳ và sự kiện lịch")
        show_table(features.filter(regex=r"_21$").tail(), "Thống kê trượt 21 phiên")
        ''',
    ),
    "time_series/06_anomaly_detection.ipynb": (
        "Ba phương pháp gắn cờ bao nhiêu phiên và chúng đồng ý với nhau ở mức nào?",
        '''
        show_table(anomaly_scores, "Số phiên gắn cờ theo phương pháp")
        show_table(read_metrics("ts_anomaly_jaccard"), "Độ chồng lấn Jaccard")
        cases = read_metrics("ts_anomaly_cases")
        show_table(cases[["visa_log_return_pct", "peer_median_log_return_pct", "peer_same_direction"]],
                   "Biến động Visa và ba mã đối chiếu ở các phiên được thảo luận")
        ''',
    ),
    "time_series/07_forecasting.ipynb": (
        "Đặc trưng tiền xử lý có giúp Random Forest dự báo tốt hơn lấy giá phiên hiện tại?",
        'show_table(forecast_scores, "MAE và RMSE trên cùng 353 phiên test")',
    ),
    "time_series/08_granger_causality.ipynb": (
        "Lịch sử của mã nào bổ sung thông tin dự báo cho mã khác sau hiệu chỉnh nhiều kiểm định?",
        '''
        granger_matrix = granger_scores.pivot(index="source", columns="target", values="adjusted_pvalue")
        show_table(granger_matrix, "P-value sau hiệu chỉnh FDR", index_label="Nguồn → đích")
        ''',
    ),
    "image/01_eda.ipynb": (
        "Bộ ảnh lệch lớp đến mức nào và cần gom những ảnh nào trước khi chia tập?",
        '''
        show_table(class_counts.rename(columns={
            "count": "Số ảnh", "ratio": "Tỉ lệ trong mẫu", "ratio_to_smallest": "Gấp lớp ít nhất"
        }), "Sáu lớp trong mẫu NIH", index_label="Lớp", percent_columns=("Tỉ lệ trong mẫu",))
        duplicates = duplicate_summary.T.rename(columns={0: "Giá trị"}, index={
            "original_images": "Ảnh gốc", "exact_duplicates_removed": "Ảnh trùng đã loại",
            "near_duplicate_pairs": "Cặp gần trùng", "near_duplicate_image_ratio": "Ảnh thuộc cặp gần trùng (%)",
            "retained_images": "Ảnh giữ lại", "hamming_threshold": "Ngưỡng Hamming",
        })
        duplicates.loc["Ảnh thuộc cặp gần trùng (%)", "Giá trị"] *= 100
        show_table(duplicates, "Kiểm kê ảnh trùng và gần trùng")
        split_counts = read_metrics("image_split").rename(columns={"train": "Train", "test": "Test"})
        show_table(split_counts[["Train", "Test"]], "Số ảnh theo lớp sau khi chia nhóm bệnh nhân", index_label="Lớp")
        ''',
    ),
    "image/02_resizing.ipynb": (
        "Giảm độ phân giải làm mất bao nhiêu chi tiết so với ảnh gốc?",
        '''
        resize_summary = resize_scores.set_axis(
            ["SSIM trung bình", "SSIM độ lệch chuẩn", "PSNR trung bình (dB)", "PSNR độ lệch chuẩn (dB)"], axis=1
        )
        show_table(resize_summary, "SSIM và PSNR trên 180 ảnh gốc", index_label="Cỡ ảnh (px)")
        ''',
    ),
    "image/03_color_space.ipynb": (
        "Biểu diễn nào giữ được nhiều phương sai nhất với 50 thành phần chính?",
        'show_table(color_scores, "Phương sai giữ lại và số chiều đầu vào theo không gian màu")',
    ),
    "image/04_normalization.ipynb": (
        "Bốn cách chuẩn hóa thay đổi phân phối pixel ra sao?",
        'show_table(normalization_scores, "Thống kê KS và p-value trước và sau chuẩn hóa")',
    ),
    "image/05_augmentation.ipynb": (
        "Ảnh tăng cường dịch chuyển ra sao trong cùng phép chiếu t-SNE với ảnh gốc?",
        'show_table(augmentation_sample, "Tọa độ trước và sau của năm ảnh minh họa")',
    ),
    "image/06_ablation_study.ipynb": (
        "Khi chỉ đổi một bước xử lý, chỉ số phân loại và khả năng nhận diện từng lớp thay đổi ra sao?",
        '''
        score_labels = {
            "accuracy": "Accuracy", "f1_macro": "F1-macro", "balanced_accuracy": "Balanced accuracy",
            "converged": "Hội tụ", "features": "Số đặc trưng",
        }
        ablation_table = ablation_scores[["accuracy", "f1_macro", "balanced_accuracy", "converged"]]
        show_table(ablation_table.rename(columns=score_labels),
                   "11 cấu hình Logistic Regression trên cùng tập test", index_label="Cấu hình",
                   percent_columns=("Accuracy", "Balanced accuracy"))
        show_table(advanced_scores.rename(columns=score_labels), "Đối chứng bổ sung với PCA và mật độ cạnh",
                   index_label="Biểu diễn", percent_columns=("Accuracy", "Balanced accuracy"))
        show_table(validated_scores.rename(columns=score_labels), "Mô hình đã chọn trên validation và mốc lớp đa số",
                   index_label="Mô hình", percent_columns=("Accuracy", "Balanced accuracy"))
        ''',
    ),
    "image/07_pca.ipynb": (
        "Cần bao nhiêu thành phần để giữ 90%, 95% và 99% phương sai của ảnh?",
        'show_table(pca_thresholds, "Số thành phần theo ngưỡng phương sai tích lũy")',
    ),
    "image/08_edge_detection.ipynb": (
        "Mật độ cạnh có khác giữa các lớp và mức khác biệt lớn đến đâu?",
        'show_table(edge_scores, "ANOVA và kích thước hiệu ứng của sáu cấu hình")',
    ),
}


# ghi một chương độc lập có lý thuyết, lệnh chạy và phần phân tích
def write_notebook(path, title, theory, setup, code, discussion, interpretation=""):
    notebook = nbformat.v4.new_notebook()
    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata["language_info"] = {"name": "python", "version": "3.11"}
    question, presentation = PRESENTATION[path]
    title = title.split(". ", 1)[1]
    initialization = BOOTSTRAP.strip() + "\n\n" + textwrap.dedent(setup).strip()
    experiment = textwrap.dedent(code).strip()
    if interpretation:
        experiment += "\n\n" + textwrap.dedent(interpretation).strip()
    experiment = "with capture_output(stderr=False) as experiment_run:\n" + textwrap.indent(experiment, "    ")
    presentation = textwrap.dedent(presentation).strip() + "\nshow_run(experiment_run)"
    notebook.cells = [
        nbformat.v4.new_markdown_cell(f"# {title}\n\n{question}\n\n## Thiết kế thực nghiệm\n\n{theory}"),
        nbformat.v4.new_code_cell(initialization, metadata={"tags": ["hide-input"]}),
        nbformat.v4.new_code_cell(experiment),
        nbformat.v4.new_markdown_cell("## Kết quả"),
        nbformat.v4.new_code_cell(presentation, metadata={"tags": ["hide-input"]}),
        nbformat.v4.new_markdown_cell(f"## Phân tích và giới hạn\n\n{discussion}"),
    ]
    notebook.cells.append(nbformat.v4.new_markdown_cell(notebook_resources(path)))
    output_path = ROOT / "book" / path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, output_path)


# giữ liên kết tài nguyên khi người đọc mở riêng từng notebook
def notebook_resources(path):
    repository = "https://github.com/torusama/preprocessing-financial-X-ray"
    source = (
        "[NYSE](https://www.kaggle.com/datasets/dgawlik/nyse)"
        if path.startswith("time_series/")
        else "[NIH Chest X-rays](https://www.kaggle.com/datasets/nih-chest-xrays/data)"
    )
    return (
        "## Mã nguồn và tài nguyên\n\n"
        f"- [Notebook trên GitHub]({repository}/blob/main/book/{path}) · "
        f"[Repository]({repository}) · [Cài đặt và chạy lại]({repository}/blob/main/README.vi.md#chay-lai).\n"
        f"- Nguồn dữ liệu gốc {source}. "
        "[Gói dữ liệu dùng trong bài, notebook v2](https://www.kaggle.com/code/vtan2405/preprocessing-financial-xray-data).\n"
        "- [Bộ model và manifest Kaggle v2](https://www.kaggle.com/datasets/vtan2405/preprocessing-financial-xray-models/versions/2) · "
        f"[Phiên bản và SHA-256]({repository}/blob/main/artifacts.json)."
    )


# tạo các chương chuỗi thời gian theo đúng thứ tự trong README
def create_time_series_notebooks():
    write_notebook(
        "time_series/01_eda.ipynb",
        "1. Khám phá chuỗi giá tài chính",
        "Dùng giá đã điều chỉnh chia tách từ NYSE, gồm V, MA, AXP, JPM. Chuỗi chính là V. Không thêm cuối tuần hoặc ngày đóng cửa thành khoảng trống. ACF đo tương quan theo lag, PACF đo phần tương quan sau khi loại các lag trung gian. Số lag vẽ là $\\lfloor\\min(10\\log_{10}n,n/5)\\rfloor$. Thống kê trượt dùng 5, 21, 63 phiên, tương ứng gần một tuần, một tháng và ba tháng giao dịch.",
        TIME_SETUP,
        """
        # kiểm kê thời gian, giá trị thiếu, phân phối và cấu trúc tự tương quan
        summary = time_series.run_eda(prices)
        """,
        "Giá Visa cuối năm tăng từ 17,59 năm 2010 lên 78,02 năm 2016. Các đường trung bình trượt cùng đi lên và ACF của mức giá vẫn khoảng 0,993 ở lag 20. ACF của log-return ở lag 5, 10 và 20 lần lượt là −0,051, 0,004 và 0,037, nên chưa thấy nhịp tuần lặp lại rõ ràng.\n\nNhiễu quanh xu hướng thay đổi theo thời gian. Độ lệch chuẩn log-return ngày khoảng 2,08% năm 2010 và 1,35% năm 2016. Chương kiểm định tính dừng kiểm tra nhận định này bằng ADF, KPSS và Phillips–Perron.",
        """
        # lượng hóa chênh lệch giá đầu cuối và mức biến động hai nửa chuỗi
        price_change = visa_close.iloc[-1] / visa_close.iloc[0] - 1
        first_half_std = visa_close.iloc[:len(visa_close) // 2].std()
        second_half_std = visa_close.iloc[len(visa_close) // 2:].std()
        print(f"End-to-start price change: {price_change:.2%}")
        print(f"Price standard deviation by half: {first_half_std:.4f}, {second_half_std:.4f}")
        """,
    )
    write_notebook(
        "time_series/02_interpolation.ipynb",
        "2. So sánh nội suy",
        "Che ngẫu nhiên 5% quan sát theo MCAR với seed cố định. Loại hai đầu chuỗi khỏi vị trí che để mọi phương pháp đều khôi phục được. So sánh forward fill, linear, polynomial bậc 2 và 3, cubic spline. $MAE=\\frac{1}{m}\\sum|y_i-\\hat y_i|$, $RMSE=\\sqrt{\\frac{1}{m}\\sum(y_i-\\hat y_i)^2}$. Chỉ tính lỗi tại điểm đã che. Nội suy dùng chỉ số phiên, không dùng khoảng cách ngày lịch.",
        TIME_SETUP,
        """
        # dùng chung vị trí thiếu và lưu điểm thật để đối chiếu
        interpolation_scores = time_series.compare_interpolation(visa_close)
        """,
        "Linear có RMSE thấp nhất trong lần che mẫu này. Polynomial bậc 3 và spline cubic tự nhiên cho kết quả gần nhau vì chỉ khác điều kiện biên, trong khi các điểm che nằm trong chuỗi. Ljung–Box xét thứ tự 88 điểm bị che với 10 lag. Các điểm này cách nhau số phiên khác nhau, nên p-value chỉ nói về thứ tự sai số trong mẫu che. Nội suy hai phía dùng cho khôi phục hồi cứu.",
        """
        # so sánh sai số khôi phục thấp nhất trên cùng các điểm bị che
        best_method = interpolation_scores["rmse"].idxmin()
        print(f"Lowest retrospective interpolation RMSE: {best_method}")
        print("Two-sided interpolation is excluded from forecasting features.")
        """,
    )
    write_notebook(
        "time_series/03_stationarity.ipynb",
        "3. Kiểm định tính dừng",
        "ADF và Phillips–Perron có giả thuyết gốc là có nghiệm đơn vị. KPSS có giả thuyết gốc là chuỗi dừng quanh hằng số. Dùng mức ý nghĩa 0,05. Thử chuỗi gốc, sai phân bậc 1 và 2, log, Box–Cox và log-return. PP được tính bằng hồi quy OLS cùng phương sai dài hạn Newey–West, p-value xấp xỉ MacKinnon từ Statsmodels, không thêm dependency `arch`. Mã công thức đối chiếu [triển khai Phillips–Perron của arch](https://github.com/bashtage/arch/blob/main/arch/unitroot/unitroot.py).",
        TIME_SETUP,
        """
        # kiểm định lại sau từng phép biến đổi và giữ cảnh báo giới hạn p-value
        stationarity_scores = time_series.compare_stationarity(visa_close)
        """,
        "Sai phân bậc 1, sai phân bậc 2 và log-return đều được ba kiểm định ủng hộ. Sai phân bậc 1 đạt mục tiêu với ít phép biến đổi nhất. Log và Box–Cox thay đổi thang đo nhưng vẫn giữ xu hướng trong chuỗi mức giá.\n\nMột số giá trị KPSS chạm biên bảng tra. Nhật ký bên dưới các hình giữ cảnh báo và hướng của giới hạn. P-value in bằng 0 ở ADF hoặc PP biểu thị giới hạn độ chính xác số.",
        """
        # in các phép biến đổi được cả ba kiểm định ủng hộ
        accepted = stationarity_scores.index[stationarity_scores["stationary_agreement"]].tolist()
        print(f"Transformations supported by all three tests: {accepted}")
        """,
    )
    write_notebook(
        "time_series/04_decomposition.ipynb",
        "4. Phân rã chuỗi",
        "So sánh cộng $y=T+S+R$, nhân $y=T\\times S\\times R$ và STL. Chu kỳ 5 phiên là giả thuyết cấu trúc tuần giao dịch để khảo sát, không phải kết luận thị trường có mùa vụ. Tỉ lệ phương sai phần dư là $Var(e)/Var(y)$ trên cùng phiên hợp lệ. Với mô hình nhân, đổi về sai số giá $e=y-TS$ trước khi so sánh.",
        TIME_SETUP,
        """
        # lưu các thành phần và so sánh sai số theo đơn vị giá gốc
        decomposition_scores, components = time_series.compare_decomposition(visa_close)
        """,
        "Trên cùng 1.758 phiên hợp lệ, phân rã cộng có tỉ lệ phương sai phần dư thấp nhất (0,0004214), sát mô hình nhân (0,0004222). STL robust có tỉ lệ 0,0009509. Khi phần dư chứa biến động mạnh, robust STL có thể để lại nhiều phương sai hơn vì xu hướng bớt bị kéo theo các phiên bất thường.\n\nCác tỉ lệ này đánh giá khả năng mô tả trong mẫu. Chương dự báo tính lại điểm cuối STL trên cửa sổ quá khứ để tránh rò rỉ. Bốn điểm biên được bỏ khỏi phép so sánh vì phân rã cổ điển thiếu xu hướng tại đó.",
        """
        # hiển thị mức độ mùa vụ so với biến động giá
        seasonal_ratio = components["seasonal"].var() / visa_close.var()
        print(f"STL seasonal-to-price variance ratio: {seasonal_ratio:.6f}")
        """,
    )
    write_notebook(
        "time_series/05_feature_extraction.ipynb",
        "5. Trích xuất đặc trưng thời gian",
        "Mã hóa chu kỳ bằng $\\sin(2\\pi t/T)$ và $\\cos(2\\pi t/T)$ cho ngày trong tuần, tháng trong năm. Dùng `holidays` theo yêu cầu đặc trưng ngày lễ trong đề. Thêm cờ gần ngày lễ Mỹ, ngày làm việc cuối tháng/quý và mean/std/min/max/skewness với cửa sổ 5, 21, 63 phiên. Thông tin dùng để dự báo được giả định đã biết sau khi phiên hiện tại đóng cửa.",
        TIME_SETUP,
        """
        # không điền các giá trị rolling chưa có đủ lịch sử bằng thông tin tương lai
        features = time_series.calendar_rolling_features(visa_close)
        features.to_csv(project_root / "data/processed/calendar_rolling_features.csv")
        print(features.tail().to_string())
        print(features.isna().sum().to_string())
        """,
        "Ngày lễ liên bang Mỹ không trùng hoàn toàn lịch đóng cửa NYSE. Các cờ trước/sau ngày lễ xét 1–3 ngày lịch, chỉ là đặc trưng lịch. Ngày làm việc cuối tháng/quý không thay thế lịch giao dịch chính thức. Các giá trị thiếu đầu chuỗi do chưa đủ cửa sổ được loại sau khi ghép ma trận, không dùng backward fill. Cửa sổ gồm giá phiên t vì mục tiêu là phiên t+1.",
    )
    write_notebook(
        "time_series/06_anomaly_detection.ipynb",
        "6. Phát hiện dị thường",
        "So sánh Z-score trên chuỗi đã loại mùa vụ, Isolation Forest trên các đặc trưng cửa sổ và ngưỡng phần dư STL. Dùng $|z|>3$ cho hai cách thống kê, contamination=0,05 cho Isolation Forest. Độ chồng chéo Jaccard là $|A\\cap B|/|A\\cup B|$.",
        TIME_SETUP,
        """
        # phát hiện và đánh dấu dị thường nhưng không tự xóa biến động thị trường
        anomaly_scores = time_series.compare_anomalies(visa_close, prices)
        """,
        "Trên cùng 1.700 phiên, Z-score gắn cờ 0 phiên, Isolation Forest 85 và STL phần dư 51. Z-score trên mức giá đã loại mùa vụ vẫn chịu xu hướng nên có thể bỏ sót cú sốc ngắn. Ngày 30/10/2014, log-return Visa khoảng +9,75%, cao hơn trung vị ba mã đối chiếu +0,45%. Công bố kết quả năm tài chính và kế hoạch mua lại cổ phiếu buổi tối hôm trước là một yếu tố khả dĩ. [Họp công bố kết quả của Visa](https://investor.visa.com/events-calendar/Event-Details/2014/Q4-2014-Visa-Inc-Earnings-Conference-Call/default.aspx). Ngày 08/02/2016, Visa giảm khoảng 5,41% theo log-return và cả ba mã đối chiếu cũng giảm. Điều này phù hợp với giả thuyết biến động chung hơn là biến động riêng Visa. Bảng giá và sự trùng thời điểm chỉ giúp đặt giả thuyết về nguyên nhân.",
    )
    write_notebook(
        "time_series/07_forecasting.ipynb",
        "7. Ma trận đặc trưng và dự báo",
        "Mục tiêu là giá đóng cửa phiên t+1 khi đã biết phiên t. Chọn p từ lag PACF có ý nghĩa của sai phân tập train, tối đa 30. Ghép giá hiện tại, lag t−1 đến t−p, thống kê trượt, lịch và điểm cuối STL của cửa sổ 63 phiên quá khứ. Chia theo thời gian 80/20. Nhãn train phải trước ngày bắt đầu test, tránh nhãn train chạm phiên test. So sánh Random Forest với persistence $\\hat y_{t+1}=y_t$ bằng MAE và RMSE.",
        TIME_SETUP,
        """
        # mặc định nạp model đã tải, đặt retrain=True nếu muốn huấn luyện lại
        forecast_scores = time_series.run_forecast(visa_close, retrain=False)
        """,
        "Random Forest dự báo trực tiếp mức giá khó ngoại suy khi chuỗi tăng vượt miền train. Hai Random Forest đối chứng cùng học mức thay đổi $y_{t+1}-y_t$ và cộng lại giá phiên hiện tại. Chúng dùng cùng tham số, ngày train/test, chỉ khác bộ đầu vào lag cơ bản hoặc đầy đủ. `validation_choice` chọn thêm trọng số thay đổi từ 20% cuối của tập train theo thời gian. Trọng số bằng 0 tương ứng persistence. Tập test dùng giá phiên trước khi giá đó đã quan sát được.",
        """
        # lượng hóa chênh lệch với mốc persistence thay vì chỉ báo cáo một score
        rmse_difference = forecast_scores.loc["random_forest", "rmse"] - forecast_scores.loc["persistence", "rmse"]
        print(f"Random Forest minus persistence RMSE: {rmse_difference:.6f}")
        feature_difference = forecast_scores.loc["change_forest_full", "rmse"] - forecast_scores.loc["change_forest_lag_only", "rmse"]
        print(f"Full minus lag-only change forest RMSE: {feature_difference:.6f}")
        """,
    )
    write_notebook(
        "time_series/08_granger_causality.ipynb",
        "8. Kiểm định Granger",
        "Đồng bộ bốn mã theo phiên chung, đổi sang log-return $r_t=\\log P_t-\\log P_{t-1}$ và kiểm định tính dừng trước. Kiểm định 12 hướng với 5 lag cố định, tương ứng một tuần giao dịch. Với hướng X→Y, thứ tự cột đầu vào Statsmodels là [Y, X]. Hiệu chỉnh 12 p-value bằng Benjamini–Hochberg với FDR 0,05.",
        TIME_SETUP,
        """
        # hàng nguồn cung cấp thông tin dự báo cho cột đích
        granger_scores = time_series.run_granger(prices)
        """,
        "Chỉ vẽ mũi tên nếu p-value đã hiệu chỉnh nhỏ hơn 0,05. Không thử nhiều lag rồi lấy p-value nhỏ nhất. Quan hệ Granger biểu thị thông tin dự báo bổ sung trong mô hình tuyến tính với cấu hình đã chọn, không chứng minh nhân quả kinh tế. Không bác bỏ giả thuyết gốc cũng không chứng minh hai chuỗi độc lập.",
        """
        # in số hướng còn ý nghĩa sau hiệu chỉnh
        significant_count = int(granger_scores["reject_fdr"].sum())
        print(f"Significant directions after FDR correction: {significant_count}/12")
        """,
    )


# tạo các chương ảnh với cùng manifest và cách chia theo bệnh nhân
def create_image_notebooks():
    write_notebook(
        "image/01_eda.ipynb",
        "9. Khám phá ảnh X-quang",
        "Nguồn NIH ChestX-ray14 trên Kaggle. Chỉ lấy ảnh có duy nhất một nhãn trong sáu lớp đã chọn, sample ngẫu nhiên 7.000 ảnh với seed=42. Histogram được cộng trên toàn bộ pixel của toàn tập trước resize. KDE lấy mẫu có trọng số từ histogram này. pHash dùng DCT 32×32, 8×8 hệ số tần số thấp và khoảng cách Hamming ≤4. SHA-256 xác định file trùng tuyệt đối. Loại file trùng, giữ các ảnh gần trùng trong cùng nhóm với bệnh nhân khi chia train/test.",
        """
        # thống kê lần đầu sẽ đọc ảnh gốc và tự lưu cache
        import src.image as image_processing
        """,
        """
        # báo cáo toàn tập và vẽ ví dụ các cặp gần trùng để kiểm tra bằng mắt
        class_counts, duplicate_summary = image_processing.run_image_eda()
        """,
        "So với Cardiomegaly (96 ảnh), cả năm lớp còn lại có hơn hai lần số ảnh. Bốn lớp vượt ngưỡng 3 lần của đề là No Finding, Infiltration, Atelectasis và Effusion. Nodule có 240 ảnh, gấp 2,5 lần.\n\nCác cặp pHash gần nhau được gộp nhóm để tránh xuất hiện ở cả train và test. Ảnh mức xám có ba kênh RGB giống nhau nên các histogram trùng nhau. Nhãn NIH được trích từ báo cáo và có thể có nhiễu.",
    )
    write_notebook(
        "image/02_resizing.ipynb",
        "10. Kích thước và chất lượng ảnh",
        "Resize về 32×32, 64×64 và 128×128 bằng INTER_AREA. Đưa ảnh nhỏ trở lại đúng kích thước gốc bằng INTER_LINEAR trước khi đo. $PSNR=10\\log_{10}(255^2/MSE)$. SSIM dùng Gaussian 11×11, sigma=1,5, C1=(0,01×255)², C2=(0,03×255)². Đo chất lượng trên 180 ảnh lấy ngẫu nhiên theo tỉ lệ tự nhiên, lưu danh sách mẫu. Đây là giới hạn tính toán cho phép đo chất lượng, các thí nghiệm phân loại dùng toàn bộ ảnh đã scope.",
        IMAGE_SETUP,
        """
        # so sánh với ảnh gốc thay vì ảnh đã resize ở lần chạy trước
        resize_scores = image_processing.compare_resize(image_manifest)
        """,
        "SSIM tăng từ 0,8640 ở 32×32 lên 0,8886 ở 64×64 và 0,9135 ở 128×128. Dùng 64×64 cho phân tích chuẩn vì giữ nhiều chi tiết hơn 32×32 và chỉ có một phần tư số pixel của 128×128. Với mục tiêu tái tạo, 128×128 giữ nhiều chi tiết nhất trong ba cỡ đã thử. Quyết định cỡ cho phân loại cần xem riêng bảng ablation. Các số chất lượng được ước lượng trên 180 ảnh gốc.",
    )
    write_notebook(
        "image/03_color_space.ipynb",
        "11. Không gian màu",
        "So sánh Grayscale, RGB, HSV và LAB ở 64×64. Chuyển ảnh gốc mức xám thành RGB lặp ba kênh rồi đổi màu. Đưa hue của HSV về thang 0–255 giống các kênh còn lại. PCA được fit trên toàn tập cho phân tích mô tả, giữ 50 thành phần và báo tổng explained variance ratio. Không dùng phép PCA mô tả này làm đầu vào test của mô hình.",
        IMAGE_SETUP,
        """
        # không loại các kênh hằng số một cách ngầm định
        color_scores = image_processing.compare_color_spaces(image_manifest)
        """,
        "Grayscale, RGB và HSV đều giữ khoảng 90,64% phương sai với 50 thành phần. LAB giữ khoảng 90,35%. Grayscale giữ lượng phương sai tương đương với một phần ba số đặc trưng của RGB, trong khi HSV và LAB có nhiều kênh hằng. Với dữ liệu ảnh xám này, dùng grayscale tiết kiệm bộ nhớ. Bảng ablation đo riêng khả năng phân loại.",
    )
    write_notebook(
        "image/04_normalization.ipynb",
        "12. Chuẩn hóa và kiểm định KS",
        "So sánh min-max [0,1], min-max [−1,1], Z-score toàn tập train và Z-score theo kênh train. Min-max dùng miền 8-bit cố định 0–255. Z-score là $(x-\\mu_{train})/\\sigma_{train}$. Chọn cùng 30.000 vị trí pixel trước/sau để đo KS statistic và p-value. Không fit trung bình hoặc độ lệch chuẩn trên ảnh test.",
        IMAGE_SETUP,
        """
        # dùng RGB lặp kênh để trình bày rõ cách chuẩn hóa theo từng kênh
        normalization_scores = image_processing.compare_normalization(image_manifest)
        """,
        "KS trước/sau chủ yếu phản ánh phép đổi thang đo. Pixel có tương quan không gian và mẫu trước/sau có quan hệ nên giả định độc lập của p-value không hoàn toàn thỏa. P nhỏ không phải bằng chứng chất lượng mô hình tăng. Với RGB lặp kênh, global và per-channel Z-score gần như trùng nhau, không tạo kết quả khác biệt giả.",
    )
    write_notebook(
        "image/05_augmentation.ipynb",
        "13. Tăng cường dữ liệu",
        "Pipeline gồm đúng năm phép nhẹ: xoay ±7°, crop đối xứng tối đa khoảng 6%, nhiễu Gaussian sigma=3, đổi sáng ±10 và tương phản 0,9–1,1. Không lật ảnh để giữ định hướng giải phẫu. Tạo tối đa một bản augment cho mỗi ảnh train, không thay ảnh test. Để trực quan hóa, chọn 750 ảnh train, nối 750 bản gốc và 750 bản augment, PCA 50 thành phần rồi chạy chung một t-SNE.",
        IMAGE_SETUP,
        """
        # hai hình dùng cùng tọa độ t-SNE đã học từ tập nối
        augmentation_sample = image_processing.compare_augmentation(image_manifest)
        print(augmentation_sample.to_string())
        """,
        "t-SNE là công cụ trực quan hóa cục bộ, không dùng khoảng cách giữa hai phép chiếu độc lập để kết luận. Hai panel ở đây tách từ cùng một phép chiếu. Các biến đổi mô phỏng nhiễu/chênh lệch thu nhận ở mức nhỏ nhưng có thể ảnh hưởng dấu hiệu ảnh, nên vẫn cần kiểm tra hình ví dụ và kết quả ablation trên test gốc.",
    )
    write_notebook(
        "image/06_ablation_study.ipynb",
        "14. Ablation Study",
        "**Đối chứng chính.** Giữ Logistic Regression (`C=1`, `lbfgs`) và danh sách bệnh nhân train/test cố định. Baseline dùng ảnh xám 64×64 và chia pixel cho 255. Nhánh Min-Max [0, 1] vì thế trùng baseline. Các nhánh còn lại lần lượt đổi kích thước, màu, chuẩn hóa hoặc augmentation. Balanced accuracy là trung bình recall của sáu lớp.\n\n**Đối chứng nâng cao.** Thay 4.096 pixel bằng 50 tọa độ PCA hoặc sáu mật độ cạnh Sobel, Prewitt và Canny. PCA chỉ fit trên train. HOG và đặc trưng độ sáng 16×16 được so sánh trong thí nghiệm riêng, chọn bằng ba fold validation theo nhóm bệnh nhân.",
        IMAGE_SETUP,
        """
        # dùng model công khai đã train nếu có, chỉ train lại khi retrain=True
        ablation_scores = image_processing.run_ablation(image_manifest, retrain=False)
        advanced_scores = image_processing.compare_advanced_ablation(image_manifest, ablation_scores.loc["baseline"])
        """,
        "Ở cỡ 32×32, recall No Finding tăng từ 89,19% lên 97,63% so với baseline 64×64, còn recall Infiltration giảm từ 5,13% xuống 1,28%. Mỗi dự đoán đúng thêm của lớp Cardiomegaly tương ứng 5,88 điểm phần trăm recall vì lớp chỉ có 17 ảnh test.\n\nPCA giảm còn 50 đặc trưng và F1-macro giảm từ 0,1725 xuống 0,1417. Sáu mật độ cạnh cho điểm bằng mốc lớp đa số. Các phương pháp giảm chiều có thể mất tín hiệu cần thiết cho lớp hiếm. Khi giữ C cố định, phép đổi thang hoặc nén đặc trưng cũng có thể làm thay đổi hiệu ứng regularization.",
        """
        # đối chiếu từng cấu hình với baseline và chỉ xếp hạng cấu hình đã hội tụ
        if not ablation_scores.loc["baseline", "converged"]:
            print("The baseline did not converge. Deltas are descriptive and do not establish preprocessing benefits.")
        metric_columns = ["accuracy", "f1_macro", "balanced_accuracy"]
        metric_changes = ablation_scores[metric_columns] - ablation_scores.loc["baseline", metric_columns]
        print("Metric changes relative to baseline:")
        print(metric_changes.to_string())
        print("Non-converged configurations:")
        print(ablation_scores.index[~ablation_scores["converged"]].tolist())

        # đánh giá model đã chọn qua validation, tách khỏi các đối chứng
        from src.image_validation import run_validated_classifier
        validated_scores = run_validated_classifier(image_manifest)
        """,
    )
    write_notebook(
        "image/07_pca.ipynb",
        "15. PCA và trực quan hóa đặc trưng ảnh",
        "PCA trên toàn bộ ảnh đã scope sau loại file trùng, grayscale 64×64, pixel chia 255. Phân rã đầy đủ ma trận hiệp phương sai để giữ mọi thành phần và xác định số chiều cần cho 90%, 95%, 99% phương sai với ít bộ nhớ hơn SVD trực tiếp. Scree plot trình bày 100 thành phần đầu, đường phương sai tích lũy trình bày đầy đủ. PCA 2D dùng toàn tập, t-SNE dùng mẫu tối đa 1.500 ảnh với seed cố định và 50 tọa độ PCA đầu.",
        IMAGE_SETUP,
        """
        # PCA chỉ dùng mô tả dữ liệu, không đưa đặc trưng fit toàn tập vào phân loại
        pca_thresholds = image_processing.run_image_pca(image_manifest)
        """,
        "PCA tối đa hóa phương sai chung, có thể chủ yếu mô tả độ sáng, hình dạng ngực và khác biệt thu nhận. Cụm theo nhãn không tách rõ không có nghĩa ảnh không có thông tin bệnh lý. t-SNE làm biến dạng khoảng cách toàn cục và phụ thuộc tham số, nên dùng hình để khảo sát thay vì coi là điểm số phân loại. Tập PCA gồm cả train/test chỉ trong EDA mô tả.",
    )
    write_notebook(
        "image/08_edge_detection.ipynb",
        "16. Phát hiện cạnh và ANOVA",
        "Sobel và Prewitt dùng độ lớn gradient chuẩn hóa theo cực đại mỗi ảnh, thử ngưỡng 0,15 và 0,30. Canny thử (50,100), (100,200) trên ảnh 8-bit 64×64. Cấu hình cố định trước khi đánh giá. Edge Density bằng số pixel cạnh chia tổng số pixel. ANOVA một chiều kiểm tra giả thuyết trung bình mật độ cạnh bằng nhau giữa sáu lớp.",
        IMAGE_SETUP,
        """
        # tính trên toàn bộ ảnh đã scope với cùng kích thước
        edge_scores = image_processing.compare_edges(image_manifest)
        """,
        "ANOVA phát hiện chênh lệch trung bình ở cả sáu cấu hình, nhưng ngay cả Canny (50,100) cũng chỉ có khoảng 1,54% phương sai mật độ cạnh gắn với lớp theo $\\eta^2$. Mật độ cạnh đơn lẻ có khả năng tách lớp yếu, phù hợp với độ chồng lấn của các boxplot. Nhiều ảnh cùng bệnh nhân và sáu phép thử khiến p-value chỉ mang tính khám phá. Cạnh cũng có thể phản ánh tư thế và cách thu nhận.",
    )


# chạy tạo lại notebook khi cần sửa nội dung chương
if __name__ == "__main__":
    create_time_series_notebooks()
    create_image_notebooks()
    print("Created 16 independent analysis notebooks.")

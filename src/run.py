import argparse
import os


# giới hạn luồng trước khi nạp thư viện tính toán
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ["MPLBACKEND"] = "Agg"

from src.common import ROOT, create_directories, save_environment
from src.data_loader import load_prices
from src import time_series
from src import image as image_processing
from src.image_validation import run_validated_classifier


# chạy toàn bộ phân tích chuỗi thời gian và dự báo
def run_time_series(retrain=False):
    prices = load_prices()
    series = prices["V"]
    time_series.run_eda(prices)
    time_series.compare_interpolation(series)
    time_series.compare_stationarity(series)
    time_series.compare_decomposition(series)
    features = time_series.calendar_rolling_features(series)
    features.to_csv(ROOT / "data/processed/calendar_rolling_features.csv")
    time_series.compare_anomalies(series, prices)
    time_series.run_forecast(series, retrain=retrain)
    time_series.run_granger(prices)


# chạy toàn bộ phân tích ảnh và các đối chứng tiền xử lý
def run_images(retrain=False):
    image_processing.run_image_eda()
    manifest = image_processing.prepare_images()
    image_processing.compare_resize(manifest)
    image_processing.compare_color_spaces(manifest)
    image_processing.compare_normalization(manifest)
    image_processing.compare_augmentation(manifest)
    ablation_scores = image_processing.run_ablation(manifest, retrain=retrain)
    image_processing.compare_advanced_ablation(manifest, ablation_scores.loc["baseline"])
    run_validated_classifier(manifest, retrain=retrain)
    image_processing.run_image_pca(manifest)
    image_processing.compare_edges(manifest)


# chọn phần cần chạy từ dòng lệnh và dừng ngay khi có lỗi
def main():
    parser = argparse.ArgumentParser(description="Run the reproducible preprocessing experiments.")
    parser.add_argument("--part", choices=["all", "time-series", "image", "train"], default="all")
    parser.add_argument(
        "--retrain", action="store_true", help="Train models again instead of loading saved models."
    )
    arguments = parser.parse_args()
    create_directories()
    save_environment()
    if arguments.part in ["all", "time-series"]:
        run_time_series(arguments.retrain)
    if arguments.part in ["all", "image"]:
        run_images(arguments.retrain)
    if arguments.part == "train":
        prices = load_prices()
        time_series.run_forecast(prices["V"], retrain=arguments.retrain)
        manifest = image_processing.prepare_images()
        image_processing.run_ablation(manifest, retrain=arguments.retrain)
        run_validated_classifier(manifest, retrain=arguments.retrain)
    print("All requested experiments completed successfully.")


if __name__ == "__main__":
    main()

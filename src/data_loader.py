import json
import subprocess
import sys
import zipfile

import pandas as pd

from src.common import ROOT, create_directories, file_sha256


# chạy Kaggle CLI bằng đúng môi trường Python hiện tại
def run_kaggle(arguments):
    command = [sys.executable, "-X", "utf8", "-m", "kaggle"] + arguments
    subprocess.run(command, check=True)


# giải nén gói của repo và chặn tên file đi ra ngoài thư mục đích
def extract_bundle(archive_path):
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (ROOT / member.filename).resolve()
            if not target.is_relative_to(ROOT):
                raise ValueError("The archive contains an invalid file path.")
        archive.extractall(ROOT)


# tự tải gói dữ liệu gốc đã chọn từ đầu ra notebook Kaggle công khai
def ensure_data():
    create_directories()
    metadata_path = ROOT / "data/raw/nih/metadata.csv"
    prices_path = ROOT / "data/raw/nyse/prices-split-adjusted.csv"
    if metadata_path.exists() and prices_path.exists():
        metadata = pd.read_csv(metadata_path)
        image_directory = ROOT / "data/raw/nih/images"
        all_images_exist = True
        for name in metadata["Image Index"]:
            if not (image_directory / name).is_file():
                all_images_exist = False
                break
        if all_images_exist:
            return
    bundle_directory = ROOT / "data/downloads"
    bundle_directory.mkdir(parents=True, exist_ok=True)
    registry = json.loads((ROOT / "artifacts.json").read_text(encoding="utf-8"))
    run_kaggle(
        [
            "kernels",
            "output",
            registry["data"]["kernel"],
            "-p",
            str(bundle_directory),
            "--file-pattern",
            r"^data_part_\d+\.zip$",
            "--page-size",
            "200",
            "-q",
        ]
    )
    # giữ log tải Kaggle tách khỏi các gói dữ liệu
    log_directory = ROOT / "logs" / "kaggle" / "data_download"
    for log_path in bundle_directory.glob("*.log"):
        log_directory.mkdir(parents=True, exist_ok=True)
        log_path.replace(log_directory / log_path.name)
    archive_paths = sorted(bundle_directory.glob("data_part_*.zip"))
    if len(archive_paths) != 14:
        raise FileNotFoundError("Expected 14 data parts from the public Kaggle notebook.")
    for archive_path in archive_paths:
        # đối chiếu gói tải về với phiên bản đã kiểm thử trước khi giải nén
        expected_hash = registry["data"]["sha256"][archive_path.name]
        if file_sha256(archive_path) != expected_hash:
            raise ValueError(f"The data part failed its SHA-256 check: {archive_path.name}")
        extract_bundle(archive_path)
    print("Data is ready.")


# tải riêng bảng giá nhỏ để phần chuỗi thời gian không cần chờ ảnh
def ensure_prices():
    create_directories()
    directory = ROOT / "data/raw/nyse"
    prices_path = directory / "prices-split-adjusted.csv"
    if prices_path.exists():
        return
    directory.mkdir(parents=True, exist_ok=True)
    run_kaggle(
        [
            "datasets",
            "download",
            "dgawlik/nyse",
            "-f",
            "prices-split-adjusted.csv",
            "-p",
            str(directory),
            "-q",
        ]
    )
    archive_path = directory / "prices-split-adjusted.csv.zip"
    with zipfile.ZipFile(archive_path) as archive:
        with archive.open("prices-split-adjusted.csv") as source:
            prices_path.write_bytes(source.read())


# đọc bốn mã cổ phiếu theo phiên giao dịch và kiểm tra độ dài chuỗi
def load_prices():
    ensure_prices()
    prices_path = ROOT / "data/raw/nyse/prices-split-adjusted.csv"
    prices = pd.read_csv(prices_path, usecols=["date", "symbol", "close"])
    prices["date"] = pd.to_datetime(prices["date"])
    selected = prices[prices["symbol"].isin(["V", "MA", "AXP", "JPM"])]
    if selected.duplicated(["date", "symbol"]).any():
        raise ValueError("Duplicate trading sessions were found.")
    table = selected.pivot(index="date", columns="symbol", values="close").sort_index()
    if table.isna().any().any() or (table <= 0).any().any():
        raise ValueError("Prices must be observed and positive for all four stocks.")
    if (table.index.max() - table.index.min()).days < 730:
        raise ValueError("The time series must cover at least two years.")
    return table


# đọc metadata một nhãn và gắn đường dẫn ảnh gốc
def load_image_metadata():
    ensure_data()
    metadata = pd.read_csv(ROOT / "data/raw/nih/metadata.csv")
    metadata = metadata.rename(
        columns={
            "Image Index": "image",
            "Finding Labels": "label",
            "Patient ID": "patient",
        }
    )
    paths = []
    for name in metadata["image"]:
        paths.append(str(ROOT / "data/raw/nih/images" / name))
    metadata["path"] = paths
    if len(metadata) < 5000 or metadata["label"].nunique() < 5:
        raise ValueError("At least 5000 images and five classes are required.")
    return metadata

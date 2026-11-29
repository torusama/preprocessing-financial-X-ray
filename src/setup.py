import argparse
import json
import shutil

from src.common import ROOT, file_sha256, save_environment
from src.data_loader import ensure_data, extract_bundle, run_kaggle


# tải mô hình công khai và kiểm tra mã băm trước khi giải nén
def download_models():
    registry = json.loads((ROOT / "artifacts.json").read_text(encoding="utf-8"))
    model_registry = registry["models"]
    if not model_registry["sha256"]:
        raise RuntimeError("The public trained model bundle has not been published yet.")
    version = model_registry.get("version", 1)
    directory = ROOT / "data/downloads/models" / f"version_{version}"
    directory.mkdir(parents=True, exist_ok=True)
    archive_path = directory / "models_bundle.bin"
    if not archive_path.exists():
        run_kaggle(
            [
                "datasets",
                "download",
                f"{model_registry['dataset']}/{version}",
                "-f",
                "models_bundle.bin",
                "-p",
                str(directory),
                "--unzip",
            ]
        )
    if file_sha256(archive_path) != model_registry["sha256"]:
        raise ValueError("The downloaded model bundle failed its SHA-256 check.")
    extract_bundle(archive_path)
    # giữ thông tin máy train trước khi ghi môi trường chạy báo cáo hiện tại
    shutil.copyfile(ROOT / "results/environment.json", ROOT / "results/training_environment.json")
    save_environment()
    print("Public trained models are ready.")


# chuẩn bị dữ liệu và mô hình bằng một lệnh duy nhất
def main():
    parser = argparse.ArgumentParser(description="Download project data and trained models.")
    parser.add_argument(
        "--data-only", action="store_true", help="Download data without trained models."
    )
    arguments = parser.parse_args()
    ensure_data()
    if not arguments.data_only:
        download_models()


if __name__ == "__main__":
    main()

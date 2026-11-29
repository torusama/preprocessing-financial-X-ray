from pathlib import Path
import argparse
import json
import shutil
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import file_sha256, save_json, save_environment
from src.data_loader import extract_bundle, run_kaggle


# tải kết quả job Kaggle, kiểm tra mã băm và tùy chọn công khai dataset model
def main():
    parser = argparse.ArgumentParser(description="Download the finished Kaggle training job.")
    parser.add_argument(
        "--publish", action="store_true", help="Create the public trained model dataset."
    )
    parser.add_argument(
        "--publish-version", type=int, help="Publish a new version of the existing dataset."
    )
    parser.add_argument("--kernel", help="Download a specific Kaggle training version.")
    arguments = parser.parse_args()
    registry = json.loads((ROOT / "artifacts.json").read_text(encoding="utf-8"))
    kernel = arguments.kernel or registry["training"]["kernel"]
    directory = ROOT / "artifacts/training_output" / kernel.replace("/", "_")
    run_kaggle(
        [
            "kernels",
            "output",
            kernel,
            "-p",
            str(directory),
            "--file-pattern",
            r"^(models_bundle\.(zip|bin)|artifacts\.json)$",
            "--page-size",
            "200",
            "-q",
        ]
    )
    # chuyển log Kaggle ra khỏi thư mục lưu gói model
    log_directory = ROOT / "logs" / "kaggle" / directory.name
    for log_path in directory.glob("*.log"):
        log_directory.mkdir(parents=True, exist_ok=True)
        shutil.move(log_path, log_directory / log_path.name)
    registry_path = directory / "artifacts.json"
    if not registry_path.exists():
        raise FileNotFoundError("The training job has not produced its final artifacts yet.")
    trained_registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if arguments.publish and arguments.publish_version is not None:
        parser.error("Choose either --publish or --publish-version.")
    bundle_paths = list(directory.glob("models_bundle.*"))
    if len(bundle_paths) != 1:
        raise ValueError("Expected exactly one complete trained model bundle.")
    bundle_path = bundle_paths[0]
    if file_sha256(bundle_path) != trained_registry["models"]["sha256"]:
        raise ValueError("The training output failed its SHA-256 check.")
    extract_bundle(bundle_path)
    shutil.copyfile(ROOT / "results/environment.json", ROOT / "results/training_environment.json")
    save_environment()
    registry["models"] = trained_registry["models"]
    registry["training"]["kernel"] = kernel
    upload_directory = ROOT / "artifacts/model_upload"
    upload_directory.mkdir(parents=True, exist_ok=True)
    # đuôi bin tránh việc Kaggle tự giải nén khi tạo dataset
    shutil.copyfile(bundle_path, upload_directory / "models_bundle.bin")
    metadata = {
        "title": "Preprocessing Financial Xray Trained Models",
        "id": registry["models"]["dataset"],
        "licenses": [{"name": "CC0-1.0"}],
        "description": "Models trained on Kaggle for the preprocessing course project. Includes Random Forest, grouped validation for a Logistic Regression classifier, controlled ablation, patient split and evaluation metrics. Source: NYSE and NIH Chest X-rays. Student: Vo Tan An, 24127318.",
    }
    save_json(metadata, upload_directory / "dataset-metadata.json")
    print("Downloaded and verified all trained models.")
    if arguments.publish:
        run_kaggle(["datasets", "create", "-p", str(upload_directory), "--public"])
        registry["models"]["version"] = 1
        print(f"Published trained models: {registry['models']['url']}")
    if arguments.publish_version is not None:
        run_kaggle(
            [
                "datasets",
                "version",
                "-p",
                str(upload_directory),
                "-m",
                "Update controlled ablation and validation models",
            ]
        )
        registry["models"]["version"] = arguments.publish_version
        print(f"Published model dataset version: {arguments.publish_version}")
    if arguments.publish or arguments.publish_version is not None:
        save_json(registry, ROOT / "artifacts.json")


if __name__ == "__main__":
    main()

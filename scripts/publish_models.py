from pathlib import Path
import argparse
import json
import subprocess
import sys
import zipfile


# thêm thư mục gốc để chạy file trực tiếp từ scripts
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import file_sha256, save_json


# đóng gói các mô hình thật cùng kết quả và manifest để công khai trên Kaggle
def main():
    parser = argparse.ArgumentParser(
        description="Package and publish trained project models on Kaggle."
    )
    parser.add_argument(
        "--publish", action="store_true", help="Create the public Kaggle dataset after packaging."
    )
    arguments = parser.parse_args()
    required_names = [
        "random_forest",
        "random_forest_change",
        "baseline",
        "resize_32",
        "resize_128",
        "color_rgb",
        "color_hsv",
        "color_lab",
        "norm_minmax_01",
        "norm_minmax_11",
        "norm_global_zscore",
        "norm_channel_zscore",
        "augmentation",
        "validated_image_classifier",
    ]
    for name in required_names:
        if not (ROOT / "models" / f"{name}.pkl.gz").exists():
            raise FileNotFoundError(f"Train the missing model before publishing: {name}")
    directory = ROOT / "artifacts/model_upload"
    directory.mkdir(parents=True, exist_ok=True)
    # đuôi bin giữ nguyên gói nén khi Kaggle tạo dataset thay vì tự bung ZIP
    archive_path = directory / "models_bundle.bin"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for model_path in sorted((ROOT / "models").glob("*.pkl.gz")):
            archive.write(model_path, model_path.relative_to(ROOT).as_posix())
        for relative_path in [
            "data/processed/image_manifest.csv",
            "results/environment.json",
            "results/forecast_config.json",
            "results/metrics/image_ablation.csv",
            "results/metrics/image_validation_candidates.csv",
            "results/metrics/image_validated_test.csv",
            "results/metrics/image_validated_by_class.csv",
            "results/metrics/ts_forecast.csv",
            "results/metrics/ts_forecast_validation.csv",
        ]:
            path = ROOT / relative_path
            if not path.exists():
                raise FileNotFoundError(f"The reproducibility file is missing: {relative_path}")
            archive.write(path, relative_path)
    registry_path = ROOT / "artifacts.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    registry["models"]["sha256"] = file_sha256(archive_path)
    registry["models"]["files"] = required_names
    save_json(registry, registry_path)
    metadata = {
        "title": "Preprocessing Financial Xray Trained Models",
        "id": registry["models"]["dataset"],
        "licenses": [{"name": "CC0-1.0"}],
        "description": "Random Forest and Logistic Regression models for a preprocessing course project. Includes preprocessing parameters, fixed patient splits, library versions and evaluation metrics. Data sources: dgawlik/nyse and nih-chest-xrays/data. Not intended for investment or medical decisions.",
    }
    save_json(metadata, directory / "dataset-metadata.json")
    print(f"Model bundle SHA-256: {registry['models']['sha256']}")
    if arguments.publish:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "kaggle",
                "datasets",
                "create",
                "-p",
                str(directory),
                "--public",
            ],
            check=True,
        )
        print(f"Published models: {registry['models']['url']}")
    else:
        print("Model bundle is ready. Add --publish to create the public dataset.")


if __name__ == "__main__":
    main()

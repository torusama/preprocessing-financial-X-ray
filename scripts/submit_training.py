from pathlib import Path
import argparse
import json
import subprocess
import sys
import time
import zipfile


ROOT = Path(__file__).resolve().parents[1]


# tạo dataset mã nguồn và gửi job train lên Kaggle bằng CLI đã đăng nhập
def main():
    parser = argparse.ArgumentParser(description="Submit the training job to Kaggle.")
    parser.add_argument(
        "--update", action="store_true", help="Create a new source dataset version."
    )
    parser.add_argument(
        "--source-only",
        action="store_true",
        help="Update source without starting another training job.",
    )
    arguments = parser.parse_args()
    upload_directory = ROOT / "artifacts/source_upload"
    upload_directory.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        upload_directory / "project_source.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for path in sorted((ROOT / "src").glob("*.py")):
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.write(ROOT / "artifacts.json", "artifacts.json")
        archive.write(ROOT / "requirements-kaggle.txt", "requirements-kaggle.txt")
        archive.write(ROOT / "scripts/publish_models.py", "scripts/publish_models.py")
        # cache thống kê đã tính từ ảnh gốc, không đưa ảnh gốc hoặc token vào source
        for name in [
            "image_statistics.csv",
            "pixel_histogram.npy",
            "near_duplicate_pairs.csv",
            "image_manifest.csv",
        ]:
            path = ROOT / "data/processed" / name
            if path.exists():
                archive.write(path, f"data/processed/{name}")
    metadata = {
        "title": "Preprocessing Financial Xray Source",
        "id": "vtan2405/preprocessing-financial-xray-source",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (upload_directory / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    if arguments.update:
        upload_command = [
            "datasets",
            "version",
            "-p",
            str(upload_directory),
            "-m",
            "Update training source",
        ]
    else:
        upload_command = ["datasets", "create", "-p", str(upload_directory), "--public"]
    subprocess.run([sys.executable, "-X", "utf8", "-m", "kaggle"] + upload_command, check=True)
    if arguments.source_only:
        print("Uploaded source without starting another training job.")
        return
    # chờ nguồn mới sẵn sàng trước khi Kaggle chụp phiên bản đầu vào của job
    for attempt in range(60):
        status = subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                "-m",
                "kaggle",
                "datasets",
                "status",
                "vtan2405/preprocessing-financial-xray-source",
                "--format",
                "json",
            ],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if json.loads(status.stdout)["status"] == "ready":
            break
        time.sleep(5)
    else:
        raise TimeoutError(
            "The source dataset is not ready. Retry after Kaggle finishes processing."
        )
    subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "kaggle",
            "kernels",
            "push",
            "-p",
            str(ROOT / "kaggle/train"),
        ],
        check=True,
    )
    print("Submitted the Kaggle training job.")


if __name__ == "__main__":
    main()

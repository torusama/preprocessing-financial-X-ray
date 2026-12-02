import argparse
import json
from math import isclose
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.common import file_sha256, save_json
from src.data_loader import run_kaggle


# đối chiếu bảng test, support từng lớp và phiên bản phép chia trước khi xác nhận
def verify_results(output, registry, kernel):
    summary = json.loads((output / "accuracy_summary.json").read_text(encoding="utf-8"))
    pinned_run = kernel == registry["accuracy"]["kernel"]
    expected_split = registry["accuracy"]["split_bundle_sha256"] if pinned_run else registry["models"]["sha256"]
    if summary["split_bundle_sha256"] != expected_split:
        raise ValueError("The accuracy run uses a different split bundle.")
    test = pd.read_csv(output / "accuracy_test.csv").set_index("model")
    by_class = pd.read_csv(output / "accuracy_by_class.csv", index_col=0).loc[summary["classes"]]
    selected = test.loc[summary["selected"]["model"]]
    expected_scores = {
        "accuracy": (by_class["recall"] * by_class["support"]).sum() / summary["test_count"],
        "f1_macro": by_class["f1-score"].mean(),
        "balanced_accuracy": by_class["recall"].mean(),
    }
    for metric, score in expected_scores.items():
        if not (isclose(summary["test"][metric], score) and isclose(selected[metric], score)):
            raise ValueError(f"The Kaggle artifacts disagree on test {metric}.")
    if summary["test_count"] != 1423 or by_class["support"].sum() != summary["test_count"]:
        raise ValueError("The Kaggle artifacts do not match the 1423-image fixed test.")
    if summary["target_met"] != (summary["test"]["accuracy"] >= 0.8):
        raise ValueError("The reported target status disagrees with the test accuracy.")
    model_sha256 = file_sha256(output / "accuracy_model.pt")
    if pinned_run and model_sha256 != registry["accuracy"]["model_sha256"]:
        raise ValueError("The downloaded checkpoint failed its SHA-256 check.")
    summary.update(kernel=kernel, model_sha256=model_sha256)
    return summary


# tải gói thử nghiệm GPU theo phiên bản và giữ log Kaggle trong thư mục log chung
def main():
    registry = json.loads((ROOT / "artifacts.json").read_text(encoding="utf-8"))
    kernel_name, default_version = registry["accuracy"]["kernel"].rsplit("/", 1)
    parser = argparse.ArgumentParser(description="Download the evaluated Kaggle GPU model.")
    parser.add_argument("--version", type=int, default=int(default_version))
    arguments = parser.parse_args()
    kernel = f"{kernel_name}/{arguments.version}"
    output = ROOT / "artifacts" / "accuracy" / f"version_{arguments.version}"
    output.mkdir(parents=True, exist_ok=True)
    run_kaggle([
        "kernels", "output", kernel, "-p", str(output),
        "--file-pattern", r"^accuracy_(model\.pt|summary\.json|history\.csv|validation\.csv|test\.csv|by_class\.csv)$",
        "--page-size", "200", "-q",
    ])
    logs = ROOT / "logs" / "kaggle" / f"accuracy_{arguments.version}"
    for log in output.glob("*.log"):
        logs.mkdir(parents=True, exist_ok=True)
        log.replace(logs / log.name)
    summary = verify_results(output, registry, kernel)
    save_json(summary, output / "verified_summary.json")
    print(f"Fixed test accuracy: {summary['test']['accuracy']:.2%}")
    print(f"Macro F1: {summary['test']['f1_macro']:.4f}")
    print(f"Balanced accuracy: {summary['test']['balanced_accuracy']:.2%}")
    print(f"80% target met: {summary['target_met']}")
    print(f"Model SHA-256: {summary['model_sha256']}")


if __name__ == "__main__":
    main()

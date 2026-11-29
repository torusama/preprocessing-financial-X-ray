from pathlib import Path
import gzip
import hashlib
import importlib.metadata
import json
import pickle
import platform
import sys

import matplotlib.pyplot as plt


# xác định thư mục gốc từ vị trí của file mã nguồn
ROOT = Path(__file__).resolve().parents[1]
SEED = 42


# tạo các thư mục chứa dữ liệu, mô hình và kết quả
def create_directories():
    for directory in ["data/raw", "data/processed", "models", "results/metrics", "results/figures"]:
        (ROOT / directory).mkdir(parents=True, exist_ok=True)


# tính mã kiểm tra để nhận biết file có thay đổi hay không
def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        while True:
            block = file.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


# lưu bảng kết quả và in các giá trị để kiểm tra trong notebook
def save_table(table, name):
    create_directories()
    table.to_csv(ROOT / "results/metrics" / f"{name}.csv", index=True)
    print(table.to_string())
    return table


# lưu hình hiện tại trước khi hiển thị trong notebook
def save_figure(name):
    create_directories()
    plt.tight_layout()
    plt.savefig(ROOT / "results/figures" / f"{name}.png", dpi=130, bbox_inches="tight")
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close("all")


# nén và lưu mô hình cùng tham số tiền xử lý đã học
def save_model(model, name):
    create_directories()
    with gzip.open(ROOT / "models" / f"{name}.pkl.gz", "wb") as file:
        pickle.dump(model, file, protocol=pickle.HIGHEST_PROTOCOL)


# đọc mô hình đã train của chính repo sau bước tải và kiểm tra mã băm
def load_model(name):
    path = ROOT / "models" / f"{name}.pkl.gz"
    with gzip.open(path, "rb") as file:
        return pickle.load(file)


# lưu cấu hình thí nghiệm dưới dạng JSON dễ đọc
def save_json(content, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")


# lưu phiên bản thư viện của môi trường đang chạy báo cáo hoặc train
def save_environment():
    libraries = [
        "numpy", "pandas", "matplotlib", "seaborn", "scipy", "statsmodels",
        "scikit-learn", "opencv-python", "Pillow", "holidays", "kaggle", "jupyter-book",
    ]
    versions = {}
    for library in libraries:
        try:
            versions[library] = importlib.metadata.version(library)
        except importlib.metadata.PackageNotFoundError:
            versions[library] = "not installed in this runtime"
    save_json(
        {"python": sys.version, "platform": platform.platform(), "libraries": versions},
        ROOT / "results/environment.json",
    )

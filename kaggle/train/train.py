from pathlib import Path
import os
import shutil
import subprocess
import sys
import zipfile


# dùng CPU cho scikit-learn vì hai mô hình trong đề không hỗ trợ GPU
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["MPLBACKEND"] = "Agg"

# dựng bản mã nguồn từ dataset được gửi kèm job
input_directory = Path("/kaggle/input")
project_directory = Path("/kaggle/working/project")
project_directory.mkdir(parents=True, exist_ok=True)
source_requirements = next(input_directory.rglob("requirements-kaggle.txt"))
shutil.copytree(source_requirements.parent, project_directory, dirs_exist_ok=True)

# gắn dữ liệu từ output version cố định của notebook chuẩn bị dữ liệu
data_parts = sorted(input_directory.rglob("data_part_*.zip"))
if len(data_parts) != 14:
    raise FileNotFoundError("The training job requires all 14 data parts.")
for part_path in data_parts:
    with zipfile.ZipFile(part_path) as archive:
        archive.extractall(project_directory)

# khóa phiên bản runtime giống máy chạy báo cáo trước khi mở tiến trình train
subprocess.run(
    [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "-r",
        str(project_directory / "requirements-kaggle.txt"),
    ],
    check=True,
)

# train toàn bộ mô hình trên Kaggle và xuất model, tham số, bảng kết quả
subprocess.run(
    [sys.executable, "-u", "-m", "src.run", "--part", "train", "--retrain"],
    cwd=project_directory,
    check=True,
)
subprocess.run([sys.executable, "scripts/publish_models.py"], cwd=project_directory, check=True)
bundle_path = next((project_directory / "artifacts/model_upload").glob("models_bundle.*"))
(Path("/kaggle/working") / bundle_path.name).write_bytes(bundle_path.read_bytes())
(Path("/kaggle/working") / "artifacts.json").write_bytes(
    (project_directory / "artifacts.json").read_bytes()
)
# chỉ giữ gói model ở output, không xuất lại hàng nghìn ảnh gốc đã gắn vào job
if project_directory.resolve().parent != Path("/kaggle/working").resolve():
    raise ValueError("The temporary project directory is outside the Kaggle working directory.")
shutil.rmtree(project_directory)
print("Kaggle training completed and the model bundle is ready.")

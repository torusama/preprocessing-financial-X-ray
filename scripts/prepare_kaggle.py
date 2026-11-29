from pathlib import Path
import json
import zipfile

import pandas as pd


# chọn ảnh một nhãn theo tỉ lệ lớp và đóng gói dữ liệu gốc trên Kaggle
input_directory = Path("/kaggle/input")
output_directory = Path("/kaggle/working")
metadata_path = next(input_directory.rglob("Data_Entry_2017.csv"))
prices_path = next(input_directory.rglob("prices-split-adjusted.csv"))
metadata = pd.read_csv(metadata_path)
labels = ["No Finding", "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Nodule"]
eligible = metadata[metadata["Finding Labels"].isin(labels)].copy()
selected = eligible.sample(n=7000, random_state=42)
selected = selected.sort_values("Image Index").reset_index(drop=True)
counts = selected["Finding Labels"].value_counts()
if len(counts) != 6 or counts.min() < 10:
    raise ValueError("The selected sample must contain all six classes.")

# tra đường dẫn ảnh một lần thay vì tìm lại cho từng ảnh
image_paths = {}
selected_names = set(selected["Image Index"])
for image_path in metadata_path.parent.rglob("*.png"):
    if image_path.name in selected_names:
        image_paths[image_path.name] = image_path
if len(image_paths) != len(selected):
    raise FileNotFoundError("Some selected images are missing from the source dataset.")

# chia gói nhỏ để dễ tải tiếp khi mạng gián đoạn, vẫn giữ nguyên ảnh gốc
for start in range(0, len(selected), 500):
    part_number = start // 500
    bundle_path = output_directory / f"data_part_{part_number:02d}.zip"
    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_STORED) as archive:
        if start == 0:
            archive.write(prices_path, "data/raw/nyse/prices-split-adjusted.csv")
            archive.writestr("data/raw/nih/metadata.csv", selected.to_csv(index=False))
        for image_name in selected.iloc[start : start + 500]["Image Index"]:
            archive.write(image_paths[image_name], f"data/raw/nih/images/{image_name}")

manifest = {
    "seed": 42,
    "image_count": len(selected),
    "class_counts": counts.to_dict(),
    "sources": ["dgawlik/nyse", "nih-chest-xrays/data"],
    "selection": "simple random sample of single-label records from six classes",
    "original_images": True,
}
manifest_path = output_directory / "data_manifest.json"
manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(json.dumps(manifest, indent=2))
print("Saved 14 data parts with original images.")

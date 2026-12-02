from pathlib import Path
import hashlib
import io
import json
import os
import random
import zipfile

os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import pandas as pd
import torch
from PIL import Image
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models
from torchvision.transforms import v2


SEED = 42
IMAGE_SIZE = 224
EPOCHS = 14
EXPECTED_SPLIT_BUNDLE = "8c50f1eabe8fe43a0ba7dbea85669d6daa648cf9f7fe68673930b5e8d4afe311"
PRETRAINED_REPO = "itsomk/chexpert-densenet121"
PRETRAINED_REVISION = "81be45e4d43011e8f50e17d002190c76cb069edd"
OUTPUT = Path("/kaggle/working")


# đọc phép chia cố định từ gói model và giữ nguyên thứ tự ảnh trong manifest
def read_manifest(input_directory):
    bundle_path = next(input_directory.rglob("models_bundle.bin"))
    bundle_hash = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    if bundle_hash != EXPECTED_SPLIT_BUNDLE:
        raise ValueError("The fixed split bundle does not match the published version.")
    with zipfile.ZipFile(bundle_path) as bundle:
        manifest = pd.read_csv(bundle.open("data/processed/image_manifest.csv"))
    return manifest


# nạp riêng ảnh cần dùng từ các phần ZIP và thu nhỏ một lần trước khi train
def read_images(input_directory, manifest):
    image_positions = {name: position for position, name in enumerate(manifest["image"])}
    images = np.empty((len(manifest), 1, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    loaded = set()
    for part in sorted(input_directory.rglob("data_part_*.zip")):
        with zipfile.ZipFile(part) as archive:
            for member in archive.namelist():
                name = Path(member).name
                if name in image_positions:
                    with Image.open(io.BytesIO(archive.read(member))) as original:
                        gray = original.convert("L").resize(
                            (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
                        )
                        images[image_positions[name], 0] = np.asarray(gray)
                    loaded.add(name)
        print(f"Loaded {len(loaded)} of {len(manifest)} images.", flush=True)
    if len(loaded) != len(manifest):
        raise ValueError("The data archives do not contain the full image split.")
    return torch.from_numpy(images)


# chia validation bên trong train theo cùng nhóm bệnh nhân và ảnh gần trùng
def split_positions(manifest, labels):
    published_train = np.flatnonzero(manifest["split"].eq("train"))
    test = np.flatnonzero(manifest["split"].eq("test"))
    groups = manifest["group"].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_fold, validation_fold = next(
        splitter.split(published_train, labels[published_train], groups[published_train])
    )
    train = published_train[train_fold]
    validation = published_train[validation_fold]
    for first, second in [(train, validation), (train, test), (validation, test)]:
        if not set(groups[first]).isdisjoint(groups[second]):
            raise ValueError("Patient or near-duplicate groups overlap across splits.")
    for positions in [train, validation, test]:
        if len(np.unique(labels[positions])) != len(np.unique(labels)):
            raise ValueError("Every split must contain all six labels.")
    return train, validation, test


# dùng trọng số CheXpert đã khóa phiên bản làm điểm khởi tạo của DenseNet
def pretrained_model():
    path = hf_hub_download(
        repo_id=PRETRAINED_REPO, revision=PRETRAINED_REVISION, filename="pytorch_model.safetensors"
    )
    state = load_file(path)
    state = {key.removeprefix("densenet."): value for key, value in state.items()}
    model = models.densenet121(weights=None, num_classes=14)
    model.load_state_dict(state)
    return model


# tạo batch có ảnh và nhãn, xáo trộn chỉ trên tập train
def make_loader(images, labels, positions, shuffle=False):
    subset = TensorDataset(images[positions], torch.from_numpy(labels[positions]))
    return DataLoader(subset, batch_size=64, shuffle=shuffle, num_workers=0, pin_memory=True)


# đổi ảnh xám thành ba kênh và áp dụng đúng thang đầu vào của checkpoint
def prepare_batch(images, device, augmentation=None):
    images = images.to(device, dtype=torch.float32, non_blocking=True) / 255
    if augmentation is not None:
        images = augmentation(images)
    images = images.expand(-1, 3, -1, -1)
    mean = images.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    deviation = images.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (images - mean) / deviation


# lấy đặc trưng gộp toàn ảnh từ DenseNet trước lớp phân loại CheXpert
class Encoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, images):
        features = self.backbone.features(images).relu().mean(dim=(2, 3))
        logits = self.backbone.classifier(features)
        return torch.cat((features, logits), dim=1)


# lấy score theo thứ tự cố định và giữ nguyên nhãn thật của batch
@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    outputs = []
    for images, _ in loader:
        images = prepare_batch(images, device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            outputs.append(model(images).float().cpu().numpy())
    return np.concatenate(outputs)


# tính cả accuracy và điểm không thiên về số lượng ảnh mỗi lớp
def scores(labels, predictions):
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_macro": f1_score(labels, predictions, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
    }


# chọn ngưỡng lớp đa số bằng validation để so sánh trên đúng cùng bài toán sáu lớp
def add_candidate(candidates, name, output, labels, majority_class, model_index):
    for offset in [-0.6, -0.3, 0.0, 0.3, 0.6]:
        adjusted = output.copy()
        adjusted[:, majority_class] += offset
        result = scores(labels, adjusted.argmax(axis=1))
        candidates.append({
            "model": name, "model_index": model_index, "majority_logit_offset": offset, **result,
        })


# tinh chỉnh hai khối cuối và lưu checkpoint theo accuracy validation
def fine_tune(model, train_loader, validation_loader, train_labels, validation_labels, majority, device):
    for parameter in model.parameters():
        parameter.requires_grad = False
    for module in [model.features.denseblock3, model.features.transition3,
                   model.features.denseblock4, model.features.norm5, model.classifier]:
        for parameter in module.parameters():
            parameter.requires_grad = True
    parallel = nn.DataParallel(model)
    feature_parameters = [parameter for parameter in model.features.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": feature_parameters, "lr": 0.00008},
        {"params": model.classifier.parameters(), "lr": 0.0008},
    ], weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    counts = np.bincount(train_labels)
    weights = torch.as_tensor((counts.max() / counts) ** 0.25, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.02)
    scaler = torch.amp.GradScaler("cuda")
    augmentation = v2.RandomAffine(degrees=5, translate=(0.025, 0.025), scale=(0.95, 1.05))
    candidates = []
    history = []
    best_key = (-1.0, -1.0)
    for epoch in range(1, EPOCHS + 1):
        parallel.train()
        # giữ thống kê batch normalization ở phần backbone đã đóng băng
        for module in [model.features.norm0, model.features.denseblock1, model.features.transition1,
                       model.features.denseblock2, model.features.transition2]:
            module.eval()
        losses = []
        for images, labels in train_loader:
            images = prepare_batch(images, device, augmentation)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = criterion(parallel(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.detach())
        scheduler.step()
        logits = predict(parallel, validation_loader, device)
        epoch_candidates = []
        add_candidate(epoch_candidates, "finetuned_densenet", logits, validation_labels, majority, epoch)
        candidates.extend(epoch_candidates)
        best_epoch = max(epoch_candidates, key=lambda row: (row["accuracy"], row["f1_macro"]))
        key = (best_epoch["accuracy"], best_epoch["f1_macro"])
        if key > best_key:
            best_key = key
            torch.save(model.state_dict(), OUTPUT / "finetuned_densenet.pt")
        loss_value = torch.stack(losses).mean().item()
        record = {"epoch": epoch, "train_loss": loss_value, **best_epoch}
        history.append(record)
        pd.DataFrame(history).to_csv(OUTPUT / "accuracy_history.csv", index=False)
        print(f"Epoch {epoch}/{EPOCHS}: loss={loss_value:.4f}, validation accuracy={key[0]:.4%}, macro F1={key[1]:.4f}", flush=True)
    return candidates


# chạy lựa chọn trên validation rồi mới đo thử một lần trên tập test đã khóa
def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("A Kaggle GPU is required to train this model.")
    print(f"Visible GPUs: {torch.cuda.device_count()}", flush=True)
    device = torch.device("cuda")
    input_directory = Path("/kaggle/input")
    manifest = read_manifest(input_directory)
    classes = sorted(manifest["label"].unique())
    labels = pd.Categorical(manifest["label"], categories=classes).codes.astype(np.int64)
    train, validation, test = split_positions(manifest, labels)
    images = read_images(input_directory, manifest)
    train_loader = make_loader(images, labels, train, shuffle=True)
    train_features_loader = make_loader(images, labels, train)
    validation_loader = make_loader(images, labels, validation)
    majority = int(np.bincount(labels[train]).argmax())
    model = pretrained_model().to(device)
    encoder = nn.DataParallel(Encoder(model))
    train_features = predict(encoder, train_features_loader, device)
    validation_features = predict(encoder, validation_loader, device)
    standardizer = StandardScaler().fit(train_features)
    online_train = standardizer.transform(train_features)
    online_validation = standardizer.transform(validation_features)
    linear_models = []
    candidates = []
    for penalty in [0.001, 0.01, 0.1, 1.0]:
        linear = LogisticRegression(C=penalty, max_iter=1000).fit(online_train, labels[train])
        linear_models.append(linear)
        add_candidate(candidates, "frozen_densenet_linear", linear.decision_function(online_validation),
                      labels[validation], majority, len(linear_models) - 1)
    best_linear = max(candidates, key=lambda row: (row["accuracy"], row["f1_macro"]))
    print(f"Best frozen encoder validation: {best_linear}", flush=True)
    model.classifier = nn.Linear(model.classifier.in_features, len(classes)).to(device)
    candidates.extend(fine_tune(model, train_loader, validation_loader, labels[train],
                                labels[validation], majority, device))
    selection = pd.DataFrame(candidates).sort_values(
        ["accuracy", "f1_macro"], ascending=False, kind="stable"
    )
    selection.to_csv(OUTPUT / "accuracy_validation.csv", index=False)
    selected = selection.iloc[0].to_dict()
    print(f"Selected using validation only: {selected}", flush=True)

    # tạo batch test sau khi đã khóa model và ngưỡng theo validation
    test_loader = make_loader(images, labels, test)
    if selected["model"] == "finetuned_densenet":
        model.load_state_dict(torch.load(OUTPUT / "finetuned_densenet.pt", weights_only=True))
        logits = predict(nn.DataParallel(model), test_loader, device)
        checkpoint = {"backbone": model.state_dict()}
    else:
        backbone = pretrained_model().to(device)
        test_features = predict(nn.DataParallel(Encoder(backbone)), test_loader, device)
        linear = linear_models[selected["model_index"]]
        logits = linear.decision_function(standardizer.transform(test_features))
        checkpoint = {
            "backbone": backbone.state_dict(),
            "mean": torch.from_numpy(standardizer.mean_),
            "scale": torch.from_numpy(standardizer.scale_),
            "coefficients": torch.from_numpy(linear.coef_),
            "intercept": torch.from_numpy(linear.intercept_),
        }
    logits[:, majority] += selected["majority_logit_offset"]
    predictions = logits.argmax(axis=1)
    result = scores(labels[test], predictions)
    majority_scores = scores(labels[test], np.full(len(test), majority))
    pd.DataFrame([{"model": selected["model"], **result}, {"model": "majority", **majority_scores}]).to_csv(
        OUTPUT / "accuracy_test.csv", index=False
    )
    report = classification_report(labels[test], predictions, target_names=classes, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(OUTPUT / "accuracy_by_class.csv")
    metadata = {
        "classes": classes, "majority_class": majority, "image_size": IMAGE_SIZE, "seed": SEED,
        "pretrained_repo": PRETRAINED_REPO, "pretrained_revision": PRETRAINED_REVISION,
        "split_bundle_sha256": EXPECTED_SPLIT_BUNDLE,
        "train_count": len(train), "validation_count": len(validation), "test_count": len(test),
        "selected": selected, "test": result, "target_met": result["accuracy"] >= 0.8,
    }
    torch.save({**checkpoint, "metadata": metadata}, OUTPUT / "accuracy_model.pt")
    (OUTPUT / "accuracy_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()

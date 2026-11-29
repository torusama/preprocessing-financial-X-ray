import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report
from sklearn.model_selection import StratifiedGroupKFold

from src.common import ROOT, SEED, load_model, save_model, save_table
from src.image import load_resized_images


# lấy hướng cạnh cục bộ HOG và độ sáng ảnh thu nhỏ làm hai biểu diễn riêng
def image_features(images):
    descriptor = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
    gradients = np.empty((len(images), descriptor.getDescriptorSize()), dtype=np.float32)
    intensities = np.empty((len(images), 256), dtype=np.float32)
    for position, image in enumerate(images):
        gradients[position] = descriptor.compute(image).reshape(-1)
        small = cv2.resize(image, (16, 16), interpolation=cv2.INTER_AREA)
        intensities[position] = small.reshape(-1).astype(np.float32) / 255
    return {
        "intensity": intensities,
        "hog": gradients,
        "hog_intensity": np.concatenate([gradients, intensities], axis=1),
    }


# chọn đặc trưng và mức regularization trên validation tách theo nhóm bệnh nhân
def train_validated_classifier(features, labels, groups):
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    folds = list(splitter.split(labels, labels, groups))
    rows = []
    for representation, values in features.items():
        for regularization in [0.03, 0.3, 3.0]:
            for class_weight in [None, "balanced"]:
                predictions = np.empty_like(labels)
                converged = True
                for train, validation in folds:
                    model = LogisticRegression(
                        C=regularization, class_weight=class_weight, max_iter=1500
                    )
                    model.fit(values[train], labels[train])
                    predictions[validation] = model.predict(values[validation])
                    converged = converged and bool(model.n_iter_.max() < model.max_iter)
                rows.append(
                    {
                        "features": representation,
                        "C": regularization,
                        "class_weight": class_weight or "none",
                        "accuracy": accuracy_score(labels, predictions),
                        "f1_macro": f1_score(labels, predictions, average="macro", zero_division=0),
                        "converged": converged,
                    }
                )
        print(f"Completed grouped validation for {representation}", flush=True)
    validation = pd.DataFrame(rows).sort_values(
        ["converged", "accuracy", "f1_macro"], ascending=False
    )
    chosen = validation.iloc[0]
    if not chosen["converged"]:
        raise RuntimeError("No image classifier converged in grouped validation.")
    class_weight = None if chosen["class_weight"] == "none" else chosen["class_weight"]
    model = LogisticRegression(C=chosen["C"], class_weight=class_weight, max_iter=1500)
    model.fit(features[chosen["features"]], labels)
    return model, chosen.to_dict(), validation


# đánh giá đúng cấu hình đã khóa trên test gốc và so với lớp phổ biến của train
def run_validated_classifier(manifest, retrain=False):
    name = "validated_image_classifier"
    model_path = ROOT / "models" / f"{name}.pkl.gz"
    if not model_path.exists() and not retrain:
        from src.setup import download_models

        download_models()
    images = load_resized_images(manifest, 64)
    train_mask = manifest["split"].eq("train").to_numpy()
    train_manifest = manifest.loc[train_mask]
    train_labels = train_manifest["label"].to_numpy(dtype=str)
    if retrain:
        train_features = image_features(images[train_mask])
        model, chosen, validation = train_validated_classifier(
            train_features, train_labels, train_manifest["group"].to_numpy()
        )
        save_model(
            {
                "model": model,
                "chosen": chosen,
                "validation": validation,
                "images": manifest["image"].tolist(),
                "split": manifest["split"].tolist(),
            },
            name,
        )
    else:
        bundle = load_model(name)
        if (
            bundle["images"] != manifest["image"].tolist()
            or bundle["split"] != manifest["split"].tolist()
        ):
            raise ValueError("The validated classifier does not match the fixed patient split.")
        model = bundle["model"]
        chosen = bundle["chosen"]
        validation = bundle["validation"]
    save_table(validation.reset_index(drop=True), "image_validation_candidates")
    print(f"Selected using training-patient validation: {chosen}")
    test_features = image_features(images[~train_mask])
    test_labels = manifest.loc[~train_mask, "label"].to_numpy(dtype=str)
    predicted = model.predict(test_features[chosen["features"]])
    majority_label = train_manifest["label"].value_counts().idxmax()
    majority = np.full_like(test_labels, majority_label)
    rows = []
    for label, predictions in [("validated_logistic", predicted), ("majority", majority)]:
        rows.append(
            {
                "model": label,
                "accuracy": accuracy_score(test_labels, predictions),
                "f1_macro": f1_score(test_labels, predictions, average="macro", zero_division=0),
                "balanced_accuracy": balanced_accuracy_score(test_labels, predictions),
            }
        )
    report = classification_report(test_labels, predicted, output_dict=True, zero_division=0)
    save_table(pd.DataFrame(report).T, "image_validated_by_class")
    return save_table(pd.DataFrame(rows).set_index("model"), "image_validated_test")

import warnings

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupShuffleSplit

from src.common import ROOT, SEED, save_table, save_figure, save_model, load_model, file_sha256
from src.data_loader import load_image_metadata


# dùng một luồng OpenCV để không tranh tài nguyên với scikit-learn
cv2.setNumThreads(1)
ABLATION_LOGISTIC_SETTINGS = {
    "C": 1.0, "solver": "lbfgs", "max_iter": 3000, "tol": 0.001, "random_state": SEED,
}


# đọc ảnh qua mảng byte để hỗ trợ đường dẫn tiếng Việt trên Windows
def read_gray(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


# tạo pHash 64 bit từ các hệ số tần số thấp của DCT
def perceptual_hash(image):
    # thu nhỏ ảnh trước khi tách các hệ số tần số thấp
    resized = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    coefficients = cv2.dct(resized)[:8, :8].ravel()
    # bỏ hệ số DC khi chọn ngưỡng vì nó chủ yếu phản ánh độ sáng chung
    threshold = np.median(coefficients[1:])
    bits = coefficients > threshold
    bits[0] = False
    return np.packbits(bits).tobytes().hex()


# tính thống kê toàn tập và lưu lại để các notebook không đọc ảnh gốc nhiều lần
def image_statistics(metadata):
    statistics_path = ROOT / "data/processed/image_statistics.csv"
    histogram_path = ROOT / "data/processed/pixel_histogram.npy"
    # dùng lại thống kê khi danh sách ảnh giống lần tính trước
    if statistics_path.exists() and histogram_path.exists():
        cached = pd.read_csv(statistics_path)
        if cached["image"].tolist() == metadata["image"].tolist():
            return metadata.merge(cached, on="image", validate="one_to_one"), np.load(
                histogram_path
            )
    rows = []
    histogram = np.zeros(256, dtype=np.int64)
    # mỗi ảnh đóng góp histogram, độ sáng, độ tương phản và hai loại mã băm
    for position, row in enumerate(metadata.itertuples()):
        image = read_gray(row.path)
        histogram += cv2.calcHist([image], [0], None, [256], [0, 256]).ravel().astype(np.int64)
        rows.append(
            {
                "image": row.image,
                "height": image.shape[0],
                "width": image.shape[1],
                "brightness": image.mean(),
                "contrast": image.std(),
                "phash": perceptual_hash(image),
                "sha256": file_sha256(row.path),
            }
        )
        if (position + 1) % 1000 == 0:
            print(f"Analyzed {position + 1} original images.")
    table = pd.DataFrame(rows)
    table.to_csv(statistics_path, index=False)
    np.save(histogram_path, histogram)
    return metadata.merge(table, on="image", validate="one_to_one"), histogram


# tìm ảnh gần trùng bằng khoảng cách Hamming không quá bốn bit
def find_near_duplicates(metadata):
    pair_path = ROOT / "data/processed/near_duplicate_pairs.csv"
    if pair_path.exists():
        return pd.read_csv(pair_path)
    hash_rows = []
    for value in metadata["phash"]:
        hash_rows.append(list(bytes.fromhex(value)))
    hashes = np.array(hash_rows, dtype=np.uint8)
    # tra số bit một của từng byte để tính khoảng cách Hamming
    bit_counts = np.zeros(256, dtype=np.uint8)
    for number in range(256):
        bit_counts[number] = number.bit_count()
    rows = []
    for position in range(len(hashes) - 1):
        # chỉ so sánh với các ảnh đứng sau để mỗi cặp xuất hiện một lần
        distances = bit_counts[np.bitwise_xor(hashes[position], hashes[position + 1 :])].sum(axis=1)
        matches = np.flatnonzero(distances <= 4)
        for relative_position in matches:
            other_position = position + 1 + int(relative_position)
            rows.append(
                {
                    "first": metadata.iloc[position]["image"],
                    "second": metadata.iloc[other_position]["image"],
                    "hamming": int(distances[relative_position]),
                }
            )
    pairs = pd.DataFrame(rows, columns=["first", "second", "hamming"])
    pairs.to_csv(pair_path, index=False)
    return pairs


# gộp bệnh nhân và cặp gần trùng vào cùng nhóm trước khi chia train và test
def assign_split(metadata, pairs):
    # giữ một bản khi hai file có cùng SHA-256
    metadata = metadata.drop_duplicates("sha256").reset_index(drop=True)
    parents = list(range(len(metadata)))

    # tìm nhóm gốc của một ảnh và rút ngắn đường dẫn nhóm
    def find_group(position):
        while parents[position] != position:
            parents[position] = parents[parents[position]]
            position = parents[position]
        return position

    # nhập hai nhóm khi cùng bệnh nhân hoặc có ảnh gần trùng
    def merge_groups(first, second):
        first_root = find_group(first)
        second_root = find_group(second)
        parents[second_root] = first_root

    patient_positions = {}
    image_positions = {}
    for position, row in enumerate(metadata.itertuples()):
        image_positions[row.image] = position
        if row.patient in patient_positions:
            merge_groups(position, patient_positions[row.patient])
        else:
            patient_positions[row.patient] = position
    for pair in pairs.itertuples():
        if pair.first in image_positions and pair.second in image_positions:
            merge_groups(image_positions[pair.first], image_positions[pair.second])
    groups = []
    for position in range(len(metadata)):
        groups.append(find_group(position))
    metadata["group"] = groups
    # nhóm chứa cùng bệnh nhân hoặc ảnh gần trùng không bị tách sang hai tập
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_positions, test_positions = next(splitter.split(metadata, groups=metadata["group"]))
    metadata["split"] = "train"
    metadata.loc[test_positions, "split"] = "test"
    train = metadata.iloc[train_positions]
    test = metadata.iloc[test_positions]
    if set(train["patient"]) & set(test["patient"]):
        raise ValueError("Patient leakage was detected.")
    if set(train["group"]) & set(test["group"]):
        raise ValueError("Near-duplicate leakage was detected.")
    if set(train["label"]) != set(test["label"]) or len(metadata) < 5000:
        raise ValueError("The split must preserve all classes and at least 5000 images.")
    metadata.to_csv(ROOT / "data/processed/image_manifest.csv", index=False)
    return metadata


# nạp manifest đã kiểm tra hoặc thực hiện thống kê và chia tập lần đầu
def prepare_images():
    metadata = load_image_metadata()
    manifest_path = ROOT / "data/processed/image_manifest.csv"
    if manifest_path.exists():
        manifest = pd.read_csv(manifest_path)
        paths = []
        for name in manifest["image"]:
            paths.append(str(ROOT / "data/raw/nih/images" / name))
        manifest["path"] = paths
        return manifest
    statistics, histogram = image_statistics(metadata)
    pairs = find_near_duplicates(statistics)
    return assign_split(statistics, pairs)


# báo cáo histogram toàn tập, mất cân bằng, ảnh trùng, độ sáng và độ tương phản
def run_image_eda():
    metadata = load_image_metadata()
    statistics, histogram = image_statistics(metadata)
    pairs = find_near_duplicates(statistics)
    manifest = assign_split(statistics, pairs)
    class_counts = statistics["label"].value_counts().rename("count").to_frame()
    class_counts["ratio"] = class_counts["count"] / len(statistics)
    class_counts["ratio_to_smallest"] = class_counts["count"] / class_counts["count"].min()
    imbalance = class_counts["ratio_to_smallest"].max()
    save_table(class_counts, "image_classes")
    print(f"Largest-to-smallest class ratio: {imbalance:.3f}")
    print(f"Class imbalance above 3: {imbalance > 3}")
    involved = set(pairs["first"]) | set(pairs["second"])
    duplicate_summary = pd.DataFrame(
        [
            {
                "original_images": len(statistics),
                "exact_duplicates_removed": statistics["sha256"].duplicated().sum(),
                "near_duplicate_pairs": len(pairs),
                "near_duplicate_image_ratio": len(involved) / len(statistics),
                "retained_images": len(manifest),
                "hamming_threshold": 4,
            }
        ]
    )
    save_table(duplicate_summary, "image_duplicates")
    save_table(pd.crosstab(manifest["label"], manifest["split"]), "image_split")
    intensity = np.arange(256)
    probability = histogram / histogram.sum()
    generator = np.random.default_rng(SEED)
    # lấy mẫu KDE từ histogram của toàn bộ pixel, không chỉ từ vài ảnh
    pixel_sample = generator.choice(intensity, size=30000, p=probability)
    density = stats.gaussian_kde(pixel_sample)(intensity)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(intensity, probability, width=1, label="Grayscale = R = G = B")
    axes[0].plot(intensity, density, color="red", label="KDE from full histogram")
    axes[0].legend()
    class_counts["count"].plot.bar(ax=axes[1], title="Single-label class counts")
    save_figure("image_histogram_classes")
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.boxplot(data=statistics, x="label", y="brightness", ax=axes[0])
    sns.boxplot(data=statistics, x="label", y="contrast", ax=axes[1])
    for axis in axes:
        axis.tick_params(axis="x", rotation=45)
    save_figure("image_brightness_contrast")
    save_table(
        statistics.groupby("label")[["brightness", "contrast"]].agg(["mean", "std"]),
        "image_intensity_by_class",
    )
    # hiển thị một số cặp để người đọc kiểm tra pHash thay vì coi nó là nhãn thật
    if len(pairs):
        figure, axes = plt.subplots(
            min(3, len(pairs)), 2, figsize=(7, 3 * min(3, len(pairs))), squeeze=False
        )
        indexed = statistics.set_index("image")
        for axis_row, pair in zip(axes, pairs.head(3).itertuples()):
            for axis, name in zip(axis_row, [pair.first, pair.second]):
                axis.imshow(read_gray(indexed.loc[name, "path"]), cmap="gray")
                axis.set_title(f"{name}, distance={pair.hamming}")
                axis.axis("off")
        save_figure("image_near_duplicate_examples")
    return class_counts, duplicate_summary


# nạp ảnh đã resize vào mảng liên tục và lưu cache để các thí nghiệm dùng cùng ảnh
def load_resized_images(manifest, size=64):
    cache_path = ROOT / "data/processed" / f"images_{size}.npy"
    names_path = ROOT / "data/processed" / f"images_{size}_names.csv"
    if cache_path.exists() and names_path.exists():
        names = pd.read_csv(names_path)["image"].tolist()
        if names == manifest["image"].tolist():
            return np.load(cache_path, mmap_mode="r")
    # đọc ảnh gốc một lần và tạo cả ba cache thay vì đọc PNG lại cho từng kích thước
    resized_arrays = {}
    for target_size in [32, 64, 128]:
        target_path = ROOT / "data/processed" / f"images_{target_size}.npy"
        resized_arrays[target_size] = np.lib.format.open_memmap(
            target_path, mode="w+", dtype=np.uint8, shape=(len(manifest), target_size, target_size)
        )
    for position, row in enumerate(manifest.itertuples()):
        original = read_gray(row.path)
        for target_size, images in resized_arrays.items():
            images[position] = cv2.resize(
                original, (target_size, target_size), interpolation=cv2.INTER_AREA
            )
    for target_size, images in resized_arrays.items():
        images.flush()
        target_names = ROOT / "data/processed" / f"images_{target_size}_names.csv"
        manifest[["image"]].to_csv(target_names, index=False)
    return np.load(cache_path, mmap_mode="r")


# tính SSIM cửa sổ Gaussian và PSNR trên cùng ảnh gốc 8 bit
def image_quality(original, reconstructed):
    # dùng số thực để phép bình phương pixel không tràn miền uint8
    first = original.astype(np.float64)
    second = reconstructed.astype(np.float64)
    mean_first = cv2.GaussianBlur(first, (11, 11), 1.5)
    mean_second = cv2.GaussianBlur(second, (11, 11), 1.5)
    variance_first = cv2.GaussianBlur(first * first, (11, 11), 1.5) - mean_first * mean_first
    variance_second = cv2.GaussianBlur(second * second, (11, 11), 1.5) - mean_second * mean_second
    covariance = cv2.GaussianBlur(first * second, (11, 11), 1.5) - mean_first * mean_second
    first_constant = (0.01 * 255) ** 2
    second_constant = (0.03 * 255) ** 2
    numerator = (2 * mean_first * mean_second + first_constant) * (2 * covariance + second_constant)
    denominator = (mean_first**2 + mean_second**2 + first_constant) * (
        variance_first + variance_second + second_constant
    )
    # bỏ biên năm pixel để cửa sổ 11 x 11 không phụ thuộc padding
    similarity = (numerator / denominator)[5:-5, 5:-5].mean()
    squared_error = np.mean((first - second) ** 2)
    psnr = np.inf if squared_error == 0 else 10 * np.log10(255**2 / squared_error)
    return float(similarity), float(psnr)


# so sánh chất lượng ba kích thước trên mẫu ngẫu nhiên 180 ảnh
def compare_resize(manifest):
    sample = manifest.sample(n=min(180, len(manifest)), random_state=SEED)
    sample[["image", "label"]].to_csv(
        ROOT / "results/metrics/image_quality_sample.csv", index=False
    )
    rows = []
    for row in sample.itertuples():
        original = read_gray(row.path)
        for size in [32, 64, 128]:
            small = cv2.resize(original, (size, size), interpolation=cv2.INTER_AREA)
            restored = cv2.resize(
                small, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_LINEAR
            )
            similarity, psnr = image_quality(original, restored)
            rows.append({"image": row.image, "size": size, "ssim": similarity, "psnr": psnr})
    details = save_table(
        pd.DataFrame(rows).groupby("size")[["ssim", "psnr"]].agg(["mean", "std"]), "image_resize"
    )
    pd.DataFrame(rows).to_csv(ROOT / "results/metrics/image_resize_details.csv", index=False)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric in zip(axes, ["ssim", "psnr"]):
        pd.DataFrame(rows).groupby("size")[metric].mean().plot(
            marker="o", ax=axis, title=metric.upper()
        )
    save_figure("image_resize_quality")
    return details


# chuyển ảnh mức xám sang RGB, HSV hoặc LAB và giữ thang pixel 0 đến 255
def color_representation(images, color_space):
    if color_space == "grayscale":
        return images[..., None].astype(np.float32)
    output = np.empty((*images.shape, 3), dtype=np.float32)
    for position, image in enumerate(images):
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        if color_space == "rgb":
            output[position] = rgb
        elif color_space == "hsv":
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[..., 0] *= 255 / 179
            output[position] = hsv
        elif color_space == "lab":
            output[position] = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        else:
            raise ValueError(f"Unknown color space: {color_space}")
    return output


# so sánh phương sai giải thích của PCA 50 thành phần trên toàn tập đã scope
def compare_color_spaces(manifest):
    images = load_resized_images(manifest, 64)
    rows = []
    for color_space in ["grayscale", "rgb", "hsv", "lab"]:
        values = color_representation(images, color_space).reshape(len(images), -1)
        projection = PCA(n_components=50, svd_solver="randomized", random_state=SEED)
        projection.fit(values)
        rows.append(
            {
                "color_space": color_space,
                "features": values.shape[1],
                "constant_features": int((values.var(axis=0) == 0).sum()),
                "pca50_variance": projection.explained_variance_ratio_.sum(),
            }
        )
        del values, projection
    return save_table(pd.DataFrame(rows).set_index("color_space"), "image_color_pca")


# học trung bình và độ lệch chuẩn chỉ từ ảnh train
def normalization_parameters(train_images):
    channel_count = train_images.shape[-1]
    channel_sum = np.zeros(channel_count, dtype=np.float64)
    channel_squared_sum = np.zeros(channel_count, dtype=np.float64)
    pixel_count = 0
    # cộng thống kê theo batch thay vì tạo thêm một bản sao của toàn bộ ảnh
    for start in range(0, len(train_images), 128):
        batch = train_images[start : start + 128].astype(np.float64)
        channel_sum += batch.sum(axis=(0, 1, 2))
        channel_squared_sum += (batch * batch).sum(axis=(0, 1, 2))
        pixel_count += batch.shape[0] * batch.shape[1] * batch.shape[2]
    channel_mean = channel_sum / pixel_count
    channel_variance = channel_squared_sum / pixel_count - channel_mean**2
    global_mean = channel_sum.sum() / (pixel_count * channel_count)
    global_variance = channel_squared_sum.sum() / (pixel_count * channel_count) - global_mean**2
    return {
        "global_mean": float(global_mean),
        "global_std": max(float(np.sqrt(max(global_variance, 0))), 1e-8),
        "channel_mean": channel_mean.reshape(1, 1, 1, -1),
        "channel_std": np.maximum(np.sqrt(np.maximum(channel_variance, 0)), 1e-8).reshape(
            1, 1, 1, -1
        ),
    }


# áp dụng một phép chuẩn hóa bằng thống kê đã học từ train
def normalize_images(images, method, parameters):
    values = images.astype(np.float32)
    if method == "none":
        return values
    if method == "minmax_01":
        return values / 255
    if method == "minmax_11":
        return values / 127.5 - 1
    if method == "global_zscore":
        return (values - parameters["global_mean"]) / parameters["global_std"]
    if method == "channel_zscore":
        return (values - parameters["channel_mean"]) / parameters["channel_std"]
    raise ValueError(f"Unknown normalization method: {method}")


# kiểm định KS trên cùng mẫu vị trí pixel trước và sau bốn cách chuẩn hóa
def compare_normalization(manifest):
    images = load_resized_images(manifest)
    train_mask = manifest["split"].eq("train").to_numpy()
    # ảnh xám RGB lặp ba kênh nên thống kê mỗi kênh bằng thống kê mức xám
    parameters = normalization_parameters(images[train_mask, ..., None])
    generator = np.random.default_rng(SEED)
    positions = generator.choice(images.size * 3, size=30000, replace=False)
    original_sample = images.reshape(-1)[positions // 3]
    rows = []
    figure, axes = plt.subplots(2, 2, figsize=(11, 7))
    methods = ["minmax_01", "minmax_11", "global_zscore", "channel_zscore"]
    for axis, method in zip(axes.ravel(), methods):
        sampled_images = original_sample.reshape(-1, 1, 1, 1)
        sample = normalize_images(sampled_images, method, parameters).ravel()
        result = stats.ks_2samp(original_sample, sample)
        rows.append(
            {
                "method": method,
                "ks_stat": result.statistic,
                "pvalue": result.pvalue,
                "sample_pixels": len(sample),
                "mean": sample.mean(),
                "std": sample.std(),
            }
        )
        axis.hist(sample, bins=70, density=True)
        axis.set_title(method)
    save_figure("image_normalization")
    return save_table(pd.DataFrame(rows).set_index("method"), "image_normalization")


# tạo một bản tăng cường gồm xoay, cắt, nhiễu, đổi độ sáng và tương phản
def augment_images(images):
    generator = np.random.default_rng(SEED)
    output = np.empty_like(images)
    for position, image in enumerate(images):
        size = image.shape[0]
        rotation = cv2.getRotationMatrix2D((size / 2, size / 2), generator.uniform(-7, 7), 1)
        rotated = cv2.warpAffine(image, rotation, (size, size), borderMode=cv2.BORDER_REFLECT_101)
        margin = int(generator.integers(1, max(2, int(size * 0.06))))
        cropped = cv2.resize(
            rotated[margin:-margin, margin:-margin], (size, size), interpolation=cv2.INTER_LINEAR
        )
        values = cropped.astype(np.float32)
        values += generator.normal(0, 3, size=values.shape)
        values += generator.uniform(-10, 10)
        contrast = generator.uniform(0.9, 1.1)
        values = (values - 127.5) * contrast + 127.5
        output[position] = np.clip(values, 0, 255).astype(np.uint8)
    return output


# vẽ chung phép chiếu t-SNE của ảnh train gốc và bản tăng cường tương ứng
def compare_augmentation(manifest):
    images = load_resized_images(manifest)
    train_positions = np.flatnonzero(manifest["split"].eq("train"))
    generator = np.random.default_rng(SEED)
    positions = generator.choice(
        train_positions, size=min(750, len(train_positions)), replace=False
    )
    original = images[positions]
    augmented = augment_images(original)
    combined = (
        np.concatenate([original, augmented]).reshape(len(original) * 2, -1).astype(np.float32)
        / 255
    )
    reduced = PCA(n_components=50, random_state=SEED, svd_solver="randomized").fit_transform(
        combined
    )
    coordinates = TSNE(
        n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=SEED
    ).fit_transform(reduced)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    labels = manifest.iloc[positions]["label"].to_numpy()
    for axis, points, title in zip(
        axes,
        [coordinates[: len(original)], coordinates[len(original) :]],
        ["Original training images", "Augmented training images"],
    ):
        for label in sorted(set(labels)):
            chosen = labels == label
            axis.scatter(points[chosen, 0], points[chosen, 1], s=8, label=label, alpha=0.6)
        axis.set_title(title)
    axes[1].legend(fontsize=8)
    save_figure("image_augmentation_tsne")
    figure, axes = plt.subplots(2, 5, figsize=(12, 5))
    for position in range(5):
        axes[0, position].imshow(original[position], cmap="gray", vmin=0, vmax=255)
        axes[1, position].imshow(augmented[position], cmap="gray", vmin=0, vmax=255)
        axes[0, position].axis("off")
        axes[1, position].axis("off")
    save_figure("image_augmentation_examples")
    table = pd.DataFrame(
        {
            "image": manifest.iloc[positions]["image"].to_numpy(),
            "label": labels,
            "original_x": coordinates[: len(original), 0],
            "original_y": coordinates[: len(original), 1],
            "augmented_x": coordinates[len(original) :, 0],
            "augmented_y": coordinates[len(original) :, 1],
        }
    )
    table.to_csv(ROOT / "results/metrics/image_augmentation_tsne.csv", index=False)
    print(f"Joint t-SNE projection: {len(combined)} samples, training patients only.")
    return table.head()


# huấn luyện một cấu hình Logistic Regression và giữ lại cảnh báo hội tụ
def fit_image_model(manifest, size, color_space, normalization, augmentation, name, retrain=False):
    # mọi cấu hình dùng cùng thứ tự ảnh và cùng danh sách train, test
    gray_images = load_resized_images(manifest, size)
    train_mask = manifest["split"].eq("train").to_numpy()
    train_labels = manifest.loc[train_mask, "label"].to_numpy()
    # đổi đơn vị pixel thô trước khi tối ưu để tránh bước cập nhật quá lớn
    input_scale = 255.0 if normalization == "none" else 1.0
    model_path = ROOT / "models" / f"{name}.pkl.gz"
    if not model_path.exists() and not retrain:
        # tải trọn bộ model đã train khi máy chưa có cấu hình cần đánh giá
        from src.setup import download_models

        download_models()
    if model_path.exists() and not retrain:
        bundle = load_model(name)
        expected_configuration = (size, color_space, normalization, augmentation)
        saved_configuration = (
            bundle["size"],
            bundle["color_space"],
            bundle["normalization"],
            bundle["augmentation"],
        )
        if saved_configuration != expected_configuration:
            raise ValueError("The saved image model has a different preprocessing configuration.")
        if (
            bundle["images"] != manifest["image"].tolist()
            or bundle["split"] != manifest["split"].tolist()
        ):
            raise ValueError("The saved image model does not match the current split.")
        model = bundle["model"]
        converged = bundle["converged"]
        parameters = bundle["normalization_parameters"]
        input_scale = bundle.get("input_scale", 1.0)
        print(f"Loaded trained model: {name}")
    else:
        # chỉ tạo ma trận train khi đang train trên Kaggle hoặc yêu cầu train lại
        train_images = color_representation(gray_images[train_mask], color_space)
        parameters = normalization_parameters(train_images)
        train_values = normalize_images(train_images, normalization, parameters)
        train_values /= input_scale
        train_values = train_values.reshape(len(train_images), -1)
        del train_images
        # bổ sung một bản tăng cường cho mỗi ảnh train
        if augmentation:
            augmented = augment_images(gray_images[train_mask])
            augmented = color_representation(augmented, color_space)
            augmented = normalize_images(augmented, normalization, parameters)
            augmented /= input_scale
            train_values = np.concatenate([train_values, augmented.reshape(len(augmented), -1)])
            train_labels = np.concatenate([train_labels, train_labels])
        model = LogisticRegression(**ABLATION_LOGISTIC_SETTINGS)
        print(f"Training model: {name}", flush=True)
        # in và lưu lại cờ hội tụ để không che lỗi tối ưu
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(train_values, train_labels)
        converged = not any(issubclass(warning.category, ConvergenceWarning) for warning in caught)
        for warning in caught:
            print(f"Training warning ({name}): {warning.message}")
        save_model(
            {
                "model": model,
                "normalization_parameters": parameters,
                "input_scale": input_scale,
                "size": size,
                "color_space": color_space,
                "normalization": normalization,
                "augmentation": augmentation,
                "images": manifest["image"].tolist(),
                "split": manifest["split"].tolist(),
                "converged": converged,
            },
            name,
        )
        del train_values
    # đánh giá trên ảnh test chưa tăng cường
    test_positions = np.flatnonzero(~train_mask)
    predictions = []
    for start in range(0, len(test_positions), 128):
        positions = test_positions[start : start + 128]
        batch = color_representation(gray_images[positions], color_space)
        batch = normalize_images(batch, normalization, parameters)
        batch /= input_scale
        predictions.append(model.predict(batch.reshape(len(batch), -1)))
    prediction = np.concatenate(predictions)
    test_labels = manifest.loc[~train_mask, "label"]
    labels = np.unique(train_labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        test_labels, prediction, labels=labels, zero_division=0
    )
    by_class = pd.DataFrame({
        "experiment": name,
        "label": labels,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    })
    result = {
        "experiment": name,
        "size": size,
        "color_space": color_space,
        "normalization": normalization,
        "augmentation": augmentation,
        "accuracy": accuracy_score(test_labels, prediction),
        "f1_macro": f1.mean(),
        "balanced_accuracy": balanced_accuracy_score(test_labels, prediction),
        "converged": converged,
        "iterations": int(model.n_iter_.max()),
        "train_count": int(train_mask.sum()) * (2 if augmentation else 1),
        "test_count": len(prediction),
    }
    print(result)
    return result, by_class


# thay đổi từng nhóm kỹ thuật và dùng chung danh sách bệnh nhân train và test
def run_ablation(manifest, retrain=False):
    configurations = [
        (64, "grayscale", "none", False, "baseline"),
        (32, "grayscale", "none", False, "resize_32"),
        (128, "grayscale", "none", False, "resize_128"),
        (64, "rgb", "none", False, "color_rgb"),
        (64, "hsv", "none", False, "color_hsv"),
        (64, "lab", "none", False, "color_lab"),
        (64, "grayscale", "minmax_01", False, "norm_minmax_01"),
        (64, "grayscale", "minmax_11", False, "norm_minmax_11"),
        (64, "grayscale", "global_zscore", False, "norm_global_zscore"),
        (64, "grayscale", "channel_zscore", False, "norm_channel_zscore"),
        (64, "grayscale", "none", True, "augmentation"),
    ]
    rows = []
    class_tables = []
    for size, color_space, normalization, augmentation, name in configurations:
        scores, by_class = fit_image_model(
            manifest, size, color_space, normalization, augmentation, name, retrain
        )
        rows.append(scores)
        class_tables.append(by_class)
    table = save_table(pd.DataFrame(rows).set_index("experiment"), "image_ablation")
    table[["accuracy", "f1_macro", "balanced_accuracy"]].plot.bar(
        figsize=(13, 5), title="Preprocessing ablation on the fixed test split"
    )
    save_figure("image_ablation")
    class_scores = pd.concat(class_tables, ignore_index=True).set_index(["experiment", "label"])
    save_table(class_scores, "image_ablation_by_class")
    recall = class_scores["recall"].unstack("label").reindex(table.index)
    plt.figure(figsize=(11, 6))
    sns.heatmap(recall, annot=True, fmt=".1%", vmin=0, vmax=1, cmap="Blues")
    plt.title("Test recall by class and preprocessing configuration")
    save_figure("image_ablation_recall")
    return table


# chạy PCA đầy đủ trên toàn tập để xác định các ngưỡng 90, 95 và 99 phần trăm
def run_image_pca(manifest):
    images = load_resized_images(manifest)
    values = images.reshape(len(images), -1).astype(np.float32) / 255
    # phân rã toàn bộ ma trận hiệp phương sai để giữ đủ thành phần và giảm RAM
    projection = PCA(svd_solver="covariance_eigh")
    coordinates = projection.fit_transform(values)
    cumulative = np.cumsum(projection.explained_variance_ratio_)
    rows = []
    for threshold in [0.90, 0.95, 0.99]:
        rows.append(
            {
                "variance_threshold": threshold,
                "components": int(np.searchsorted(cumulative, threshold) + 1),
                "images": len(images),
            }
        )
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(projection.explained_variance_ratio_[:100])
    axes[0].set_title("Scree plot: first 100 components")
    axes[1].plot(cumulative)
    for threshold in [0.90, 0.95, 0.99]:
        axes[1].axhline(threshold, linestyle="--", label=str(threshold))
    axes[1].legend()
    save_figure("image_pca_variance")
    generator = np.random.default_rng(SEED)
    positions = generator.choice(len(values), size=min(1500, len(values)), replace=False)
    tsne = TSNE(
        n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=SEED
    ).fit_transform(coordinates[positions, :50])
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    for label in sorted(manifest["label"].unique()):
        mask = manifest["label"].eq(label).to_numpy()
        axes[0].scatter(coordinates[mask, 0], coordinates[mask, 1], s=5, alpha=0.5, label=label)
        selected = manifest.iloc[positions]["label"].eq(label).to_numpy()
        axes[1].scatter(tsne[selected, 0], tsne[selected, 1], s=7, alpha=0.6, label=label)
    axes[0].set_title("PCA: all scoped images")
    axes[1].set_title(f"t-SNE: {len(positions)} sampled images")
    axes[1].legend(fontsize=8)
    save_figure("image_pca_tsne")
    pd.DataFrame(
        {"variance_ratio": projection.explained_variance_ratio_, "cumulative": cumulative}
    ).to_csv(ROOT / "results/metrics/image_pca_variance.csv", index=False)
    return save_table(pd.DataFrame(rows), "image_pca_thresholds")


# tạo bản đồ cạnh Sobel, Prewitt hoặc Canny với ngưỡng đã cố định
def edge_map(image, method, threshold):
    if method == "canny":
        return cv2.Canny(image, threshold[0], threshold[1]) > 0
    if method == "sobel":
        horizontal = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
        vertical = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    else:
        kernel = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
        horizontal = cv2.filter2D(image.astype(np.float32), -1, kernel)
        vertical = cv2.filter2D(image.astype(np.float32), -1, kernel.T)
    magnitude = cv2.magnitude(horizontal, vertical)
    magnitude /= max(float(magnitude.max()), 1e-8)
    return magnitude > threshold


# tính cùng sáu đặc trưng mật độ cạnh cho ANOVA và đối chứng phân loại
def edge_density_features(images):
    configurations = [
        ("sobel", 0.15),
        ("sobel", 0.30),
        ("prewitt", 0.15),
        ("prewitt", 0.30),
        ("canny", (50, 100)),
        ("canny", (100, 200)),
    ]
    densities = {}
    examples = []
    for method, threshold in configurations:
        name = f"{method}_{threshold}"
        densities[name] = [edge_map(image, method, threshold).mean() for image in images]
        examples.append((name, edge_map(images[0], method, threshold)))
    return pd.DataFrame(densities), examples


# đo mật độ cạnh cho sáu cấu hình và so sánh lớp bằng ANOVA một chiều
def compare_edges(manifest):
    images = load_resized_images(manifest)
    densities, examples = edge_density_features(images)
    details = pd.concat([manifest[["image", "label"]].reset_index(drop=True), densities], axis=1)
    details = details.melt(id_vars=["image", "label"], var_name="configuration", value_name="edge_density")
    details = details[["configuration", "image", "label", "edge_density"]]
    details.to_csv(ROOT / "results/metrics/image_edge_details.csv", index=False)
    tests = []
    for name, group in details.groupby("configuration"):
        samples = []
        for label, values in group.groupby("label"):
            samples.append(values["edge_density"].to_numpy())
        result = stats.f_oneway(*samples)
        # tính phần phương sai của mật độ cạnh gắn với khác biệt giữa các lớp
        between_df = len(samples) - 1
        within_df = len(group) - len(samples)
        eta_squared = result.statistic * between_df / (result.statistic * between_df + within_df)
        tests.append(
            {
                "configuration": name,
                "f_stat": result.statistic,
                "pvalue": result.pvalue,
                "eta_squared": eta_squared,
            }
        )
    figure, axes = plt.subplots(2, 3, figsize=(12, 7))
    for axis, (name, example) in zip(axes.ravel(), examples):
        axis.imshow(example, cmap="gray")
        axis.set_title(name)
        axis.axis("off")
    save_figure("image_edge_examples")
    sns.boxplot(data=details, x="configuration", y="edge_density", hue="label", showfliers=False)
    plt.xticks(rotation=30)
    plt.legend(fontsize=7)
    save_figure("image_edge_density")
    return save_table(pd.DataFrame(tests).set_index("configuration"), "image_edge_anova")


# so sánh pixel với PCA và mật độ cạnh bằng cùng mô hình và tập test
def compare_advanced_ablation(manifest, baseline):
    images = load_resized_images(manifest)
    train_mask = manifest["split"].eq("train").to_numpy()
    train_labels = manifest.loc[train_mask, "label"]
    test_labels = manifest.loc[~train_mask, "label"]
    pixels = images.reshape(len(images), -1).astype(np.float32) / 255
    train_pixels = pixels[train_mask]
    pca = PCA(n_components=50, svd_solver="randomized", random_state=SEED)
    train_pca = pca.fit_transform(train_pixels)
    test_pca = pca.transform(pixels[~train_mask])
    densities, _ = edge_density_features(images)
    rows = [{
        "representation": "pixels_64",
        "features": pixels.shape[1],
        **baseline[["accuracy", "f1_macro", "balanced_accuracy", "converged"]].to_dict(),
    }]
    alternatives = [
        ("pca_50", train_pca, test_pca),
        ("edge_densities", densities.loc[train_mask], densities.loc[~train_mask]),
    ]
    for name, train_values, test_values in alternatives:
        model = LogisticRegression(**ABLATION_LOGISTIC_SETTINGS)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(train_values, train_labels)
        for warning in caught:
            print(f"Training warning ({name}): {warning.message}")
        predicted = model.predict(test_values)
        rows.append({
            "representation": name,
            "features": train_values.shape[1],
            "accuracy": accuracy_score(test_labels, predicted),
            "f1_macro": f1_score(test_labels, predicted, average="macro"),
            "balanced_accuracy": balanced_accuracy_score(test_labels, predicted),
            "converged": not any(issubclass(w.category, ConvergenceWarning) for w in caught),
        })
    return save_table(pd.DataFrame(rows).set_index("representation"), "image_ablation_advanced")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import torchvision.transforms.functional as TF
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import zipfile
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# =========================
# Configuration
# =========================
TRAIN_DIR = (__import__('os').environ.get('SSL_DATA_ROOT', str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/data/tomato_3split') + '/train')
TEST_DIR = (__import__('os').environ.get('SSL_DATA_ROOT', str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/data/tomato_3split') + '/test')

MODEL_PATH = "byol_mobilenetv2_model_bs64_lr0005_10epochs.pth"

BATCH_SIZE = 64
NUM_WORKERS = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_SUMMARY_CSV = "byol_mobilenetv2_robustness_summary.csv"
OUTPUT_PREDICTIONS_CSV = "byol_mobilenetv2_robustness_predictions.csv"
OUTPUT_PLOT = "byol_mobilenetv2_robustness_metrics_plot.png"
OUTPUT_PACKAGE = "byol_mobilenetv2_robustness_package.zip"

# =========================
# Custom perturbation transforms
# =========================
class AddGaussianNoise:
    def __init__(self, std):
        self.std = std

    def __call__(self, tensor):
        noise = torch.randn_like(tensor) * self.std
        return torch.clamp(tensor + noise, 0.0, 1.0)

class AdjustBrightness:
    def __init__(self, factor):
        self.factor = factor

    def __call__(self, img):
        return TF.adjust_brightness(img, self.factor)

class AdjustContrast:
    def __init__(self, factor):
        self.factor = factor

    def __call__(self, img):
        return TF.adjust_contrast(img, self.factor)

# =========================
# Transforms
# =========================
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    normalize
])

def get_test_transform(condition):
    if condition == "clean":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            normalize
        ])

    if condition == "gaussian_noise_std0.05":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            AddGaussianNoise(std=0.05),
            normalize
        ])

    if condition == "gaussian_noise_std0.10":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            AddGaussianNoise(std=0.10),
            normalize
        ])

    if condition == "gaussian_blur_kernel5":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            normalize
        ])

    if condition == "brightness_up_1.5":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            AdjustBrightness(1.5),
            transforms.ToTensor(),
            normalize
        ])

    if condition == "brightness_down_0.5":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            AdjustBrightness(0.5),
            transforms.ToTensor(),
            normalize
        ])

    if condition == "contrast_up_1.5":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            AdjustContrast(1.5),
            transforms.ToTensor(),
            normalize
        ])

    if condition == "contrast_down_0.5":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            AdjustContrast(0.5),
            transforms.ToTensor(),
            normalize
        ])

    raise ValueError(f"Unknown condition: {condition}")

# =========================
# Encoder Loader
# =========================
def load_byol_mobilenetv2_encoder(model_path):
    checkpoint = torch.load(model_path, map_location=DEVICE)

    encoder = models.mobilenet_v2(weights=None)
    encoder.classifier = nn.Identity()

    encoder.load_state_dict(checkpoint["encoder_state_dict"])
    encoder = encoder.to(DEVICE)
    encoder.eval()

    return encoder

# =========================
# Feature Extraction
# =========================
@torch.no_grad()
def extract_features(encoder, data_dir, transform, condition_name):
    dataset = datasets.ImageFolder(root=data_dir, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    features_list = []
    labels_list = []
    paths_list = []

    for batch_idx, (images, labels) in enumerate(loader, start=1):
        images = images.to(DEVICE, non_blocking=True)

        features = encoder(images)
        features = features.cpu().numpy()

        features_list.append(features)
        labels_list.append(labels.numpy())

        start_idx = (batch_idx - 1) * BATCH_SIZE
        end_idx = min(start_idx + BATCH_SIZE, len(dataset.samples))
        paths_list.extend([p for p, _ in dataset.samples[start_idx:end_idx]])

        if batch_idx % 20 == 0:
            print(f"[{condition_name}] Extracted batch {batch_idx}/{len(loader)}", flush=True)

    X = np.concatenate(features_list, axis=0)
    y = np.concatenate(labels_list, axis=0)

    return X, y, dataset.classes, paths_list

# =========================
# Main
# =========================
def main():
    print("Device:", DEVICE)
    print("BYOL MobileNetV2 robustness testing")
    print("Model:", MODEL_PATH)
    print("Train dir:", TRAIN_DIR)
    print("Test dir:", TEST_DIR)

    encoder = load_byol_mobilenetv2_encoder(MODEL_PATH)

    print("Extracting clean train features...")
    X_train, y_train, class_names, _ = extract_features(
        encoder, TRAIN_DIR, train_transform, "train_clean"
    )

    print("Train feature shape:", X_train.shape)
    print("Training Logistic Regression classifier...")
    clf = LogisticRegression(max_iter=3000, solver="lbfgs")
    clf.fit(X_train, y_train)

    conditions = [
        "clean",
        "gaussian_noise_std0.05",
        "gaussian_noise_std0.10",
        "gaussian_blur_kernel5",
        "brightness_up_1.5",
        "brightness_down_0.5",
        "contrast_up_1.5",
        "contrast_down_0.5",
    ]

    summary_rows = []
    prediction_rows = []

    for condition in conditions:
        print("\nEvaluating condition:", condition)
        test_transform = get_test_transform(condition)

        X_test, y_test, _, paths = extract_features(
            encoder, TEST_DIR, test_transform, condition
        )

        y_pred = clf.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        print(f"{condition} -> Accuracy={acc:.6f}, Precision={prec:.6f}, Recall={rec:.6f}, F1={f1:.6f}")

        summary_rows.append({
            "Method": "BYOL",
            "Architecture": "MobileNetV2",
            "Model": "BYOL MobileNetV2 bs64 lr0.0005 10 epochs",
            "Condition": condition,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "Num_Test_Samples": len(y_test)
        })

        for path, true_label, pred_label in zip(paths, y_test, y_pred):
            prediction_rows.append({
                "Condition": condition,
                "Image_Path": path,
                "True_Label_Index": int(true_label),
                "Predicted_Label_Index": int(pred_label),
                "True_Class": class_names[int(true_label)],
                "Predicted_Class": class_names[int(pred_label)],
                "Correct": int(true_label == pred_label)
            })

    summary_df = pd.DataFrame(summary_rows)
    pred_df = pd.DataFrame(prediction_rows)

    summary_df.to_csv(OUTPUT_SUMMARY_CSV, index=False)
    pred_df.to_csv(OUTPUT_PREDICTIONS_CSV, index=False)

    # Plot
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    plot_df = summary_df.set_index("Condition")[metrics]

    ax = plot_df.plot(kind="bar", figsize=(13, 6))
    plt.ylim(0, 1.0)
    plt.ylabel("Score")
    plt.xlabel("Robustness Condition")
    plt.title("BYOL MobileNetV2 Robustness Test on Internal Test Set")
    plt.xticks(rotation=35, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.5)

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7, padding=2)

    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT, dpi=300)
    plt.close()

    # Package
    files_to_zip = [
        OUTPUT_SUMMARY_CSV,
        OUTPUT_PREDICTIONS_CSV,
        OUTPUT_PLOT,
        "create_byol_mobilenetv2_robustness_test.py",
        "byol_mobilenetv2_bs64_lr0005_10epochs_final_test_results.csv",
        "byol_mobilenetv2_bs64_lr0005_10epochs_train_to_val_results.csv",
    ]

    with zipfile.ZipFile(OUTPUT_PACKAGE, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files_to_zip:
            if Path(f).exists():
                zf.write(f)
                print("Added:", f)

    print("\nCreated files:")
    print(OUTPUT_SUMMARY_CSV)
    print(OUTPUT_PREDICTIONS_CSV)
    print(OUTPUT_PLOT)
    print(OUTPUT_PACKAGE)

    print("\nRobustness summary:")
    print(summary_df.to_string(index=False))

if __name__ == "__main__":
    main()

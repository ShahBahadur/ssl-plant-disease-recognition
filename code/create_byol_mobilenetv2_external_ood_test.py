import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import zipfile
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# =========================
# Configuration
# =========================
TRAIN_DIR = (__import__('os').environ.get('SSL_DATA_ROOT', str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/data/tomato_3split') + '/train')
EXTERNAL_TEST_DIR = __import__('os').environ.get('SSL_OOD_DIR', str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/data/tomato_external_ood/test')

MODEL_PATH = "byol_mobilenetv2_model_bs64_lr0005_10epochs.pth"

BATCH_SIZE = 64
NUM_WORKERS = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_SUMMARY_CSV = "byol_mobilenetv2_external_ood_summary.csv"
OUTPUT_PER_CLASS_CSV = "byol_mobilenetv2_external_ood_per_class_metrics.csv"
OUTPUT_CONFUSION_CSV = "byol_mobilenetv2_external_ood_confusion_matrix.csv"
OUTPUT_CONFUSION_PNG = "byol_mobilenetv2_external_ood_confusion_matrix_plot.png"
OUTPUT_PREDICTIONS_CSV = "byol_mobilenetv2_external_ood_predictions.csv"
OUTPUT_REPORT_TXT = "byol_mobilenetv2_external_ood_classification_report.txt"
OUTPUT_PACKAGE = "byol_mobilenetv2_external_ood_package.zip"

# =========================
# Transform
# =========================
eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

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
def extract_features(encoder, data_dir, label_name):
    dataset = datasets.ImageFolder(root=data_dir, transform=eval_transform)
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
            print(f"[{label_name}] Extracted batch {batch_idx}/{len(loader)}", flush=True)

    X = np.concatenate(features_list, axis=0)
    y = np.concatenate(labels_list, axis=0)

    return X, y, dataset.classes, paths_list

# =========================
# Main
# =========================
def main():
    print("Device:", DEVICE)
    print("BYOL MobileNetV2 external OOD testing")
    print("Model:", MODEL_PATH)
    print("Train dir:", TRAIN_DIR)
    print("External test dir:", EXTERNAL_TEST_DIR)

    encoder = load_byol_mobilenetv2_encoder(MODEL_PATH)

    print("Extracting original train features...")
    X_train, y_train, train_classes, _ = extract_features(
        encoder, TRAIN_DIR, "train"
    )

    print("Extracting external OOD test features...")
    X_ext, y_ext, ext_classes, ext_paths = extract_features(
        encoder, EXTERNAL_TEST_DIR, "external_ood"
    )

    print("Train feature shape:", X_train.shape)
    print("External OOD feature shape:", X_ext.shape)
    print("Train classes:", train_classes)
    print("External classes:", ext_classes)

    if train_classes != ext_classes:
        print("WARNING: Train and external class order/names differ.")
        print("Train classes:", train_classes)
        print("External classes:", ext_classes)

    print("Training Logistic Regression classifier on original train features...")
    clf = LogisticRegression(max_iter=3000, solver="lbfgs")
    clf.fit(X_train, y_train)

    print("Evaluating on external OOD dataset...")
    y_pred = clf.predict(X_ext)

    acc = accuracy_score(y_ext, y_pred)
    prec = precision_score(y_ext, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_ext, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_ext, y_pred, average="weighted", zero_division=0)

    print("BYOL MobileNetV2 External OOD Results")
    print(f"Accuracy : {acc:.6f}")
    print(f"Precision: {prec:.6f}")
    print(f"Recall   : {rec:.6f}")
    print(f"F1-Score : {f1:.6f}")

    # Summary CSV
    summary_df = pd.DataFrame([{
        "Method": "BYOL",
        "Architecture": "MobileNetV2",
        "Model": "BYOL MobileNetV2 bs64 lr0.0005 10 epochs",
        "Dataset": "tomato_external_ood/test",
        "Num_External_Samples": len(y_ext),
        "Accuracy": acc,
        "Precision_weighted": prec,
        "Recall_weighted": rec,
        "F1_weighted": f1
    }])
    summary_df.to_csv(OUTPUT_SUMMARY_CSV, index=False)

    # Per-class metrics
    report_dict = classification_report(
        y_ext,
        y_pred,
        target_names=ext_classes,
        output_dict=True,
        zero_division=0
    )

    per_class_rows = []
    for class_name in ext_classes:
        per_class_rows.append({
            "Class": class_name,
            "Precision": report_dict[class_name]["precision"],
            "Recall": report_dict[class_name]["recall"],
            "F1-Score": report_dict[class_name]["f1-score"],
            "Support": report_dict[class_name]["support"]
        })

    per_class_df = pd.DataFrame(per_class_rows)
    per_class_df.to_csv(OUTPUT_PER_CLASS_CSV, index=False)

    # Classification report TXT
    report_text = classification_report(
        y_ext,
        y_pred,
        target_names=ext_classes,
        zero_division=0
    )
    with open(OUTPUT_REPORT_TXT, "w") as f:
        f.write(report_text)

    # Confusion matrix
    cm = confusion_matrix(y_ext, y_pred)
    cm_df = pd.DataFrame(cm, index=ext_classes, columns=ext_classes)
    cm_df.to_csv(OUTPUT_CONFUSION_CSV)

    plt.figure(figsize=(12, 10))
    plt.imshow(cm, interpolation="nearest")
    plt.title("BYOL MobileNetV2 External OOD Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(ext_classes))
    plt.xticks(tick_marks, ext_classes, rotation=90)
    plt.yticks(tick_marks, ext_classes)
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.tight_layout()
    plt.savefig(OUTPUT_CONFUSION_PNG, dpi=300, bbox_inches="tight")
    plt.close()

    # Predictions CSV
    pred_rows = []
    for path, true_label, pred_label in zip(ext_paths, y_ext, y_pred):
        pred_rows.append({
            "Image_Path": path,
            "True_Label_Index": int(true_label),
            "Predicted_Label_Index": int(pred_label),
            "True_Class": ext_classes[int(true_label)],
            "Predicted_Class": ext_classes[int(pred_label)],
            "Correct": int(true_label == pred_label)
        })

    pred_df = pd.DataFrame(pred_rows)
    pred_df.to_csv(OUTPUT_PREDICTIONS_CSV, index=False)

    # Package
    files_to_zip = [
        OUTPUT_SUMMARY_CSV,
        OUTPUT_PER_CLASS_CSV,
        OUTPUT_CONFUSION_CSV,
        OUTPUT_CONFUSION_PNG,
        OUTPUT_PREDICTIONS_CSV,
        OUTPUT_REPORT_TXT,
        "create_byol_mobilenetv2_external_ood_test.py",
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
    print(OUTPUT_PER_CLASS_CSV)
    print(OUTPUT_CONFUSION_CSV)
    print(OUTPUT_CONFUSION_PNG)
    print(OUTPUT_PREDICTIONS_CSV)
    print(OUTPUT_REPORT_TXT)
    print(OUTPUT_PACKAGE)

    print("\nExternal OOD summary:")
    print(summary_df.to_string(index=False))

    print("\nPer-class metrics:")
    print(per_class_df.to_string(index=False))

if __name__ == "__main__":
    main()

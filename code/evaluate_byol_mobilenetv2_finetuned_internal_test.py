import os
import zipfile
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =========================
# Paths
# =========================
PROJECT_DIR = __import__('os').environ.get('SSL_PROJECT_DIR', str(__import__('pathlib').Path(__file__).resolve().parents[1]))
TEST_DIR = (__import__('os').environ.get('SSL_DATA_ROOT', str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/data/tomato_3split') + '/test')

CKPT_PATH = os.path.join(PROJECT_DIR, "byol_mobilenetv2_finetuned_best.pth")

OUT_PREFIX = "byol_mobilenetv2_finetuned_internal_test"

SUMMARY_CSV = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_summary.csv")
PRED_CSV = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_predictions.csv")
PROB_CSV = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_probabilities.csv")
REPORT_TXT = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_classification_report.txt")
CM_CSV = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_confusion_matrix.csv")
CM_PNG = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_confusion_matrix.png")
PACKAGE_ZIP = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_package.zip")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224
BATCH_SIZE = 64
NUM_WORKERS = 4

# =========================
# Data
# =========================
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std),
])

test_dataset = datasets.ImageFolder(TEST_DIR, transform=test_transform)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

# =========================
# Model
# =========================
def build_model(num_classes):
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(1280, num_classes)
    )
    return model

def short_name(name):
    return (
        name.replace("Tomato___", "")
            .replace("Bacterial_spot", "Bact. spot")
            .replace("Early_blight", "Early blight")
            .replace("Late_blight", "Late blight")
            .replace("Leaf_Mold", "Leaf mold")
            .replace("Septoria_leaf_spot", "Septoria")
            .replace("Spider_mites Two-spotted_spider_mite", "Spider mites")
            .replace("Target_Spot", "Target spot")
            .replace("Tomato_Yellow_Leaf_Curl_Virus", "TYLCV")
            .replace("Tomato_mosaic_virus", "Mosaic")
            .replace("healthy", "Healthy")
    )

@torch.no_grad()
def evaluate(model):
    model.eval()

    all_true = []
    all_pred = []
    all_prob = []

    for images, labels in test_loader:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        preds = outputs.argmax(dim=1)

        all_true.extend(labels.cpu().numpy())
        all_pred.extend(preds.cpu().numpy())
        all_prob.extend(probs.cpu().numpy())

    return np.array(all_true), np.array(all_pred), np.array(all_prob)

def plot_confusion_matrix(cm, class_names, out_path):
    labels = [short_name(c) for c in class_names]

    fig, ax = plt.subplots(figsize=(11, 9), dpi=300)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Number of images", fontsize=18)
    cbar.ax.tick_params(labelsize=15)

    ax.set_title("BYOL-MobileNetV2 Fine-Tuned Internal Test Confusion Matrix", fontsize=18, pad=16)
    ax.set_xlabel("Predicted class", fontsize=18)
    ax.set_ylabel("True class", fontsize=18)

    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))

    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=13)
    ax.set_yticklabels(labels, fontsize=13)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            if val > 0:
                ax.text(
                    j, i, str(val),
                    ha="center", va="center",
                    color="white" if val > thresh else "black",
                    fontsize=9
                )

    ax.set_ylim(len(labels) - 0.5, -0.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

def main():
    print("===== BYOL-MobileNetV2 Fine-Tuned Internal Test Evaluation =====", flush=True)
    print("Device:", DEVICE, flush=True)
    print("Checkpoint:", CKPT_PATH, flush=True)
    print("Test samples:", len(test_dataset), flush=True)

    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    class_names = ckpt["class_names"]

    if class_names != test_dataset.classes:
        raise ValueError("Checkpoint class names and test dataset class names do not match.")

    model = build_model(num_classes=len(class_names))
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(DEVICE)

    y_true, y_pred, y_prob = evaluate(model)

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    print(f"Accuracy:  {acc:.4f}", flush=True)
    print(f"Precision: {precision:.4f}", flush=True)
    print(f"Recall:    {recall:.4f}", flush=True)
    print(f"F1-score:  {f1:.4f}", flush=True)

    # Summary
    pd.DataFrame([{
        "method": "BYOL-MobileNetV2 fine-tuned",
        "evaluation": "internal_test",
        "accuracy": acc,
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_weighted": f1,
        "checkpoint": CKPT_PATH,
        "best_epoch": ckpt.get("epoch", None),
        "test_samples": len(test_dataset)
    }]).to_csv(SUMMARY_CSV, index=False)

    # Predictions
    paths = [p for p, _ in test_dataset.samples]
    pred_rows = []
    prob_rows = []

    for i in range(len(y_true)):
        pred_rows.append({
            "image_path": paths[i],
            "true_label_index": int(y_true[i]),
            "pred_label_index": int(y_pred[i]),
            "true_label_name": class_names[int(y_true[i])],
            "pred_label_name": class_names[int(y_pred[i])],
            "confidence": float(np.max(y_prob[i])),
            "correct": int(y_true[i] == y_pred[i])
        })

        row = {
            "image_path": paths[i],
            "true_label_index": int(y_true[i]),
            "pred_label_index": int(y_pred[i]),
            "true_label_name": class_names[int(y_true[i])],
            "pred_label_name": class_names[int(y_pred[i])],
        }
        for c_idx, c_name in enumerate(class_names):
            row[f"prob_{c_name}"] = float(y_prob[i, c_idx])
        prob_rows.append(row)

    pd.DataFrame(pred_rows).to_csv(PRED_CSV, index=False)
    pd.DataFrame(prob_rows).to_csv(PROB_CSV, index=False)

    # Report and confusion matrix
    report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    with open(REPORT_TXT, "w") as f:
        f.write(report)

    cm = confusion_matrix(y_true, y_pred)
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(CM_CSV)
    plot_confusion_matrix(cm, class_names, CM_PNG)

    # Package
    package_files = [
        SUMMARY_CSV,
        PRED_CSV,
        PROB_CSV,
        REPORT_TXT,
        CM_CSV,
        CM_PNG,
        CKPT_PATH,
        os.path.join(PROJECT_DIR, "byol_mobilenetv2_finetuned_history.csv"),
        os.path.join(PROJECT_DIR, "byol_mobilenetv2_finetuned_summary.csv"),
        os.path.join(PROJECT_DIR, "byol_mobilenetv2_finetuned_summary.txt"),
        os.path.join(PROJECT_DIR, "create_byol_mobilenetv2_finetune.py"),
        os.path.join(PROJECT_DIR, "evaluate_byol_mobilenetv2_finetuned_internal_test.py"),
    ]

    with zipfile.ZipFile(PACKAGE_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for f in package_files:
            if os.path.exists(f):
                z.write(f, arcname=os.path.basename(f))

    print("\nCompleted internal test evaluation.", flush=True)
    print("Saved summary:", SUMMARY_CSV, flush=True)
    print("Saved package:", PACKAGE_ZIP, flush=True)

if __name__ == "__main__":
    main()

import os
import time
import random
import zipfile
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from torchvision import datasets, transforms, models
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

# =========================
# Paths and settings
# =========================
PROJECT_DIR = __import__('os').environ.get('SSL_PROJECT_DIR', str(__import__('pathlib').Path(__file__).resolve().parents[1]))
DATA_ROOT = __import__('os').environ.get('SSL_DATA_ROOT', str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/data/tomato_3split')

TRAIN_DIR = os.path.join(DATA_ROOT, "train")
VAL_DIR = os.path.join(DATA_ROOT, "val")

PRETRAINED_CKPT = os.path.join(PROJECT_DIR, "byol_mobilenetv2_model_bs64_lr0005_10epochs.pth")

OUT_PREFIX = "byol_mobilenetv2_finetuned"
BEST_CKPT = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_best.pth")
LAST_CKPT = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_last.pth")
HISTORY_CSV = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_history.csv")
VAL_PRED_CSV = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_val_predictions.csv")
VAL_REPORT_TXT = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_val_classification_report.txt")
VAL_CM_CSV = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_val_confusion_matrix.csv")
SUMMARY_CSV = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_summary.csv")
LOG_TXT = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_summary.txt")

SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 64
EPOCHS = 10
NUM_WORKERS = 4

LR_ENCODER = 1e-4
LR_CLASSIFIER = 1e-3
WEIGHT_DECAY = 1e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# Reproducibility
# =========================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# =========================
# Data
# =========================
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.20, hue=0.05),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std),
])

train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
val_dataset = datasets.ImageFolder(VAL_DIR, transform=eval_transform)

class_names = train_dataset.classes
num_classes = len(class_names)

if class_names != val_dataset.classes:
    raise ValueError("Train and validation class names do not match.")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

# =========================
# Model
# =========================
def build_finetune_model():
    checkpoint = torch.load(PRETRAINED_CKPT, map_location="cpu")

    if "encoder_state_dict" not in checkpoint:
        raise KeyError("Checkpoint does not contain encoder_state_dict.")

    model = models.mobilenet_v2(weights=None)

    # Load BYOL pretrained encoder exactly as used in previous feature extraction.
    model.classifier = nn.Identity()
    model.load_state_dict(checkpoint["encoder_state_dict"], strict=True)

    # Attach supervised 10-class classifier for fine-tuning.
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(1280, num_classes)
    )

    return model

model = build_finetune_model().to(DEVICE)

criterion = nn.CrossEntropyLoss()

encoder_params = []
classifier_params = []

for name, param in model.named_parameters():
    if name.startswith("classifier"):
        classifier_params.append(param)
    else:
        encoder_params.append(param)

optimizer = optim.AdamW(
    [
        {"params": encoder_params, "lr": LR_ENCODER},
        {"params": classifier_params, "lr": LR_CLASSIFIER},
    ],
    weight_decay=WEIGHT_DECAY
)

scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

# =========================
# Train and evaluate
# =========================
def train_one_epoch(epoch):
    model.train()
    total_loss = 0.0
    all_true = []
    all_pred = []

    for images, labels in train_loader:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda")):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)

        preds = outputs.argmax(dim=1)
        all_true.extend(labels.detach().cpu().numpy())
        all_pred.extend(preds.detach().cpu().numpy())

    avg_loss = total_loss / len(train_dataset)
    acc = accuracy_score(all_true, all_pred)
    return avg_loss, acc


@torch.no_grad()
def evaluate(loader, dataset):
    model.eval()
    total_loss = 0.0
    all_true = []
    all_pred = []
    all_prob = []
    all_paths = []

    for images, labels in loader:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)
        probs = torch.softmax(outputs, dim=1)
        preds = outputs.argmax(dim=1)

        total_loss += loss.item() * images.size(0)

        all_true.extend(labels.cpu().numpy())
        all_pred.extend(preds.cpu().numpy())
        all_prob.extend(probs.cpu().numpy())

    avg_loss = total_loss / len(dataset)
    acc = accuracy_score(all_true, all_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_true, all_pred, average="weighted", zero_division=0
    )

    return avg_loss, acc, precision, recall, f1, np.array(all_true), np.array(all_pred), np.array(all_prob)


def save_checkpoint(path, epoch, val_acc, val_f1):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "num_classes": num_classes,
            "val_acc": val_acc,
            "val_f1": val_f1,
            "pretrained_checkpoint": PRETRAINED_CKPT,
            "architecture": "MobileNetV2",
            "method": "BYOL fine-tuned",
            "img_size": IMG_SIZE,
            "batch_size": BATCH_SIZE,
            "lr_encoder": LR_ENCODER,
            "lr_classifier": LR_CLASSIFIER,
            "weight_decay": WEIGHT_DECAY,
        },
        path
    )


def main():
    print("===== BYOL-MobileNetV2 Fine-tuning =====", flush=True)
    print("Device:", DEVICE, flush=True)
    print("Train samples:", len(train_dataset), flush=True)
    print("Val samples:", len(val_dataset), flush=True)
    print("Classes:", num_classes, flush=True)
    for i, c in enumerate(class_names):
        print(i, c, flush=True)

    history = []
    best_val_acc = -1.0
    best_epoch = -1
    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        train_loss, train_acc = train_one_epoch(epoch)
        val_loss, val_acc, val_prec, val_rec, val_f1, y_true, y_pred, y_prob = evaluate(val_loader, val_dataset)

        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_precision_weighted": val_prec,
            "val_recall_weighted": val_rec,
            "val_f1_weighted": val_f1,
            "lr_encoder": optimizer.param_groups[0]["lr"],
            "lr_classifier": optimizer.param_groups[1]["lr"],
            "epoch_time_sec": time.time() - epoch_start,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(HISTORY_CSV, index=False)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss {train_loss:.4f} Acc {train_acc:.4f} | "
            f"Val Loss {val_loss:.4f} Acc {val_acc:.4f} "
            f"Prec {val_prec:.4f} Rec {val_rec:.4f} F1 {val_f1:.4f} | "
            f"Time {row['epoch_time_sec']:.1f}s",
            flush=True
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            save_checkpoint(BEST_CKPT, epoch, val_acc, val_f1)
            print(f"Saved new best checkpoint: {BEST_CKPT}", flush=True)

    save_checkpoint(LAST_CKPT, EPOCHS, val_acc, val_f1)

    # Load best model and save final validation predictions/report
    best = torch.load(BEST_CKPT, map_location=DEVICE)
    model.load_state_dict(best["model_state_dict"])
    val_loss, val_acc, val_prec, val_rec, val_f1, y_true, y_pred, y_prob = evaluate(val_loader, val_dataset)

    rows = []
    paths = [p for p, _ in val_dataset.samples]
    for i in range(len(y_true)):
        rows.append({
            "image_path": paths[i],
            "true_label_index": int(y_true[i]),
            "pred_label_index": int(y_pred[i]),
            "true_label_name": class_names[int(y_true[i])],
            "pred_label_name": class_names[int(y_pred[i])],
            "confidence": float(np.max(y_prob[i])),
            "correct": int(y_true[i] == y_pred[i])
        })

    pd.DataFrame(rows).to_csv(VAL_PRED_CSV, index=False)

    report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    with open(VAL_REPORT_TXT, "w") as f:
        f.write(report)

    cm = confusion_matrix(y_true, y_pred)
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(VAL_CM_CSV)

    total_time = time.time() - start_time

    summary = pd.DataFrame([{
        "method": "BYOL-MobileNetV2 fine-tuned",
        "best_epoch": best_epoch,
        "val_accuracy": val_acc,
        "val_precision_weighted": val_prec,
        "val_recall_weighted": val_rec,
        "val_f1_weighted": val_f1,
        "total_time_sec": total_time,
        "best_checkpoint": BEST_CKPT
    }])
    summary.to_csv(SUMMARY_CSV, index=False)

    with open(LOG_TXT, "w") as f:
        f.write("BYOL-MobileNetV2 fine-tuning completed.\n")
        f.write(f"Best epoch: {best_epoch}\n")
        f.write(f"Validation accuracy: {val_acc:.4f}\n")
        f.write(f"Validation precision: {val_prec:.4f}\n")
        f.write(f"Validation recall: {val_rec:.4f}\n")
        f.write(f"Validation F1: {val_f1:.4f}\n")
        f.write(f"Best checkpoint: {BEST_CKPT}\n")
        f.write(f"Total time seconds: {total_time:.2f}\n")

    print("\nCompleted BYOL-MobileNetV2 fine-tuning.", flush=True)
    print(f"Best epoch: {best_epoch}", flush=True)
    print(f"Validation accuracy: {val_acc:.4f}", flush=True)
    print(f"Validation F1: {val_f1:.4f}", flush=True)
    print(f"Saved best checkpoint: {BEST_CKPT}", flush=True)
    print(f"Saved history: {HISTORY_CSV}", flush=True)


if __name__ == "__main__":
    main()

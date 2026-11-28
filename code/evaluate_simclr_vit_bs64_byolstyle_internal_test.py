import os
import zipfile
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

import timm


PROJECT_DIR = __import__('os').environ.get('SSL_PROJECT_DIR', str(__import__('pathlib').Path(__file__).resolve().parents[1]))
DATA_ROOT = __import__('os').environ.get('SSL_DATA_ROOT', str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/data/tomato_3split')
TEST_DIR = os.path.join(DATA_ROOT, "test")

CKPT_PATH = os.path.join(PROJECT_DIR, "simclr_vit_bs64_byolstyle_finetuned_best.pth")

OUT_PREFIX = "simclr_vit_bs64_byolstyle_finetuned_internal_test"
SUMMARY_CSV = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_summary.csv")
PRED_CSV = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_predictions.csv")
PROB_CSV = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_probabilities.csv")
REPORT_TXT = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_classification_report.txt")
CM_CSV = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_confusion_matrix.csv")
PACKAGE_ZIP = os.path.join(PROJECT_DIR, f"{OUT_PREFIX}_package.zip")

IMG_SIZE = 224
BATCH_SIZE = 8
NUM_WORKERS = 4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std),
])

test_dataset = datasets.ImageFolder(TEST_DIR, transform=transform)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

class_names = test_dataset.classes
num_classes = len(class_names)


class SimCLRViTFineTune(nn.Module):
    def __init__(self, num_classes):
        super(SimCLRViTFineTune, self).__init__()

        self.backbone = timm.create_model(
            "vit_base_patch16_224",
            pretrained=False,
            num_classes=0
        )

        feature_dim = self.backbone.num_features

        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(feature_dim, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits


model = SimCLRViTFineTune(num_classes).to(DEVICE)

ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
model.load_state_dict(ckpt["model_state_dict"], strict=True)
model.eval()


@torch.no_grad()
def evaluate():
    all_true = []
    all_pred = []
    all_prob = []

    for images, labels in test_loader:
        images = images.to(DEVICE, non_blocking=True)

        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        preds = outputs.argmax(dim=1)

        all_true.extend(labels.numpy())
        all_pred.extend(preds.cpu().numpy())
        all_prob.extend(probs.cpu().numpy())

    y_true = np.array(all_true)
    y_pred = np.array(all_pred)
    y_prob = np.array(all_prob)

    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    return acc, prec, rec, f1, y_true, y_pred, y_prob


acc, prec, rec, f1, y_true, y_pred, y_prob = evaluate()

paths = [p for p, _ in test_dataset.samples]

pred_rows = []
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

pd.DataFrame(pred_rows).to_csv(PRED_CSV, index=False)

prob_df = pd.DataFrame(y_prob, columns=class_names)
prob_df.insert(0, "image_path", paths)
prob_df.insert(1, "true_label_name", [class_names[int(i)] for i in y_true])
prob_df.insert(2, "pred_label_name", [class_names[int(i)] for i in y_pred])
prob_df.to_csv(PROB_CSV, index=False)

report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
with open(REPORT_TXT, "w") as f:
    f.write(report)

cm = confusion_matrix(y_true, y_pred)
pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(CM_CSV)

summary = pd.DataFrame([{
    "method": "SimCLR-ViT-bs64 BYOL-style fine-tuned",
    "split": "internal_test",
    "accuracy": acc,
    "precision_weighted": prec,
    "recall_weighted": rec,
    "f1_weighted": f1,
    "checkpoint": CKPT_PATH,
    "best_val_epoch": ckpt.get("epoch", "unknown"),
    "best_val_accuracy": ckpt.get("val_acc", "unknown"),
    "best_val_f1": ckpt.get("val_f1", "unknown"),
    "num_test_images": len(test_dataset)
}])
summary.to_csv(SUMMARY_CSV, index=False)

with zipfile.ZipFile(PACKAGE_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for fpath in [SUMMARY_CSV, PRED_CSV, PROB_CSV, REPORT_TXT, CM_CSV]:
        z.write(fpath, arcname=os.path.basename(fpath))

print("===== SimCLR-ViT-bs64 BYOL-style Fine-tuned Internal Test =====")
print("Checkpoint:", CKPT_PATH)
print("Best validation epoch:", ckpt.get("epoch", "unknown"))
print("Best validation accuracy:", ckpt.get("val_acc", "unknown"))
print("Test images:", len(test_dataset))
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1-score:  {f1:.4f}")
print("Saved summary:", SUMMARY_CSV)
print("Saved package:", PACKAGE_ZIP)

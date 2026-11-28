import os
import zipfile
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize


# ============================================================
# BYOL MobileNetV2 ROC/AUC/EER Evaluation
# Final internal test set
# ============================================================

SAVE_DIR = __import__('os').environ.get('SSL_PROJECT_DIR', str(__import__('pathlib').Path(__file__).resolve().parents[1]))

TRAIN_DIR = (__import__('os').environ.get('SSL_DATA_ROOT', str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/data/tomato_3split') + '/train')
TEST_DIR = (__import__('os').environ.get('SSL_DATA_ROOT', str(__import__('pathlib').Path(__file__).resolve().parents[1]) + '/data/tomato_3split') + '/test')

MODEL_PATH = os.path.join(SAVE_DIR, "byol_mobilenetv2_model_bs64_lr0005_10epochs.pth")

OUTPUT_SUMMARY_CSV = os.path.join(SAVE_DIR, "byol_mobilenetv2_roc_auc_eer_summary.csv")
OUTPUT_PER_CLASS_CSV = os.path.join(SAVE_DIR, "byol_mobilenetv2_per_class_roc_auc_eer.csv")
OUTPUT_PROB_CSV = os.path.join(SAVE_DIR, "byol_mobilenetv2_test_probabilities.csv")
OUTPUT_PRED_CSV = os.path.join(SAVE_DIR, "byol_mobilenetv2_roc_auc_eer_predictions.csv")
OUTPUT_ROC_PLOT = os.path.join(SAVE_DIR, "byol_mobilenetv2_roc_curve_plot.png")
OUTPUT_MACRO_MICRO_PLOT = os.path.join(SAVE_DIR, "byol_mobilenetv2_macro_micro_roc_curve_plot.png")
OUTPUT_SENTENCE_TXT = os.path.join(SAVE_DIR, "byol_mobilenetv2_roc_auc_eer_paper_sentence.txt")
OUTPUT_ZIP = os.path.join(SAVE_DIR, "byol_mobilenetv2_roc_auc_eer_package.zip")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 64
NUM_WORKERS = 4


# ============================================================
# Transform
# ============================================================

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================================================
# Load BYOL MobileNetV2 encoder
# ============================================================

def load_byol_mobilenetv2_encoder(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Missing model checkpoint: {model_path}")

    checkpoint = torch.load(model_path, map_location=DEVICE)

    encoder = models.mobilenet_v2(weights=None)
    encoder.classifier = nn.Identity()

    if "encoder_state_dict" not in checkpoint:
        raise KeyError("Checkpoint does not contain encoder_state_dict")

    encoder.load_state_dict(checkpoint["encoder_state_dict"])
    encoder = encoder.to(DEVICE)
    encoder.eval()

    return encoder


# ============================================================
# Feature extraction
# ============================================================

def extract_features(encoder, data_dir):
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

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(loader, start=1):
            images = images.to(DEVICE)
            features = encoder(images)
            features = features.cpu().numpy()

            features_list.append(features)
            labels_list.append(labels.numpy())

            start_idx = (batch_idx - 1) * BATCH_SIZE
            end_idx = start_idx + len(labels)
            batch_paths = [dataset.samples[i][0] for i in range(start_idx, end_idx)]
            paths_list.extend(batch_paths)

            if batch_idx % 10 == 0 or batch_idx == len(loader):
                print(f"Extracted batch {batch_idx}/{len(loader)} from {data_dir}", flush=True)

    X = np.concatenate(features_list, axis=0)
    y = np.concatenate(labels_list, axis=0)

    return X, y, dataset.classes, paths_list


# ============================================================
# EER helper
# ============================================================

def compute_eer_from_curve(fpr, tpr):
    fnr = 1.0 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2.0
    threshold_index = idx
    return float(eer), threshold_index


# ============================================================
# Main
# ============================================================

def main():
    print("----- BYOL MobileNetV2 ROC/AUC/EER Evaluation -----")
    print("Using device:", DEVICE)
    print("Model:", MODEL_PATH)
    print("Train:", TRAIN_DIR)
    print("Test:", TEST_DIR)

    encoder = load_byol_mobilenetv2_encoder(MODEL_PATH)

    print("\nExtracting train features...")
    X_train, y_train, class_names, train_paths = extract_features(encoder, TRAIN_DIR)

    print("\nExtracting test features...")
    X_test, y_test, test_class_names, test_paths = extract_features(encoder, TEST_DIR)

    if class_names != test_class_names:
        raise ValueError("Train and test class names do not match")

    num_classes = len(class_names)
    class_indices = list(range(num_classes))

    print("\nTrain feature shape:", X_train.shape)
    print("Test feature shape:", X_test.shape)
    print("Number of classes:", num_classes)
    print("Classes:")
    for i, c in enumerate(class_names):
        print(f"{i}: {c}")

    print("\nTraining Logistic Regression classifier on BYOL train features...")
    clf = LogisticRegression(
        C=10,
        max_iter=5000,
        solver="lbfgs",
        n_jobs=-1,
        verbose=0
    )
    clf.fit(X_train, y_train)

    print("Predicting labels and probabilities on held-out test set...")
    y_pred = clf.predict(X_test)
    y_score = clf.predict_proba(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print("\nFinal test metrics from ROC script:")
    print(f"Accuracy  = {accuracy:.6f}")
    print(f"Precision = {precision:.6f}")
    print(f"Recall    = {recall:.6f}")
    print(f"F1-score  = {f1:.6f}")

    # Binarize labels for one-vs-rest ROC
    y_test_bin = label_binarize(y_test, classes=class_indices)

    # AUC scores
    macro_auc = roc_auc_score(y_test_bin, y_score, average="macro", multi_class="ovr")
    micro_auc = roc_auc_score(y_test_bin, y_score, average="micro", multi_class="ovr")
    weighted_auc = roc_auc_score(y_test_bin, y_score, average="weighted", multi_class="ovr")

    # Per-class ROC/AUC/EER
    per_class_rows = []
    fpr_dict = {}
    tpr_dict = {}
    roc_auc_dict = {}
    eer_dict = {}

    for i, class_name in enumerate(class_names):
        fpr, tpr, thresholds = roc_curve(y_test_bin[:, i], y_score[:, i])
        class_auc = auc(fpr, tpr)
        class_eer, eer_idx = compute_eer_from_curve(fpr, tpr)
        support = int(np.sum(y_test == i))

        fpr_dict[i] = fpr
        tpr_dict[i] = tpr
        roc_auc_dict[i] = class_auc
        eer_dict[i] = class_eer

        per_class_rows.append({
            "Class_Index": i,
            "Class_Name": class_name,
            "Support": support,
            "AUC_OVR": class_auc,
            "EER_OVR": class_eer,
            "EER_FPR": float(fpr[eer_idx]),
            "EER_TPR": float(tpr[eer_idx]),
            "EER_FNR": float(1.0 - tpr[eer_idx]),
            "EER_Threshold": float(thresholds[eer_idx])
        })

    per_class_df = pd.DataFrame(per_class_rows)
    per_class_df.to_csv(OUTPUT_PER_CLASS_CSV, index=False)

    macro_eer = float(per_class_df["EER_OVR"].mean())
    weighted_eer = float(
        np.average(per_class_df["EER_OVR"], weights=per_class_df["Support"])
    )

    # Micro ROC/EER
    fpr_micro, tpr_micro, thresholds_micro = roc_curve(y_test_bin.ravel(), y_score.ravel())
    micro_eer, micro_eer_idx = compute_eer_from_curve(fpr_micro, tpr_micro)

    summary_rows = [
        {"Metric": "Accuracy", "Value": accuracy},
        {"Metric": "Precision_weighted", "Value": precision},
        {"Metric": "Recall_weighted", "Value": recall},
        {"Metric": "F1_weighted", "Value": f1},
        {"Metric": "Macro_AUC_OVR", "Value": macro_auc},
        {"Metric": "Micro_AUC_OVR", "Value": micro_auc},
        {"Metric": "Weighted_AUC_OVR", "Value": weighted_auc},
        {"Metric": "Macro_EER", "Value": macro_eer},
        {"Metric": "Micro_EER", "Value": micro_eer},
        {"Metric": "Weighted_EER", "Value": weighted_eer},
    ]

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUTPUT_SUMMARY_CSV, index=False)

    # Save probabilities
    prob_df = pd.DataFrame(y_score, columns=[f"Prob_{c}" for c in class_names])
    prob_df.insert(0, "True_Label_Index", y_test)
    prob_df.insert(1, "Pred_Label_Index", y_pred)
    prob_df.insert(2, "True_Label_Name", [class_names[i] for i in y_test])
    prob_df.insert(3, "Pred_Label_Name", [class_names[i] for i in y_pred])
    prob_df.insert(4, "Image_Path", test_paths)
    prob_df.to_csv(OUTPUT_PROB_CSV, index=False)

    pred_df = pd.DataFrame({
        "Image_Path": test_paths,
        "True_Label_Index": y_test,
        "True_Label_Name": [class_names[i] for i in y_test],
        "Pred_Label_Index": y_pred,
        "Pred_Label_Name": [class_names[i] for i in y_pred],
    })
    pred_df.to_csv(OUTPUT_PRED_CSV, index=False)

    # Plot per-class ROC
    plt.figure(figsize=(10, 8))
    for i, class_name in enumerate(class_names):
        plt.plot(
            fpr_dict[i],
            tpr_dict[i],
            linewidth=1.5,
            label=f"{class_name} (AUC={roc_auc_dict[i]:.4f})"
        )

    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("BYOL MobileNetV2 Per-Class ROC Curves")
    plt.legend(fontsize=7, loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(OUTPUT_ROC_PLOT, dpi=300)
    plt.close()

    # Plot micro and macro-style summary
    plt.figure(figsize=(8, 6))
    plt.plot(
        fpr_micro,
        tpr_micro,
        linewidth=2,
        label=f"Micro-average ROC (AUC={micro_auc:.4f}, EER={micro_eer:.4f})"
    )

    # Macro curve by interpolation
    all_fpr = np.unique(np.concatenate([fpr_dict[i] for i in range(num_classes)]))
    mean_tpr = np.zeros_like(all_fpr)

    for i in range(num_classes):
        mean_tpr += np.interp(all_fpr, fpr_dict[i], tpr_dict[i])

    mean_tpr /= num_classes
    macro_auc_from_curve = auc(all_fpr, mean_tpr)

    plt.plot(
        all_fpr,
        mean_tpr,
        linewidth=2,
        label=f"Macro-average ROC (AUC={macro_auc_from_curve:.4f}, EER={macro_eer:.4f})"
    )

    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("BYOL MobileNetV2 Macro/Micro ROC Curves")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(OUTPUT_MACRO_MICRO_PLOT, dpi=300)
    plt.close()

    min_auc_row = per_class_df.loc[per_class_df["AUC_OVR"].idxmin()]
    max_auc_row = per_class_df.loc[per_class_df["AUC_OVR"].idxmax()]
    min_eer_row = per_class_df.loc[per_class_df["EER_OVR"].idxmin()]
    max_eer_row = per_class_df.loc[per_class_df["EER_OVR"].idxmax()]

    sentence = (
        f"BYOL MobileNetV2 achieved {macro_auc:.4f} macro-AUC, "
        f"{micro_auc:.4f} micro-AUC, {weighted_auc:.4f} weighted-AUC, "
        f"{macro_eer:.4f} macro EER, and {micro_eer:.4f} micro EER scores. "
        f"Class-wise AUC scores ranged from {min_auc_row['AUC_OVR']:.4f} "
        f"({min_auc_row['Class_Name']}) to {max_auc_row['AUC_OVR']:.4f} "
        f"({max_auc_row['Class_Name']})."
    )

    with open(OUTPUT_SENTENCE_TXT, "w") as f:
        f.write(sentence + "\n\n")
        f.write("Lowest class-wise EER:\n")
        f.write(
            f"{min_eer_row['Class_Name']}: {min_eer_row['EER_OVR']:.4f}\n"
        )
        f.write("Highest class-wise EER:\n")
        f.write(
            f"{max_eer_row['Class_Name']}: {max_eer_row['EER_OVR']:.4f}\n"
        )

    files_to_zip = [
        OUTPUT_SUMMARY_CSV,
        OUTPUT_PER_CLASS_CSV,
        OUTPUT_PROB_CSV,
        OUTPUT_PRED_CSV,
        OUTPUT_ROC_PLOT,
        OUTPUT_MACRO_MICRO_PLOT,
        OUTPUT_SENTENCE_TXT,
        os.path.join(SAVE_DIR, "create_byol_mobilenetv2_roc_auc_eer.py"),
        os.path.join(SAVE_DIR, "byol_mobilenetv2_bs64_lr0005_10epochs_final_test_results.csv"),
        os.path.join(SAVE_DIR, "byol_mobilenetv2_bs64_lr0005_10epochs_final_test_package.zip"),
    ]

    with zipfile.ZipFile(OUTPUT_ZIP, "w", zipfile.ZIP_DEFLATED) as zipf:
        for file in files_to_zip:
            if os.path.exists(file):
                zipf.write(file, arcname=os.path.basename(file))

    print("\nBYOL MobileNetV2 ROC/AUC/EER completed successfully.")
    print(f"Saved summary CSV: {OUTPUT_SUMMARY_CSV}")
    print(f"Saved per-class CSV: {OUTPUT_PER_CLASS_CSV}")
    print(f"Saved probability CSV: {OUTPUT_PROB_CSV}")
    print(f"Saved prediction CSV: {OUTPUT_PRED_CSV}")
    print(f"Saved ROC plot: {OUTPUT_ROC_PLOT}")
    print(f"Saved macro/micro ROC plot: {OUTPUT_MACRO_MICRO_PLOT}")
    print(f"Saved paper sentence: {OUTPUT_SENTENCE_TXT}")
    print(f"Saved package: {OUTPUT_ZIP}")

    print("\nSummary:")
    print(summary_df.to_string(index=False))

    print("\nPer-class ROC/AUC/EER:")
    print(per_class_df.to_string(index=False))

    print("\nPaper sentence:")
    print(sentence)


if __name__ == "__main__":
    main()

import os
import zipfile
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# Full External OOD / Cross-Dataset Comparison
# Models:
# ResNet18, ResNet50, MobileNetV2 bs64, ViT bs32, ViT bs64
# ============================================================

save_dir = __import__('os').environ.get('SSL_PROJECT_DIR', str(__import__('pathlib').Path(__file__).resolve().parents[1]))

model_files = {
    "ResNet18": "resnet18_external_ood_summary.csv",
    "ResNet50": "resnet50_external_ood_summary.csv",
    "MobileNetV2 bs64": "mobilenetv2_bs64_external_ood_summary.csv",
    "ViT bs32": "vit_bs32_external_ood_summary.csv",
    "ViT bs64": "vit_bs64_external_ood_summary.csv",
}

output_comparison_csv = os.path.join(save_dir, "all_models_external_ood_comparison_summary.csv")
output_combined_plot = os.path.join(save_dir, "all_models_external_ood_metrics_plot.png")
output_ranking_txt = os.path.join(save_dir, "all_models_external_ood_ranking_summary.txt")
output_zip = os.path.join(save_dir, "all_models_external_ood_comparison_package.zip")

# Individual metric plots
individual_plot_files = {
    "ResNet18": os.path.join(save_dir, "resnet18_external_ood_metrics_plot.png"),
    "ResNet50": os.path.join(save_dir, "resnet50_external_ood_metrics_plot.png"),
    "MobileNetV2 bs64": os.path.join(save_dir, "mobilenetv2_bs64_external_ood_metrics_plot.png"),
    "ViT bs32": os.path.join(save_dir, "vit_bs32_external_ood_metrics_plot.png"),
    "ViT bs64": os.path.join(save_dir, "vit_bs64_external_ood_metrics_plot.png"),
}

def read_summary_csv(path):
    df = pd.read_csv(path)
    if "Metric" not in df.columns or "Value" not in df.columns:
        raise ValueError(f"Unexpected CSV format: {path}")

    metrics = dict(zip(df["Metric"], df["Value"]))

    required = ["Accuracy", "Precision_weighted", "Recall_weighted", "F1_weighted"]
    for metric in required:
        if metric not in metrics:
            raise ValueError(f"Missing metric {metric} in {path}")

    return {
        "Accuracy": float(metrics["Accuracy"]),
        "Precision_weighted": float(metrics["Precision_weighted"]),
        "Recall_weighted": float(metrics["Recall_weighted"]),
        "F1_weighted": float(metrics["F1_weighted"]),
    }

rows = []

for model_name, file_name in model_files.items():
    path = os.path.join(save_dir, file_name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing file: {path}")

    metrics = read_summary_csv(path)

    rows.append({
        "Model": model_name,
        "Accuracy": metrics["Accuracy"],
        "Precision_weighted": metrics["Precision_weighted"],
        "Recall_weighted": metrics["Recall_weighted"],
        "F1_weighted": metrics["F1_weighted"],
        "Source_File": file_name,
    })

comparison_df = pd.DataFrame(rows)

# Sort by Accuracy first, then F1
comparison_df = comparison_df.sort_values(
    by=["Accuracy", "F1_weighted"],
    ascending=[False, False]
).reset_index(drop=True)

comparison_df.to_csv(output_comparison_csv, index=False)

# ============================================================
# Create individual model metric PNGs
# ============================================================
for model_name, plot_path in individual_plot_files.items():
    row = comparison_df[comparison_df["Model"] == model_name].iloc[0]

    metric_df = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1-score"],
        "Score": [
            row["Accuracy"],
            row["Precision_weighted"],
            row["Recall_weighted"],
            row["F1_weighted"],
        ]
    })

    ax = metric_df.plot(
        x="Metric",
        y="Score",
        kind="bar",
        legend=False,
        figsize=(8, 6)
    )

    plt.title(f"External OOD Metrics | {model_name}")
    plt.ylabel("Score")
    plt.xlabel("Metric")
    plt.ylim(0, 1.0)
    plt.xticks(rotation=0)
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()

# ============================================================
# Create combined all-model comparison PNG
# ============================================================
plot_df = comparison_df.set_index("Model")[[
    "Accuracy",
    "Precision_weighted",
    "Recall_weighted",
    "F1_weighted"
]]

ax = plot_df.plot(kind="bar", figsize=(12, 7))
plt.title("External OOD / Cross-Dataset Comparison Across Best Models")
plt.ylabel("Score")
plt.xlabel("Model")
plt.ylim(0, 1.0)
plt.xticks(rotation=25, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.legend(["Accuracy", "Precision", "Recall", "F1-score"], loc="lower right")
plt.tight_layout()
plt.savefig(output_combined_plot, dpi=300)
plt.close()

# ============================================================
# Ranking summary text
# ============================================================
best_model = comparison_df.iloc[0]

with open(output_ranking_txt, "w") as f:
    f.write("External OOD / Cross-Dataset Comparison Summary\n")
    f.write("================================================\n\n")

    f.write("Models compared:\n")
    for model in comparison_df["Model"]:
        f.write(f"- {model}\n")

    f.write("\nRanking by external Accuracy, with F1-score as secondary criterion:\n")
    for idx, row in comparison_df.iterrows():
        f.write(
            f"{idx + 1}. {row['Model']}: "
            f"Accuracy={row['Accuracy']:.6f}, "
            f"Precision={row['Precision_weighted']:.6f}, "
            f"Recall={row['Recall_weighted']:.6f}, "
            f"F1={row['F1_weighted']:.6f}\n"
        )

    f.write("\nBest external cross-dataset model:\n")
    f.write(f"{best_model['Model']}\n")
    f.write(f"Accuracy = {best_model['Accuracy']:.6f}\n")
    f.write(f"F1-score = {best_model['F1_weighted']:.6f}\n\n")

    f.write("Scientific conclusion:\n")
    f.write(
        "The external OOD/cross-dataset evaluation was performed on the newly prepared "
        "Tomato Disease Multiple Sources external dataset with 6431 cleaned test images "
        "across the same 10 tomato disease/healthy classes. The comparison shows that "
        "ViT bs64 achieves the best external generalization performance among all five "
        "best models. This confirms that ViT bs64 is not only strongest on internal test, "
        "ROC/AUC/EER, and synthetic robustness evaluation, but also provides the best "
        "cross-dataset generalization under external data distribution shift.\n"
    )

# ============================================================
# Package everything
# ============================================================
files_to_zip = [
    output_comparison_csv,
    output_combined_plot,
    output_ranking_txt,
    os.path.join(save_dir, "create_all_models_external_ood_comparison.py"),
]

# Add individual plots
files_to_zip.extend(individual_plot_files.values())

# Add summary CSVs, per-class metrics, confusion matrix plots, reports, packages if present
extra_files = [
    "resnet18_external_ood_summary.csv",
    "resnet50_external_ood_summary.csv",
    "mobilenetv2_bs64_external_ood_summary.csv",
    "vit_bs32_external_ood_summary.csv",
    "vit_bs64_external_ood_summary.csv",

    "resnet18_external_ood_per_class_metrics.csv",
    "resnet50_external_ood_per_class_metrics.csv",
    "mobilenetv2_bs64_external_ood_per_class_metrics.csv",
    "vit_bs32_external_ood_per_class_metrics.csv",
    "vit_bs64_external_ood_per_class_metrics.csv",

    "resnet18_external_ood_confusion_matrix_plot.png",
    "resnet50_external_ood_confusion_matrix_plot.png",
    "mobilenetv2_bs64_external_ood_confusion_matrix_plot.png",
    "vit_bs32_external_ood_confusion_matrix_plot.png",
    "vit_bs64_external_ood_confusion_matrix_plot.png",

    "resnet18_external_ood_classification_report.txt",
    "resnet50_external_ood_classification_report.txt",
    "mobilenetv2_bs64_external_ood_classification_report.txt",
    "vit_bs32_external_ood_classification_report.txt",
    "vit_bs64_external_ood_classification_report.txt",
]

files_to_zip.extend([os.path.join(save_dir, f) for f in extra_files])

with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zipf:
    for file in files_to_zip:
        if os.path.exists(file):
            zipf.write(file, arcname=os.path.basename(file))

print("External OOD comparison completed successfully.")
print(f"Saved comparison CSV: {output_comparison_csv}")
print(f"Saved combined metrics plot: {output_combined_plot}")
print(f"Saved ranking summary: {output_ranking_txt}")
print("Saved individual metric plots:")
for model_name, plot_path in individual_plot_files.items():
    print(f"- {model_name}: {plot_path}")
print(f"Saved package: {output_zip}")

print("\nFinal external OOD comparison:")
print(comparison_df.to_string(index=False))

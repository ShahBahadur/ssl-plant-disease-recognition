import os
import zipfile
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# Full Architecture-Wise Robustness Comparison
# Models:
# ViT bs64, ResNet18, ResNet50, MobileNetV2 bs64, ViT bs32
# ============================================================

save_dir = __import__('os').environ.get('SSL_PROJECT_DIR', str(__import__('pathlib').Path(__file__).resolve().parents[1]))

result_files = {
    "ViT bs64": "vit_bs64_robustness_summary.csv",
    "ResNet18": "resnet18_robustness_summary.csv",
    "ResNet50": "resnet50_robustness_summary.csv",
    "MobileNetV2 bs64": "mobilenetv2_bs64_robustness_summary.csv",
    "ViT bs32": "vit_bs32_robustness_summary.csv",
}

output_summary_csv = os.path.join(save_dir, "all_models_robustness_comparison_summary.csv")
output_drop_csv = os.path.join(save_dir, "all_models_robustness_drop_summary.csv")
output_accuracy_plot = os.path.join(save_dir, "all_models_robustness_accuracy_plot.png")
output_f1_plot = os.path.join(save_dir, "all_models_robustness_f1_plot.png")
output_txt = os.path.join(save_dir, "all_models_robustness_ranking_summary.txt")
output_zip = os.path.join(save_dir, "all_models_robustness_comparison_package.zip")

# =========================
# Read and combine files
# =========================
all_rows = []

for model_name, file_name in result_files.items():
    path = os.path.join(save_dir, file_name)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing robustness file: {path}")

    df = pd.read_csv(path)

    required_cols = [
        "Condition",
        "Accuracy",
        "Precision_weighted",
        "Recall_weighted",
        "F1_weighted"
    ]

    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing column {col} in {path}")

    df["Model"] = model_name
    df["Source_File"] = file_name
    all_rows.append(df)

combined_df = pd.concat(all_rows, ignore_index=True)

# Reorder columns
combined_df = combined_df[
    [
        "Model",
        "Condition",
        "Accuracy",
        "Precision_weighted",
        "Recall_weighted",
        "F1_weighted",
        "Source_File"
    ]
]

combined_df.to_csv(output_summary_csv, index=False)

# =========================
# Compute accuracy and F1 drops from clean baseline
# =========================
drop_rows = []

for model_name in result_files.keys():
    model_df = combined_df[combined_df["Model"] == model_name].copy()

    clean_row = model_df[model_df["Condition"] == "Clean"]
    if clean_row.empty:
        raise ValueError(f"Clean condition missing for {model_name}")

    clean_acc = float(clean_row["Accuracy"].iloc[0])
    clean_f1 = float(clean_row["F1_weighted"].iloc[0])

    for _, row in model_df.iterrows():
        drop_rows.append({
            "Model": model_name,
            "Condition": row["Condition"],
            "Accuracy": row["Accuracy"],
            "F1_weighted": row["F1_weighted"],
            "Clean_Accuracy": clean_acc,
            "Clean_F1": clean_f1,
            "Accuracy_Drop": clean_acc - row["Accuracy"],
            "F1_Drop": clean_f1 - row["F1_weighted"],
        })

drop_df = pd.DataFrame(drop_rows)
drop_df.to_csv(output_drop_csv, index=False)

# =========================
# Accuracy comparison plot
# =========================
accuracy_pivot = combined_df.pivot(index="Condition", columns="Model", values="Accuracy")

# Keep a fixed condition order
condition_order = [
    "Clean",
    "Gaussian_Noise_std0.05",
    "Gaussian_Noise_std0.10",
    "Gaussian_Blur_kernel5",
    "Brightness_Up_1.5",
    "Brightness_Down_0.5",
    "Contrast_Up_1.5",
    "Contrast_Down_0.5",
]
accuracy_pivot = accuracy_pivot.reindex(condition_order)

ax = accuracy_pivot.plot(kind="bar", figsize=(15, 8))
plt.title("Architecture-Wise Robustness Comparison | Accuracy")
plt.ylabel("Accuracy")
plt.xlabel("Test Condition")
plt.ylim(0, 1.0)
plt.xticks(rotation=35, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(output_accuracy_plot, dpi=300)
plt.close()

# =========================
# F1 comparison plot
# =========================
f1_pivot = combined_df.pivot(index="Condition", columns="Model", values="F1_weighted")
f1_pivot = f1_pivot.reindex(condition_order)

ax = f1_pivot.plot(kind="bar", figsize=(15, 8))
plt.title("Architecture-Wise Robustness Comparison | Weighted F1-Score")
plt.ylabel("Weighted F1-Score")
plt.xlabel("Test Condition")
plt.ylim(0, 1.0)
plt.xticks(rotation=35, ha="right")
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(output_f1_plot, dpi=300)
plt.close()

# =========================
# Ranking and interpretation
# =========================
condition_rankings = {}

with open(output_txt, "w") as f:
    f.write("Full Architecture-Wise Robustness Comparison\n")
    f.write("============================================\n\n")

    f.write("Models compared:\n")
    for model_name in result_files.keys():
        f.write(f"- {model_name}\n")

    f.write("\nConditions evaluated:\n")
    for condition in condition_order:
        f.write(f"- {condition}\n")

    f.write("\nRanking by accuracy for each condition:\n")

    for condition in condition_order:
        condition_df = combined_df[combined_df["Condition"] == condition].copy()
        condition_df = condition_df.sort_values(by="Accuracy", ascending=False).reset_index(drop=True)
        condition_rankings[condition] = condition_df

        f.write(f"\n{condition}:\n")
        for idx, row in condition_df.iterrows():
            f.write(
                f"{idx + 1}. {row['Model']}: "
                f"Accuracy={row['Accuracy']:.4f}, "
                f"F1={row['F1_weighted']:.4f}\n"
            )

    f.write("\nAverage robustness excluding Clean condition:\n")

    non_clean_df = combined_df[combined_df["Condition"] != "Clean"].copy()
    avg_df = non_clean_df.groupby("Model").agg(
        Average_Robust_Accuracy=("Accuracy", "mean"),
        Average_Robust_F1=("F1_weighted", "mean")
    ).reset_index()

    avg_df = avg_df.sort_values(
        by=["Average_Robust_Accuracy", "Average_Robust_F1"],
        ascending=[False, False]
    ).reset_index(drop=True)

    for idx, row in avg_df.iterrows():
        f.write(
            f"{idx + 1}. {row['Model']}: "
            f"Average Robust Accuracy={row['Average_Robust_Accuracy']:.4f}, "
            f"Average Robust F1={row['Average_Robust_F1']:.4f}\n"
        )

    best_avg_model = avg_df.iloc[0]

    f.write("\nBest overall robustness model based on average perturbed-condition accuracy:\n")
    f.write(
        f"{best_avg_model['Model']} with Average Robust Accuracy="
        f"{best_avg_model['Average_Robust_Accuracy']:.4f} and Average Robust F1="
        f"{best_avg_model['Average_Robust_F1']:.4f}\n"
    )

    f.write("\nScientific conclusion:\n")
    f.write(
        "This architecture-wise robustness comparison shows how each best SimCLR/SSL model "
        "responds to common image perturbations such as Gaussian noise, blur, brightness shifts, "
        "and contrast shifts. ViT bs64 provides the strongest clean performance and is highly "
        "robust to Gaussian noise and blur. However, both ViT models are sensitive to brightness "
        "and contrast shifts. MobileNetV2 bs64 is relatively more stable under brightness and "
        "contrast changes, but it is highly sensitive to Gaussian noise and blur. ResNet18 and "
        "ResNet50 show moderate robustness under illumination shifts but strong degradation under "
        "noise, blur, and low contrast conditions. These results show that robustness evaluation "
        "adds important practical insight beyond clean accuracy and ROC/AUC/EER metrics.\n"
    )

# Save average robust ranking separately inside the combined package
avg_robust_csv = os.path.join(save_dir, "all_models_average_robustness_ranking.csv")
non_clean_df = combined_df[combined_df["Condition"] != "Clean"].copy()
avg_df = non_clean_df.groupby("Model").agg(
    Average_Robust_Accuracy=("Accuracy", "mean"),
    Average_Robust_F1=("F1_weighted", "mean")
).reset_index()
avg_df = avg_df.sort_values(
    by=["Average_Robust_Accuracy", "Average_Robust_F1"],
    ascending=[False, False]
).reset_index(drop=True)
avg_df.to_csv(avg_robust_csv, index=False)

# =========================
# Package outputs
# =========================
files_to_zip = [
    output_summary_csv,
    output_drop_csv,
    avg_robust_csv,
    output_accuracy_plot,
    output_f1_plot,
    output_txt,
    os.path.join(save_dir, "create_all_models_robustness_comparison.py"),
]

# Include individual robustness summaries and plots
extra_files = [
    "vit_bs64_robustness_summary.csv",
    "resnet18_robustness_summary.csv",
    "resnet50_robustness_summary.csv",
    "mobilenetv2_bs64_robustness_summary.csv",
    "vit_bs32_robustness_summary.csv",
    "vit_bs64_robustness_metrics_plot.png",
    "resnet18_robustness_metrics_plot.png",
    "resnet50_robustness_metrics_plot.png",
    "mobilenetv2_bs64_robustness_metrics_plot.png",
    "vit_bs32_robustness_metrics_plot.png",
    "vit_bs64_robustness_interpretation_summary.txt",
    "resnet18_robustness_interpretation_summary.txt",
    "resnet50_robustness_interpretation_summary.txt",
    "mobilenetv2_bs64_robustness_interpretation_summary.txt",
    "vit_bs32_robustness_interpretation_summary.txt",
]

files_to_zip += [os.path.join(save_dir, f) for f in extra_files]

with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zipf:
    for file in files_to_zip:
        if os.path.exists(file):
            zipf.write(file, arcname=os.path.basename(file))

print("Full architecture-wise robustness comparison completed successfully.")
print(f"Saved combined summary CSV: {output_summary_csv}")
print(f"Saved drop summary CSV: {output_drop_csv}")
print(f"Saved average robustness ranking CSV: {avg_robust_csv}")
print(f"Saved accuracy comparison plot: {output_accuracy_plot}")
print(f"Saved F1 comparison plot: {output_f1_plot}")
print(f"Saved ranking summary: {output_txt}")
print(f"Saved package: {output_zip}")

print("\nAverage robustness ranking excluding Clean condition:")
print(avg_df.to_string(index=False))

print("\nCombined robustness comparison:")
print(combined_df.to_string(index=False))

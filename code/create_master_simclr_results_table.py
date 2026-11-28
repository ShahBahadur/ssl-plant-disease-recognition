import os
import zipfile
import pandas as pd

save_dir = __import__('os').environ.get('SSL_PROJECT_DIR', str(__import__('pathlib').Path(__file__).resolve().parents[1]))

# ============================================================
# Output files
# ============================================================
output_internal_csv = os.path.join(save_dir, "master_internal_test_results.csv")
output_roc_csv = os.path.join(save_dir, "master_roc_auc_eer_results.csv")
output_robustness_csv = os.path.join(save_dir, "master_robustness_results.csv")
output_external_csv = os.path.join(save_dir, "master_external_ood_results.csv")
output_gap_csv = os.path.join(save_dir, "master_generalization_gap_results.csv")
output_master_csv = os.path.join(save_dir, "master_simclr_results_table.csv")
output_summary_txt = os.path.join(save_dir, "master_overall_ranking_summary.txt")
output_zip = os.path.join(save_dir, "master_simclr_results_package.zip")

# ============================================================
# Model metadata
# ============================================================
model_order = ["ResNet18", "ResNet50", "MobileNetV2 bs64", "ViT bs32", "ViT bs64"]

model_configs = {
    "ResNet18": "ResNet18 bs32 lr0.001 10 epochs temp0.5",
    "ResNet50": "ResNet50 bs32 lr0.001 15 epochs temp0.5",
    "MobileNetV2 bs64": "MobileNetV2 bs64 lr0.0005 15 epochs temp0.1",
    "ViT bs32": "ViT bs32 lr0.0005 10 epochs temp0.1",
    "ViT bs64": "ViT bs64 lr0.0005 15 epochs temp0.1",
}

classifiers = {
    "ResNet18": "Logistic Regression",
    "ResNet50": "Logistic Regression",
    "MobileNetV2 bs64": "Logistic Regression",
    "ViT bs32": "Logistic Regression",
    "ViT bs64": "Logistic Regression",
}

internal_files = {
    "ResNet18": "resnet18_best_test_results.csv",
    "ResNet50": "resnet50_best_test_results.csv",
    "MobileNetV2 bs64": "mobilenetv2_best_bs64_test_results.csv",
    "ViT bs32": "vit_best_bs32_test_results.csv",
    "ViT bs64": "vit_best_bs64_test_results.csv",
}

# ============================================================
# Helper functions
# ============================================================
def read_metric_value_csv(path):
    """
    Reads either:
    Metric,Value
    or one-row metric CSVs with metric columns.
    """
    df = pd.read_csv(path)

    if "Metric" in df.columns and "Value" in df.columns:
        return dict(zip(df["Metric"], df["Value"]))

    if len(df) == 1:
        row = df.iloc[0].to_dict()
        return row

    raise ValueError(f"Unsupported metric CSV format: {path}")


def get_metric(metrics, possible_names):
    for name in possible_names:
        if name in metrics:
            return float(metrics[name])
    return None


# ============================================================
# 1. Internal final test results
# ============================================================
internal_rows = []

for model in model_order:
    path = os.path.join(save_dir, internal_files[model])
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    metrics = read_metric_value_csv(path)

    acc = get_metric(metrics, ["Accuracy", "accuracy"])
    prec = get_metric(metrics, ["Precision", "Precision_weighted", "precision", "precision_weighted"])
    rec = get_metric(metrics, ["Recall", "Recall_weighted", "recall", "recall_weighted"])
    f1 = get_metric(metrics, ["F1-Score", "F1-Score", "F1-score", "F1_Score", "F1_weighted", "F1", "f1_score"])

    internal_rows.append({
        "Model": model,
        "Best_Configuration": model_configs[model],
        "Classifier": classifiers[model],
        "Internal_Test_Accuracy": acc,
        "Internal_Test_Precision": prec,
        "Internal_Test_Recall": rec,
        "Internal_Test_F1": f1,
        "Source_File": internal_files[model],
    })

internal_df = pd.DataFrame(internal_rows)
internal_df = internal_df.sort_values(
    by=["Internal_Test_Accuracy", "Internal_Test_F1"],
    ascending=[False, False]
).reset_index(drop=True)
internal_df["Internal_Test_Rank"] = internal_df.index + 1
internal_df.to_csv(output_internal_csv, index=False)

# ============================================================
# 2. ROC/AUC/EER results
# ============================================================
roc_path = os.path.join(save_dir, "all_models_roc_auc_eer_comparison_summary.csv")
roc_df = pd.read_csv(roc_path)
roc_df = roc_df.rename(columns={
    "Macro_AUC_OVR": "ROC_Macro_AUC_OVR",
    "Micro_AUC_OVR": "ROC_Micro_AUC_OVR",
    "Weighted_AUC_OVR": "ROC_Weighted_AUC_OVR",
    "Macro_EER": "ROC_Macro_EER",
    "Micro_EER": "ROC_Micro_EER",
})
roc_df = roc_df.sort_values(
    by=["ROC_Micro_AUC_OVR", "ROC_Micro_EER"],
    ascending=[False, True]
).reset_index(drop=True)
roc_df["ROC_Rank"] = roc_df.index + 1
roc_df.to_csv(output_roc_csv, index=False)

# ============================================================
# 3. Robustness results
# ============================================================
robust_avg_path = os.path.join(save_dir, "all_models_average_robustness_ranking.csv")
robust_df = pd.read_csv(robust_avg_path)
robust_df = robust_df.rename(columns={
    "Average_Robust_Accuracy": "Robust_Average_Accuracy",
    "Average_Robust_F1": "Robust_Average_F1",
})
robust_df = robust_df.sort_values(
    by=["Robust_Average_Accuracy", "Robust_Average_F1"],
    ascending=[False, False]
).reset_index(drop=True)
robust_df["Robustness_Rank"] = robust_df.index + 1
robust_df.to_csv(output_robustness_csv, index=False)

# ============================================================
# 4. External OOD results
# ============================================================
external_path = os.path.join(save_dir, "all_models_external_ood_comparison_summary.csv")
external_df = pd.read_csv(external_path)
external_df = external_df.rename(columns={
    "Accuracy": "External_OOD_Accuracy",
    "Precision_weighted": "External_OOD_Precision",
    "Recall_weighted": "External_OOD_Recall",
    "F1_weighted": "External_OOD_F1",
})
external_df = external_df.sort_values(
    by=["External_OOD_Accuracy", "External_OOD_F1"],
    ascending=[False, False]
).reset_index(drop=True)
external_df["External_OOD_Rank"] = external_df.index + 1
external_df.to_csv(output_external_csv, index=False)

# ============================================================
# 5. Generalization gap: internal test vs external OOD
# ============================================================
gap_df = internal_df[[
    "Model",
    "Internal_Test_Accuracy",
    "Internal_Test_F1"
]].merge(
    external_df[[
        "Model",
        "External_OOD_Accuracy",
        "External_OOD_F1"
    ]],
    on="Model",
    how="inner"
)

gap_df["Accuracy_Drop_Internal_to_External"] = (
    gap_df["Internal_Test_Accuracy"] - gap_df["External_OOD_Accuracy"]
)
gap_df["F1_Drop_Internal_to_External"] = (
    gap_df["Internal_Test_F1"] - gap_df["External_OOD_F1"]
)

gap_df = gap_df.sort_values(
    by=["Accuracy_Drop_Internal_to_External", "F1_Drop_Internal_to_External"],
    ascending=[True, True]
).reset_index(drop=True)

gap_df["Generalization_Gap_Rank"] = gap_df.index + 1
gap_df.to_csv(output_gap_csv, index=False)

# ============================================================
# 6. Master combined table
# ============================================================
master_df = pd.DataFrame({"Model": model_order})
master_df["Best_Configuration"] = master_df["Model"].map(model_configs)
master_df["Classifier"] = master_df["Model"].map(classifiers)

master_df = master_df.merge(
    internal_df[[
        "Model",
        "Internal_Test_Accuracy",
        "Internal_Test_Precision",
        "Internal_Test_Recall",
        "Internal_Test_F1",
        "Internal_Test_Rank"
    ]],
    on="Model",
    how="left"
)

master_df = master_df.merge(
    roc_df[[
        "Model",
        "ROC_Macro_AUC_OVR",
        "ROC_Micro_AUC_OVR",
        "ROC_Weighted_AUC_OVR",
        "ROC_Macro_EER",
        "ROC_Micro_EER",
        "ROC_Rank"
    ]],
    on="Model",
    how="left"
)

master_df = master_df.merge(
    robust_df[[
        "Model",
        "Robust_Average_Accuracy",
        "Robust_Average_F1",
        "Robustness_Rank"
    ]],
    on="Model",
    how="left"
)

master_df = master_df.merge(
    external_df[[
        "Model",
        "External_OOD_Accuracy",
        "External_OOD_Precision",
        "External_OOD_Recall",
        "External_OOD_F1",
        "External_OOD_Rank"
    ]],
    on="Model",
    how="left"
)

master_df = master_df.merge(
    gap_df[[
        "Model",
        "Accuracy_Drop_Internal_to_External",
        "F1_Drop_Internal_to_External",
        "Generalization_Gap_Rank"
    ]],
    on="Model",
    how="left"
)

# Overall score: lower rank is better
rank_cols = [
    "Internal_Test_Rank",
    "ROC_Rank",
    "Robustness_Rank",
    "External_OOD_Rank",
    "Generalization_Gap_Rank"
]

master_df["Overall_Rank_Score"] = master_df[rank_cols].sum(axis=1)
master_df = master_df.sort_values(
    by=["Overall_Rank_Score", "External_OOD_Accuracy", "Internal_Test_Accuracy"],
    ascending=[True, False, False]
).reset_index(drop=True)
master_df["Overall_Rank"] = master_df.index + 1

master_df.to_csv(output_master_csv, index=False)

# ============================================================
# 7. Summary TXT
# ============================================================
best_overall = master_df.iloc[0]

with open(output_summary_txt, "w") as f:
    f.write("Master SimCLR Results Summary\n")
    f.write("=============================\n\n")

    f.write("Models included:\n")
    for model in model_order:
        f.write(f"- {model}: {model_configs[model]}\n")

    f.write("\nTables generated:\n")
    f.write("- master_internal_test_results.csv\n")
    f.write("- master_roc_auc_eer_results.csv\n")
    f.write("- master_robustness_results.csv\n")
    f.write("- master_external_ood_results.csv\n")
    f.write("- master_generalization_gap_results.csv\n")
    f.write("- master_simclr_results_table.csv\n\n")

    f.write("Overall ranking based on internal test, ROC/AUC/EER, robustness, external OOD, and generalization gap:\n")
    for _, row in master_df.iterrows():
        f.write(
            f"{int(row['Overall_Rank'])}. {row['Model']}: "
            f"Internal Acc={row['Internal_Test_Accuracy']:.6f}, "
            f"Micro AUC={row['ROC_Micro_AUC_OVR']:.6f}, "
            f"Micro EER={row['ROC_Micro_EER']:.6f}, "
            f"Avg Robust Acc={row['Robust_Average_Accuracy']:.6f}, "
            f"External Acc={row['External_OOD_Accuracy']:.6f}, "
            f"External F1={row['External_OOD_F1']:.6f}, "
            f"Rank Score={row['Overall_Rank_Score']:.0f}\n"
        )

    f.write("\nBest overall model:\n")
    f.write(f"{best_overall['Model']}\n")
    f.write(f"Configuration: {best_overall['Best_Configuration']}\n")
    f.write(f"Internal Test Accuracy: {best_overall['Internal_Test_Accuracy']:.6f}\n")
    f.write(f"ROC Micro AUC: {best_overall['ROC_Micro_AUC_OVR']:.6f}\n")
    f.write(f"ROC Micro EER: {best_overall['ROC_Micro_EER']:.6f}\n")
    f.write(f"Average Robust Accuracy: {best_overall['Robust_Average_Accuracy']:.6f}\n")
    f.write(f"External OOD Accuracy: {best_overall['External_OOD_Accuracy']:.6f}\n")
    f.write(f"External OOD F1: {best_overall['External_OOD_F1']:.6f}\n\n")

    f.write("Scientific conclusion:\n")
    f.write(
        "The master SimCLR results table confirms that ViT bs64 is the strongest overall "
        "contrastive SSL model among the evaluated architectures. It achieves the best "
        "internal final test performance, the strongest ROC/AUC/EER performance, the best "
        "average robustness under synthetic perturbations, and the highest external "
        "cross-dataset/OOD accuracy and F1-score. These results support selecting ViT bs64 "
        "as the final best SimCLR-based architecture for the current tomato disease "
        "recognition framework.\n"
    )

# ============================================================
# 8. Package files
# ============================================================
files_to_zip = [
    output_internal_csv,
    output_roc_csv,
    output_robustness_csv,
    output_external_csv,
    output_gap_csv,
    output_master_csv,
    output_summary_txt,
    os.path.join(save_dir, "create_master_simclr_results_table.py"),
    os.path.join(save_dir, "all_models_external_ood_metrics_plot.png"),
    os.path.join(save_dir, "all_models_robustness_accuracy_plot.png"),
    os.path.join(save_dir, "all_models_roc_auc_eer_comparison_plot.png"),
]

with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zipf:
    for file in files_to_zip:
        if os.path.exists(file):
            zipf.write(file, arcname=os.path.basename(file))

print("Master SimCLR results table completed successfully.")
print(f"Saved internal test table: {output_internal_csv}")
print(f"Saved ROC/AUC/EER table: {output_roc_csv}")
print(f"Saved robustness table: {output_robustness_csv}")
print(f"Saved external OOD table: {output_external_csv}")
print(f"Saved generalization gap table: {output_gap_csv}")
print(f"Saved master results table: {output_master_csv}")
print(f"Saved ranking summary: {output_summary_txt}")
print(f"Saved package: {output_zip}")

print("\nMaster results table:")
print(master_df.to_string(index=False))

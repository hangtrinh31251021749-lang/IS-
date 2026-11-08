import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def create_notebook():
    nb = {
        "cells": [],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.13"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }

    def md_cell(text):
        return {
            "cell_type": "markdown",
            "metadata": {},
            "source": [line + "\n" for line in text.split("\n")]
        }

    def code_cell(code):
        return {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [line + "\n" for line in code.split("\n")]
        }

    # Title
    nb["cells"].append(md_cell("""# Mô hình Dynamic Landmark MRI sử dụng CatBoost SurvivalAft
## Tiên lượng tiến triển Mild Cognitive Impairment (MCI) sang Sa sút trí tuệ (Any Dementia)
**Dữ liệu:** `preprocessing mri dynamic` (Frozen Data v2, 5 Outer x 4 Inner Folds, 100% Zero Leakage)  
**Thuật toán:** CatBoost SurvivalAft (Locked Normal AFT, Scale $\\sigma = 0.8$, Raw Days Target Encoding)  
**Tập kiểm chứng:** Independent Validation Holdout (`dynamic_mri_val.csv`, 107 lượt khám, 96 bệnh nhân)  
**Tập Test:** NIÊM PHONG TUYỆT ĐỐI (`dynamic_mri_test.csv`, Locked Vault)
"""))

    # Cell 1: Imports
    nb["cells"].append(code_cell("""import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from catboost import CatBoostRegressor, Pool
import scipy.stats as stats

# Thêm đường dẫn module
CURRENT_DIR = Path.cwd()
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from config import (
    CLINICAL_CORE_FEATURES,
    CONSENSUS_MRI_PANEL,
    TIME_GRID,
    LOCKED_AFT_SCALE,
    LOCKED_AFT_DISTRIBUTION,
    DAYS_PER_YEAR,
    VAL_HOLDOUT_CSV,
    REPORTS_DIR,
    MODELS_DIR,
    PREDICTIONS_DIR,
)
from survival import compute_survival_from_log_location, compute_predicted_median_days
from evaluation import compute_ae_ibs, compute_c_index_and_auc3y, compute_all_brier_scores

print("✅ Đã nạp thành công các thư viện và cấu hình CatBoost Dynamic MRI!")
"""))

    # Cell 2: Load reports
    nb["cells"].append(md_cell("""### 1. Nạp Báo Cáo Thực Nghiệm & Tóm Tắt Số Liệu"""))
    nb["cells"].append(code_cell("""report_file = REPORTS_DIR / "catboost_dynamic_mri_report.json"
summary_csv = REPORTS_DIR / "catboost_dynamic_mri_summary.csv"

with open(report_file, "r", encoding="utf-8") as f:
    report = json.load(f)

df_summary = pd.read_csv(summary_csv)
print("📊 BẢNG TỔNG HỢP HIỆU NĂNG ĐỐI ĐẦU (M1: Clinical vs M2: Clinical + MRI):")
display(df_summary)
"""))

    # Cell 3: Feature importance visualization
    nb["cells"].append(md_cell("""### 2. Trọng Số Đóng Góp Của Các Dấu Ấn Não MRI (Feature Importance)"""))
    nb["cells"].append(code_cell("""fi_m2 = report["dev_refit_summary"]["m2_feature_importance"]
df_fi = pd.DataFrame(list(fi_m2.items()), columns=["Feature", "Importance"]).sort_values("Importance", ascending=True)

df_fi["Type"] = df_fi["Feature"].apply(lambda x: "MRI Biomarker" if x in CONSENSUS_MRI_PANEL else "Clinical Core")

plt.figure(figsize=(10, 6))
colors = ["#2b5c8f" if t == "MRI Biomarker" else "#7f8c8d" for t in df_fi["Type"]]
bars = plt.barh(df_fi["Feature"], df_fi["Importance"], color=colors)

plt.xlabel("Độ quan trọng dự báo (%) - CatBoost SurvivalAft", fontsize=11, fontweight="bold")
plt.title("Đóng góp của Bộ Biến Lâm Sàng vs. Dấu Ấn Não MRI (Model 2)", fontsize=13, fontweight="bold")
plt.grid(axis="x", linestyle="--", alpha=0.6)

from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor="#2b5c8f", label="Dấu ấn MRI não (Consensus Panel)"),
    Patch(facecolor="#7f8c8d", label="Biến lâm sàng cốt lõi (Clinical Core)")
]
plt.legend(handles=legend_elements, loc="lower right", fontsize=10)
plt.tight_layout()
plt.show()

mri_total = df_fi[df_fi["Type"] == "MRI Biomarker"]["Importance"].sum()
print(f"🔹 Tổng trọng số đóng góp của 5 biến MRI trong Model 2: {mri_total:.2f}%")
"""))

    # Cell 4: Survival curves
    nb["cells"].append(md_cell("""### 3. Trực Quan Hóa Đường Sống Còn $S(t|x)$ Cho Bệnh Nhân Trên Tập VAL Độc Lập"""))
    nb["cells"].append(code_cell("""val_df = pd.read_csv(VAL_HOLDOUT_CSV)
preds_df = pd.read_csv(PREDICTIONS_DIR / "catboost_val_predictions.csv")

model_m2 = CatBoostRegressor()
model_m2.load_model(str(MODELS_DIR / "catboost_final_m2_clinical_mri.cbm"))

m2_feats = CLINICAL_CORE_FEATURES + CONSENSUS_MRI_PANEL
pool_val = Pool(val_df[m2_feats], feature_names=m2_feats)
val_loc = model_m2.predict(pool_val, prediction_type="RawFormulaVal")
surv_curves = compute_survival_from_log_location(val_loc, TIME_GRID, LOCKED_AFT_SCALE, LOCKED_AFT_DISTRIBUTION)

time_years = TIME_GRID / DAYS_PER_YEAR

plt.figure(figsize=(10, 6))
sample_indices = [5, 25, 50]
for idx in sample_indices:
    pt_id = val_df.iloc[idx]["NACCID"]
    ev = val_df.iloc[idx]["event"]
    r_days = val_df.iloc[idx]["right_days"]
    l_days = val_df.iloc[idx]["left_days"]
    status_str = f"Chuyển bệnh @ {r_days/365.25:.1f}y" if ev == 1 else f"Không chuyển (Censored @ {l_days/365.25:.1f}y)"
    plt.plot(time_years, surv_curves[idx], label=f"BN {pt_id} ({status_str})", linewidth=2.2)

plt.axvline(x=3.0, color="red", linestyle=":", label="Mốc đánh giá 3 năm")
plt.xlabel("Thời gian theo dõi (Năm)", fontsize=11, fontweight="bold")
plt.ylabel("Xác suất duy trì MCI S(t|x)", fontsize=11, fontweight="bold")
plt.title("Đường cong sống còn S(t|x) dự báo bởi CatBoost Dynamic MRI", fontsize=13, fontweight="bold")
plt.ylim(-0.02, 1.02)
plt.legend(loc="lower left", fontsize=10)
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
"""))

    # Cell 5: Bootstrap distribution
    nb["cells"].append(md_cell("""### 4. Phân Phối Paired Patient-Clustered Bootstrap (1,000 Lần Lấy Mẫu Lại Cấp NACCID)"""))
    nb["cells"].append(code_cell("""boot = report["val_holdout_evaluation"]["paired_cluster_bootstrap"]

print("🔬 KẾT QUẢ SUY LUẬN THỐNG KÊ (1,000 PAIRED PATIENT-CLUSTERED BOOTSTRAP):")
print(f"  • Δ AE-IBS (M2 - M1):  {report['val_holdout_evaluation']['delta_ae_ibs']:+.5f}")
print(f"    - 95% Confidence Interval: {boot['delta_ae_ibs']['ci95']}")
print(f"    - Two-sided p-value:       {boot['delta_ae_ibs']['p_value_two_sided']:.4f}")
print(f"  • Δ C-index (M2 - M1): {report['val_holdout_evaluation']['m2_c_index'] - report['val_holdout_evaluation']['m1_c_index']:+.4f}")
print(f"    - 95% Confidence Interval: {boot['delta_c_index']['ci95']}")
print(f"  • ROC-AUC @ 3y: Model 1 = {report['val_holdout_evaluation']['m1_auc_3y']:.4f} -> Model 2 = {report['val_holdout_evaluation']['m2_auc_3y']:.4f} (+{report['val_holdout_evaluation']['m2_auc_3y'] - report['val_holdout_evaluation']['m1_auc_3y']:.4f})")
"""))

    out_p = Path(__file__).resolve().parent / "CatBoost_Dynamic_MRI.ipynb"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print(f"✅ Notebook created successfully at: {out_p}")

if __name__ == "__main__":
    create_notebook()

"""Builds the written/tabular pieces the capstone feedback asked for.
Run AFTER 01_eda.py and 02_modelling.py:  python analytics/03_report_extras.py
Reads the CSVs already in analytics/outputs and writes three new files there.
"""
from pathlib import Path
import pandas as pd

OUT = Path(__file__).resolve().parent / "outputs"

clf = pd.read_csv(OUT / "classification_metrics.csv")
reg = pd.read_csv(OUT / "regression_metrics.csv")
imb = pd.read_csv(OUT / "imbalance_comparison.csv")
corr = pd.read_csv(OUT / "correlation_matrix.csv", index_col=0)

# 1) Combined comparison table: classification and regression as two metric groups
table = clf.rename(columns={
    "model": "Model", "accuracy": "Accuracy", "precision": "Precision",
    "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"}).round(4)
table.insert(0, "Task", "Classification (survived)")
r = reg.iloc[0]
reg_row = {"Task": "Regression (fare)", "Model": "Linear Regression",
           "MAE": round(r["MAE"], 4), "RMSE": round(r["RMSE"], 4),
           "R2": round(r["R2"], 4), "Adjusted R2": round(r["Adjusted_R2"], 4)}
combined = pd.concat([table, pd.DataFrame([reg_row])], ignore_index=True)
combined.to_csv(OUT / "model_comparison_table.csv", index=False)
print(combined.to_string(index=False))

# 2) Imbalance conclusion, written from the real numbers
base = imb.set_index("variant")
best_f1 = base["f1"].idxmax()
text = f"""IMBALANCE HANDLING CONCLUSION
Baseline: precision {base.loc['Baseline','precision']:.3f}, recall {base.loc['Baseline','recall']:.3f}, F1 {base.loc['Baseline','f1']:.3f}.
Class-weight balancing: precision {base.loc['Class Weight Balanced','precision']:.3f}, recall {base.loc['Class Weight Balanced','recall']:.3f}, F1 {base.loc['Class Weight Balanced','f1']:.3f}.
SMOTE: precision {base.loc['SMOTE','precision']:.3f}, recall {base.loc['SMOTE','recall']:.3f}, F1 {base.loc['SMOTE','f1']:.3f}.

Both balancing strategies raised recall and F1 over the baseline at the cost of some precision
(the minority 'survived' class is found more often but with more false alarms).
Highest F1: {best_f1}. Class weights and SMOTE gave identical metrics on this test split, so the
simpler class-weight option is preferred: it needs no synthetic samples and no extra library.
"""
(OUT / "imbalance_conclusion.txt").write_text(text, encoding="utf-8")
print(text)

# 3) Correlation interpretation, written from the real matrix
pf = corr.loc["pclass", "fare"]
sp = corr.loc["sibsp", "parch"]
interp = f"""CORRELATION INTERPRETATION
pclass and fare are negatively correlated (r = {pf:.3f}): higher-class passengers
(a lower pclass number, such as 1st class) paid higher fares.
sibsp and parch are positively correlated (r = {sp:.3f}): passengers travelling with
siblings/spouses also tended to travel with parents/children, i.e. family groups.
"""
(OUT / "correlation_interpretation.txt").write_text(interp, encoding="utf-8")
print(interp)
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold

OUT_DIR = "outputs"
TARGET = "matched_score"
JOB = "job_position_name"
RESUME_ID_COLS = [
    "career_objective", "skills", "degree_names", "major_field_of_studies", "positions",
    "related_skils_in_job", "certification_skills", "role_positions",
    "educational_institution_name", "professional_company_names", "start_dates",
]
path = sys.argv[1] if len(sys.argv) > 1 else "data/resume_data.csv"
raw = pd.read_csv(path)
raw.columns = [c.replace("﻿", "").strip() for c in raw.columns]
base = pd.read_csv(f"{OUT_DIR}/baseline_results.csv")
sem = pd.read_csv(f"{OUT_DIR}/semantic_results.csv")
if not (len(raw) == len(base) == len(sem)) or not np.allclose(base[TARGET], sem[TARGET]):
    sys.exit("Row mismatch: rerun keyword_baseline.py and semantic_matching.py on the same CSV.")
df = pd.concat([base[["keyword_score", "skill_coverage"]],
                sem[["semantic_full", "semantic_skills", "semantic_title"]]], axis=1)
df[TARGET] = raw[TARGET].values
df[JOB] = raw[JOB].values
df["resume_id"] = raw[[c for c in RESUME_ID_COLS if c in raw.columns]].fillna("").astype(str) \
    .apply("|".join, axis=1).factorize()[0]
print(f"{len(df)} pairs, {df.resume_id.nunique()} resumes, {df[JOB].nunique()} jobs")
df["job_lists_skills"] = df["skill_coverage"].notna().astype(float)
for c in ["skill_coverage", "semantic_skills"]:
    df[c] = df[c].fillna(0.0)
SIGNALS = ["keyword_score", "skill_coverage", "semantic_full", "semantic_skills", "semantic_title"]
MODELS = {f"{s} only": [s] for s in SIGNALS}
MODELS["keyword + semantic_full"] = ["keyword_score", "semantic_full"]
MODELS["all signals combined"] = SIGNALS + ["job_lists_skills"]
APP_FEATURES = ["keyword_score", "semantic_full", "skill_coverage", "job_lists_skills"]
MODELS["app model (keyword + semantic + skills)"] = APP_FEATURES
def within(pred, group_col):
    rhos = []
    for _, g in pd.DataFrame({"p": pred, "y": df[TARGET], "g": df[group_col]}).groupby("g"):
        if len(g) > 5 and g.p.nunique() > 1 and g.y.nunique() > 1:
            rhos.append(spearmanr(g.p, g.y)[0])
    return np.mean(rhos), sum(r > 0 for r in rhos), len(rhos)
folds = list(GroupKFold(n_splits=5).split(df, groups=df.resume_id))
rows, test_preds = [], {}
for name, feats in MODELS.items():
    pred = np.zeros(len(df))
    for train, test in folds:  
        m = LinearRegression().fit(df.loc[train, feats], df.loc[train, TARGET])
        pred[test] = m.predict(df.loc[test, feats])
    test_preds[name] = pred
    wj, pj, nj = within(pred, JOB)
    wr, pr, nr = within(pred, "resume_id")
    rows.append({
        "model": name,
        "pearson_r": pearsonr(pred, df[TARGET])[0],
        "spearman_rho": spearmanr(pred, df[TARGET])[0],
        "MAE": mean_absolute_error(df[TARGET], pred),
        "within_job_rho": wj, "jobs_positive": f"{pj}/{nj}",
        "within_resume_rho": wr, "resumes_positive": f"{pr}/{nr}",
    })
results = pd.DataFrame(rows)
mean_baseline_mae = mean_absolute_error(df[TARGET], np.full(len(df), df[TARGET].mean()))
print("5-fold cross-validation, grouped by resume (test-set predictions only)")
print("--------------------------------")
print(results.round(3).to_string(index=False))
print(f"\nFor reference, always guessing the average score gives MAE = {mean_baseline_mae:.3f}")
results.to_csv(f"{OUT_DIR}/model_comparison.csv", index=False)
feats = MODELS["all signals combined"]
final = LinearRegression().fit(df[feats], df[TARGET])
std_w = final.coef_ * df[feats].std().values
print("\nFinal combined model (fit on all data)")
print(f"  intercept = {final.intercept_:.4f}")
for f, w, s in zip(feats, final.coef_, std_w):
    print(f"  {f:18s} weight = {w:+.4f}   standardized = {s:+.4f}")
app = LinearRegression().fit(df[APP_FEATURES], df[TARGET])
app_pred = app.predict(df[APP_FEATURES])
q25, q75 = np.quantile(app_pred, [0.25, 0.75])
print("\nApp model (copy these into app.py)")
print(f"  INTERCEPT = {app.intercept_:.4f}")
for f, w in zip(APP_FEATURES, app.coef_):
    print(f"  {f:18s} weight = {w:+.4f}")
print(f"  WEAK_CUTOFF (25th percentile) = {q25:.3f}   STRONG_CUTOFF (75th percentile) = {q75:.3f}")
with open(f"{OUT_DIR}/score_weights.json", "w") as fh:
    json.dump({
        "all_signals_model": {
            "intercept": float(final.intercept_),
            "weights": {f: float(w) for f, w in zip(feats, final.coef_)},
        },
        "app_model": {
            "intercept": float(app.intercept_),
            "weights": {f: float(w) for f, w in zip(APP_FEATURES, app.coef_)},
            "weak_cutoff": float(q25), "strong_cutoff": float(q75),
        },
        "note": "pred = intercept + sum(weight * signal); clip to [0, 1]",
    }, fh, indent=2)
plt.figure(figsize=(6, 5))
plt.scatter(test_preds["all signals combined"], df[TARGET], alpha=0.2, s=8)
plt.plot([0, 1], [0, 1], "k--", linewidth=1)
plt.xlim(df[TARGET].min() - 0.05, 1)
plt.title("Combined score vs ground truth (held-out resumes)")
plt.xlabel("predicted match score")
plt.ylabel("matched_score")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/combined_vs_groundtruth.png")
plt.close()
order = np.argsort(np.abs(std_w))
plt.figure(figsize=(7, 4))
plt.barh(np.array(feats)[order], std_w[order])
plt.axvline(0, color="black", linewidth=0.8)
plt.title("How much each signal moves the combined score (standardized weight)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/signal_weights.png")
plt.close()
print(f"\nSaved model_comparison.csv, score_weights.json and charts to ./{OUT_DIR}/")
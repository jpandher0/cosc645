import ast
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sentence_transformers import SentenceTransformer
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)
MODEL_NAME = "all-MiniLM-L6-v2"
TARGET = "matched_score"
JOB = "job_position_name"
FIELDS = {
    "full": (
        ["career_objective", "skills", "degree_names", "major_field_of_studies",
         "positions", "related_skils_in_job", "certification_skills", "role_positions"],
        ["job_position_name", "educationaL_requirements", "experiencere_requirement",
         "responsibilities.1", "skills_required"],
    ),
    "skills": (
        ["skills", "related_skils_in_job", "certification_skills"],
        ["skills_required"],
    ),
    "title": (
        ["positions", "major_field_of_studies", "degree_names"],
        ["job_position_name"],
    ),
}
path = sys.argv[1] if len(sys.argv) > 1 else "data/resume_data_for_ranking.csv"
df = pd.read_csv(path)
df.columns = [c.replace("﻿", "").strip() for c in df.columns]

def flatten(value):
    if pd.isna(value):
        return ""
    value = str(value)
    if value.startswith("["):
        try:
            items = ast.literal_eval(value)
            return ", ".join(str(i) for i in items if i not in (None, "N/A"))
        except (ValueError, SyntaxError):
            pass
    return value


def light_clean(text):
    return re.sub(r"\s+", " ", text.replace("\n", ", ")).strip(" ,")


def build_text(cols):
    cols = [c for c in cols if c in df.columns]
    return df[cols].apply(lambda r: ". ".join(t for t in (flatten(v) for v in r) if t), axis=1).map(light_clean)


print(f"Loading model {MODEL_NAME} ...")
model = SentenceTransformer(MODEL_NAME)
print(f"Model max input length: {model.max_seq_length} tokens (longer text is cut off)")


def embed(texts):
    unique = pd.Series(texts.unique())
    unique = unique[unique.str.len() > 0]
    vecs = model.encode(unique.tolist(), batch_size=64, show_progress_bar=True,
                        normalize_embeddings=True)
    lookup = dict(zip(unique, vecs))
    return [lookup.get(t) for t in texts]


for name, (resume_cols, job_cols) in FIELDS.items():
    print(f"\nEmbedding '{name}' text ...")
    r_vecs = embed(build_text(resume_cols))
    j_vecs = embed(build_text(job_cols))
    # Vectors are normalized, so the dot product is the cosine similarity.
    df[f"semantic_{name}"] = [
        float(np.dot(r, j)) if r is not None and j is not None else np.nan
        for r, j in zip(r_vecs, j_vecs)
    ]
score_cols = [f"semantic_{n}" for n in FIELDS]
print("Semantic evaluation vs matched_score")
for col in score_cols:
    sub = df[[col, TARGET]].dropna()
    p, _ = pearsonr(sub[col], sub[TARGET])
    s, _ = spearmanr(sub[col], sub[TARGET])
    print(f"{col:16s}  n = {len(sub):5d}   Pearson r = {p:.3f}   Spearman rho = {s:.3f}")
print("\nWithin-job ranking (mean Spearman across the 28 jobs):")
for col in score_cols:
    rhos = []
    for _, g in df[[col, TARGET, JOB]].dropna().groupby(JOB):
        if g[col].nunique() > 1:
            rhos.append(spearmanr(g[col], g[TARGET])[0])
    pos = sum(r > 0 for r in rhos)
    print(f"{col:16s}  mean rho = {np.mean(rhos):.3f}   positive in {pos}/{len(rhos)} jobs")
df[score_cols + [TARGET, JOB]].to_csv(f"{OUT_DIR}/semantic_results.csv", index=False)
print(f"\nSaved scores to ./{OUT_DIR}/semantic_results.csv")

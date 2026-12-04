import ast
import re

import numpy as np
import pandas as pd
import streamlit as st
from docx import Document
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
DATA_PATH = "data/resume_data_for_ranking.csv"
INTERCEPT = 0.565
WEIGHTS = {
    "keyword_score": 0.7953,
    "semantic_full": 0.3510,
    "skill_coverage": 0.0859,
    "job_lists_skills": -0.0598,
}
STRONG_CUTOFF = 0.70
WEAK_CUTOFF = 0.613
KEYWORD_MEDIAN = 0.01
SEMANTIC_MEDIAN = 0.356
KEYWORD_RANGE = (0.003, 0.022)
SEMANTIC_RANGE = (0.28, 0.434)
def flatten(value):
    if pd.isna(value):
        return ""
    value = str(value)
    if value.startswith("["):
        try:
            return " ".join(str(i) for i in ast.literal_eval(value) if i is not None)
        except (ValueError, SyntaxError):
            pass
    return value
def clean(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)
    return " ".join(t for t in text.split() if t not in ENGLISH_STOP_WORDS and len(t) > 1)
def read_upload(file):
    name = file.name.lower()
    if name.endswith(".pdf"):
        return "\n".join(page.extract_text() or "" for page in PdfReader(file).pages)
    if name.endswith(".docx"):
        doc = Document(file)
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:  # many resume templates put content in tables
            for row in table.rows:
                parts.extend(cell.text for cell in row.cells)
        return "\n".join(parts)
    return file.read().decode("utf-8", errors="ignore")
@st.cache_resource
def load_vectorizer():
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.replace("﻿", "").strip() for c in df.columns]
    resume_cols = ["career_objective", "skills", "degree_names", "major_field_of_studies",
                   "positions", "related_skils_in_job", "certification_skills", "role_positions"]
    job_cols = ["job_position_name", "educationaL_requirements", "experiencere_requirement",
                "responsibilities.1", "skills_required"]
    resumes = df[resume_cols].apply(lambda r: " ".join(flatten(v) for v in r), axis=1).map(clean)
    jobs = df[job_cols].apply(lambda r: " ".join(flatten(v) for v in r), axis=1).map(clean)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    vectorizer.fit(pd.concat([resumes, jobs]))
    return vectorizer
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")
def keyword_score(resume, job):
    vectors = load_vectorizer().transform([clean(resume), clean(job)])
    return float(vectors[0].multiply(vectors[1]).sum())
def embed(text):
    words = text.split()
    chunks = [" ".join(words[i:i + 150]) for i in range(0, len(words), 150)]
    vectors = load_model().encode(chunks, normalize_embeddings=True)
    mean = vectors.mean(axis=0)
    return mean / np.linalg.norm(mean)
def semantic_score(resume, job):
    return float(np.dot(embed(resume), embed(job)))
def skill_match(resume, skills_text):
    skills = [clean(s) for s in re.split(r"[,;\n|]", skills_text)]
    skills = list(dict.fromkeys(s for s in skills if s))  # drop blanks and duplicates
    if not skills:
        return [], [], 0.0
    resume_words = {w.strip(".") for w in clean(resume).split()}
    overlap = {s: sum(w.strip(".") in resume_words for w in s.split()) / len(s.split()) for s in skills}
    matched = [s for s in skills if overlap[s] >= 0.5]
    missing = [s for s in skills if overlap[s] < 0.5]
    return matched, missing, sum(overlap.values()) / len(skills)
def explain(score, signals, matched, missing):
    if score >= STRONG_CUTOFF:
        lines = ["**Strong match.** This pair scores in the top 25% of resume and job pairs in the training data."]
    elif score >= WEAK_CUTOFF:
        lines = ["**Moderate match.** This pair scores in the middle half of resume and job pairs in the training data."]
    else:
        lines = ["**Weak match.** This pair scores in the bottom 25% of resume and job pairs in the training data."]
    if signals["semantic_full"] >= SEMANTIC_MEDIAN:
        lines.append("Your overall experience is closely related to what the job describes.")
    else:
        lines.append("Your overall experience is only loosely related to what the job describes.")
    if signals["keyword_score"] >= KEYWORD_MEDIAN:
        lines.append("Your resume uses many of the same key terms as the job posting.")
    else:
        lines.append("Your resume shares few exact terms with the posting. Using the posting's own wording could help.")
    if matched or missing:
        lines.append(f"You match {len(matched)} of {len(matched) + len(missing)} listed skills.")
        if missing:
            lines.append("Consider adding or highlighting: " + ", ".join(missing[:5]) + ".")
    return "\n\n".join(lines)
def level(value, cutoffs):
    low, high = cutoffs
    if value >= high:
        return "High"
    if value < low:
        return "Low"
    return "Medium"
st.title("Resume to Job Match")
st.write("Paste a resume and a job description to see how well they match.")
uploaded = st.file_uploader("Upload your resume (PDF, Word or text file)", type=["pdf", "docx", "txt"])
resume = st.text_area("...or paste your resume", height=200)
if uploaded is not None:
    resume = read_upload(uploaded)  # an uploaded file takes priority over pasted text
    if not resume.strip():
        st.warning("Couldn't read any text from that file. If it's a scanned PDF, paste the text instead.")
job = st.text_area("Job description", height=250)
skills_text = st.text_area("Required skills from the job (optional, one per line)", height=120)
if st.button("Check match"):
    if not resume.strip() or not job.strip():
        st.warning("Please paste both a resume and a job description.")
        st.stop()
    with st.spinner("Scoring..."):
        matched, missing, coverage = skill_match(resume, skills_text)
        signals = {
            "keyword_score": keyword_score(resume, job),
            "semantic_full": semantic_score(resume, job),
            "skill_coverage": coverage,
            "job_lists_skills": 1.0 if (matched or missing) else 0.0,
        }
        score = INTERCEPT + sum(WEIGHTS[name] * value for name, value in signals.items())
        score = min(max(score, 0.0), 1.0)
    st.metric("Match score", f"{score * 100:.0f} / 100")
    st.markdown(explain(score, signals, matched, missing))
    if matched or missing:
        left, right = st.columns(2)
        left.subheader("Matched skills")
        left.write("\n".join(f"- {s}" for s in matched) or "None")
        right.subheader("Missing skills")
        right.write("\n".join(f"- {s}" for s in missing) or "None")
    with st.expander("How this score was calculated"):
        details = [
            f"- **Wording match: {level(signals['keyword_score'], KEYWORD_RANGE)}.** "
            "How many important words and phrases your resume shares with the job posting.",
            f"- **Meaning match: {level(signals['semantic_full'], SEMANTIC_RANGE)}.** "
            "How closely your experience relates to the job, even when different words are used.",
        ]
        if matched or missing:
            details.append(f"- **Skills match: {len(matched)} of {len(matched) + len(missing)}.** "
                           "How many of the listed required skills appear in your resume.")
        details.append("\nHigh and Low are compared with the resume and job pairs the model was trained on.")
        st.markdown("\n".join(details))
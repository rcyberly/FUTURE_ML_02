import streamlit as st
import pandas as pd
import yaml
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to path
sys.path.append(os.path.abspath(".."))

from src import preprocessing, skill_extraction, similarity, ranking

# --- Load Config ---
with open("config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

# --- Load Data ---
with open(config["job_description_file"], "r", encoding="utf-8") as f:
    job_desc = f.read()

resumes = pd.read_csv(config["resume_file"])

# --- Preprocess ---
resumes["clean_text"] = resumes["text"].apply(preprocessing.clean_text)
resumes["skills"] = resumes["clean_text"].apply(
    lambda txt: skill_extraction.extract_skills(txt, config["skill_list"])
)
resumes["similarity_score"] = resumes["clean_text"].apply(
    lambda txt: similarity.compute_similarity(txt, job_desc)
)
resumes["final_score"] = resumes.apply(
    lambda row: ranking.rank_candidates(
        [{"name": row["name"], "skills": row["skills"], "similarity_score": row["similarity_score"]}],
        config["weights"]
    )[0]["score"],
    axis=1
)
resumes["skill_gap"] = resumes["skills"].apply(
    lambda skills: ranking.skill_gap_analysis(skills, config["skill_list"])
)

# --- Streamlit UI ---
st.title("Resume Screening Dashboard")

# Candidate Score Chart
st.subheader("Candidate Ranking")
fig, ax = plt.subplots(figsize=(8,5))
sns.barplot(x="name", y="final_score", data=resumes, palette="Blues_d", ax=ax)
plt.xticks(rotation=45)
st.pyplot(fig)

# Filter Candidates
st.subheader("Filter Candidates by Score")
threshold = st.slider("Minimum Score", 0.0, 1.0, 0.5)
filtered = resumes[resumes["final_score"] >= threshold]
st.dataframe(filtered[["name", "final_score", "skills"]])

# Skill Gap Heatmap
st.subheader("Skill Gap Analysis")
skill_list = config["skill_list"]
gap_matrix = pd.DataFrame(0, index=resumes["name"], columns=skill_list)
for idx, row in resumes.iterrows():
    for skill in row["skill_gap"]:
        gap_matrix.loc[row["name"], skill] = 1

fig, ax = plt.subplots(figsize=(10,6))
sns.heatmap(gap_matrix, cmap="Reds", cbar=False, ax=ax)
plt.title("Skill Gaps Across Candidates")
st.pyplot(fig)

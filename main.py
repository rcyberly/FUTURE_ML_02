# main.py
import pandas as pd
from src import preprocessing, skill_extraction, similarity, ranking, utils
import yaml
import json

def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)

def main():
    # 1. Load config
    config = load_config()

    # 2. Load resumes + job description
    resumes = pd.read_csv(config["resume_file"])   # e.g. resumes.csv
    job_desc = utils.load_text(config["job_description_file"])

    # 3. Preprocess resumes
    resumes["clean_text"] = resumes["text"].apply(preprocessing.clean_text)

    # 4. Extract skills
    resumes["skills"] = resumes["clean_text"].apply(
        lambda txt: skill_extraction.extract_skills(txt, config["skill_list"])
    )

    # 5. Compute similarity scores
    resumes["similarity_score"] = resumes["clean_text"].apply(
        lambda txt: similarity.compute_similarity(txt, job_desc)
    )

    # 6. Rank candidates
    resumes["final_score"] = ranking.rank_candidates(
        resumes["skills"], resumes["similarity_score"], config
    )

    # 7. Save outputs
    resumes.to_csv("reports/candidate_scores.csv", index=False)

    # Skill gap analysis
    gap_analysis = ranking.skill_gap_analysis(resumes["skills"], config["skill_list"])
    with open("reports/skill_gap_analysis.json", "w") as f:
        json.dump(gap_analysis, f, indent=2)

    # Recruiter summary (PDF)
    utils.generate_summary_pdf(resumes, "reports/recruiter_summary.pdf")

    print("✅ Pipeline complete! Reports generated in /reports")

if __name__ == "__main__":
    main()

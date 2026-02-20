from fastapi import FastAPI
import pandas as pd
from src import preprocessing, skill_extraction, similarity, ranking, utils
import yaml

app = FastAPI()
config = yaml.safe_load(open("config.yaml"))

@app.get("/rank")
def rank_candidates():
    job_desc = utils.load_text(config["job_description_file"])
    resumes = pd.read_csv(config["resume_file"])

    resumes["clean_text"] = resumes["text"].apply(preprocessing.clean_text)
    resumes["skills"] = resumes["clean_text"].apply(
        lambda txt: skill_extraction.extract_skills(txt, config["skill_list"])
    )
    resumes["similarity_score"] = resumes["clean_text"].apply(
        lambda txt: similarity.compute_similarity(txt, job_desc)
    )
    resumes["final_score"] = ranking.rank_candidates(
        resumes["skills"], resumes["similarity_score"], config
    )

    return resumes[["name", "final_score", "skills"]].to_dict(orient="records")

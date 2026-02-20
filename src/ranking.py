import pandas as pd

def rank_candidates(skills_list, similarity_scores, config):
    weights = config.get("weights", {"skills": 0.5, "similarity": 0.5})
    scores = []
    for skills, sim in zip(skills_list, similarity_scores):
        skill_score = len(skills) / len(config["skill_list"]) if config["skill_list"] else 0
        final = weights["skills"] * skill_score + weights["similarity"] * sim
        scores.append(final)
    return scores

def skill_gap_analysis(all_skills, required_skills):
    gap = {}
    for idx, skills in enumerate(all_skills):
        missing = [s for s in required_skills if s not in skills]
        gap[f"candidate_{idx+1}"] = missing
    return gap

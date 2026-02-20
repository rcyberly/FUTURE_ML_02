import re
import spacy

nlp = spacy.load("en_core_web_sm")

def extract_skills(text: str, skill_list: list) -> list:
    # Keyword match
    found = [skill for skill in skill_list if re.search(rf"\b{skill.lower()}\b", text.lower())]
    # NER (optional)
    doc = nlp(text)
    ents = [ent.text for ent in doc.ents if ent.label_ in ["SKILL", "ORG", "PRODUCT"]]
    return list(set(found + ents))
